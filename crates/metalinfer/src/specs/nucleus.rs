//! Stable descending order for 16-bit and 32-bit logits.
use crate::{DType, KernelSpec, OutputSpec, TemplateArg};

type Stage = (KernelSpec, [usize; 3], [usize; 3]);

/// Run with `high=false` then `high=true`. The first pass takes a dummy
/// uint for order, the second takes the first pass's output. Scores must
/// be BF16 or F16. Nonfinite scores sort last, ties retain token order.
pub fn sample_radix_pass(rows: usize, vocab: usize, high: bool) -> [Stage; 3] {
    sample_radix_byte(rows, vocab, usize::from(high))
}

/// Use byte indices 0, 1 for BF16 or FP16 and 0, 1, 2, 3 for FP32.
/// For byte 0 pass a dummy uint as order. Feed each scatter result
/// into the bins and scatter stages for the next byte.
pub fn sample_radix_byte(rows: usize, vocab: usize, byte: usize) -> [Stage; 3] {
    assert!(rows > 0 && (1..=262144).contains(&vocab) && byte < 4);
    let blocks = vocab.div_ceil(256);
    let templates = vec![
        ("N", TemplateArg::Int(vocab as i32)),
        ("BLOCKS", TemplateArg::Int(blocks as i32)),
        ("PASS", TemplateArg::Int(byte as i32)),
    ];
    let output = |name: &str, shape| OutputSpec {
        name: name.into(),
        shape,
        dtype: DType::U32,
    };
    let mut bins = KernelSpec::new("sample_radix_bins", gpu_body!("sample_radix_bins.metal"));
    bins.header = include_hdr!("sample_radix.h").into();
    bins.inputs = vec!["x".into(), "order".into()];
    bins.templates = templates.clone();
    bins.output_shapes = vec![
        output("histogram", vec![rows, 256, blocks]),
        output("ranks", vec![rows, vocab]),
    ];
    let mut offsets = KernelSpec::new(
        "sample_radix_offsets",
        gpu_body!("sample_radix_offsets.metal"),
    );
    offsets.header = include_hdr!("sample_radix.h").into();
    offsets.inputs = vec!["histogram".into()];
    offsets.templates = vec![("BLOCKS", TemplateArg::Int(blocks as i32))];
    offsets.output_shapes = vec![
        output("offsets", vec![rows, 256, blocks]),
        output("totals", vec![rows, 256]),
    ];
    let mut scatter = KernelSpec::new(
        "sample_radix_scatter",
        gpu_body!("sample_radix_scatter.metal"),
    );
    scatter.header = include_hdr!("sample_radix.h").into();
    scatter.inputs = vec![
        "order".into(),
        "ranks".into(),
        "offsets".into(),
        "totals".into(),
    ];
    scatter.templates = templates;
    scatter.output_shapes = vec![output("ids", vec![rows, vocab])];
    let grid = [blocks * 256, rows, 1];
    let group = [256, 1, 1];
    [
        (bins, grid, group),
        (offsets, [256 * 256, rows, 1], group),
        (scatter, grid, group),
    ]
}

/// Parallel, uncapped top-p (0 < p < 1). Use sorted token IDs from
/// `sample_radix_pass` or a full stable sort, and `sample_topkp_stats`.
/// `params_f` is [1/T, p] in both the sums and Gumbel stages.
pub fn sample_nucleus(rows: usize, vocab: usize) -> [Stage; 4] {
    assert!(rows > 0 && (1..=262144).contains(&vocab));
    let chunks = vocab.div_ceil(2048);
    let groups = vocab.div_ceil(32);
    let mut sums = KernelSpec::new(
        "sample_nucleus_sums",
        gpu_body!("sample_nucleus_sums.metal"),
    );
    sums.header = include_hdr!("sample_nucleus.h").into();
    sums.inputs = vec!["x".into(), "order".into(), "params_f".into()];
    sums.templates = vec![("N", TemplateArg::Int(vocab as i32))];
    let output = |name: &str| OutputSpec {
        name: name.into(),
        shape: vec![rows, groups],
        dtype: DType::F32,
    };
    sums.output_shapes = vec![output("sums")];
    let mut prefix = KernelSpec::new(
        "sample_nucleus_prefix",
        gpu_body!("sample_nucleus_prefix.metal"),
    );
    prefix.inputs = vec!["sums".into()];
    prefix.templates = vec![("GROUPS", TemplateArg::Int(groups as i32))];
    prefix.output_shapes = vec![output("prefix")];
    let mut p1 = super::sample_gumbel_p1(rows, vocab, 2048, 256);
    p1.name = "sample_nucleus_p1".into();
    p1.header.push_str(include_hdr!("sample_nucleus.h"));
    p1.inputs
        .extend(["order".into(), "stats".into(), "prefix".into()]);
    let p2 = super::argmax_p2(rows, chunks, 256);
    [
        (sums, [vocab.div_ceil(256) * 256, rows, 1], [256, 1, 1]),
        (prefix, [32, rows, 1], [32, 1, 1]),
        (p1, [chunks * 256, rows, 1], [256, 1, 1]),
        (p2, [256, rows, 1], [256, 1, 1]),
    ]
}
