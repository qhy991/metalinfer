//! Qwen4 hyper-connections, routed experts and sparse-attention scores.
use crate::{DType, ExactnessClass, KernelSpec, OutputSpec, TemplateArg};

fn output(name: &str, shape: &[usize], dtype: DType) -> OutputSpec {
    OutputSpec {
        name: name.into(),
        shape: shape.into(),
        dtype,
    }
}

/// Four 2048-wide BF16 streams, a precomputed F32 scale (1 + weight)
/// per channel and a one-element F32 epsilon.
pub fn hyper_norm(groups: usize, width: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    hyper_norm_rows(1, groups, width)
}

/// Normalize all streams of each row with one shared FP32 scale vector.
pub fn hyper_norm_rows(rows: usize, groups: usize, width: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0);
    assert_eq!((groups, width), (4, 2048));
    let mut spec = KernelSpec::new("hyper_norm", gpu_body!("hyper_norm.metal"))
        .with_exactness(ExactnessClass::BitExactMlx);
    spec.inputs = ["x", "scale", "eps"].map(String::from).to_vec();
    spec.templates = vec![("T", TemplateArg::DType(DType::BF16))];
    spec.output_shapes = vec![output("normed", &[1, rows, groups * width], DType::BF16)];
    spec.qualified_architectures = &[crate::device::G17D];
    (spec, [512 * groups, rows, 1], [512, 1, 1])
}

/// Add a gated BF16 branch to four streams and normalize the new residual.
/// Inputs extend hyper_norm_rows with branch [rows,2048] and gates [rows,4].
pub fn hyper_add_norm(rows: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, grid, group) = hyper_norm_rows(rows, 4, 2048);
    spec.name = "hyper_add_norm".into();
    spec.header = "#define MI_HYPER_INJECT 1\n".into();
    spec.inputs.extend(["branch".into(), "gates".into()]);
    spec.output_shapes.push(output("residual", &[1, rows, 8192], DType::BF16));
    (spec, grid, group)
}

/// Project a normalized 8192-wide vector with separate BF16 down [256,8192]
/// and injection [4,8192] matrices. `out_rows` counts both projections.
pub fn hyper_down_act(
    in_dim: usize,
    out_rows: usize,
    groups: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert_eq!((in_dim, out_rows, groups), (8192, 260, 4));
    let down_rows = out_rows - groups;
    let mut spec = KernelSpec::new("hyper_down_act", gpu_body!("hyper_down_act.metal"))
        .with_exactness(ExactnessClass::BitExactMlx)
        .with_fp_contract_off();
    spec.header = include_hdr!("bf16_math.h").into();
    spec.inputs = ["normed", "down", "inject"].map(String::from).to_vec();
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::BF16)),
        ("GROUPS", TemplateArg::Int(groups as i32)),
        ("DOWN_ROWS", TemplateArg::Int(down_rows as i32)),
        ("OUT_N", TemplateArg::Int(out_rows as i32)),
    ];
    spec.output_shapes = vec![
        output("a", &[1, 1, down_rows], DType::BF16),
        output("gate", &[1, 1, groups], DType::BF16),
    ];
    spec.qualified_architectures = &[crate::device::G17D];
    (spec, [256 * (out_rows / 4), 1, 1], [256, 1, 1])
}

/// A BF16 activation [256], up matrix [8192,256] and normalized input [8192].
/// Each threadgroup mixes 16 channels across four streams in BF16.
pub fn hyper_up_mix(
    mid_dim: usize,
    groups: usize,
    width: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert_eq!((mid_dim, groups, width), (256, 4, 2048));
    let mut spec = KernelSpec::new("hyper_up_mix", gpu_body!("hyper_up_mix.metal"))
        .with_exactness(ExactnessClass::BitExactMlx)
        .with_fp_contract_off();
    spec.header = include_hdr!("bf16_math.h").into();
    spec.inputs = ["a", "up", "normed"].map(String::from).to_vec();
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::BF16)),
        ("GROUPS", TemplateArg::Int(groups as i32)),
        ("WIDTH", TemplateArg::Int(width as i32)),
        ("LOWRANK", TemplateArg::Int(mid_dim as i32)),
    ];
    spec.output_shapes = vec![output("mixed", &[1, 1, width], DType::BF16)];
    spec.qualified_architectures = &[crate::device::G17D];
    (spec, [256 * (width / 16), 1, 1], [256, 1, 1])
}

/// Metal 4 up projection and mean for full prefill tiles. BF16 inputs
/// are [rows,256], [8192,256] and [rows,8192].
pub fn hyper_up_mix_mpp(rows: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (bm, bn, bk, sg) = (64, 64, 256, 4);
    assert!(rows > 0 && rows % bm == 0);
    let mut spec = KernelSpec::new("hyper_up_mix_mpp", gpu_body!("hyper_up_mix_mpp.metal"));
    spec.header = [include_hdr!("metal_tensor_mpp.h"), include_hdr!("bf16_math.h")].join("\n");
    spec.inputs = ["a", "up", "normed"].map(String::from).to_vec();
    spec.templates = [("M", rows), ("BM", bm), ("BN", bn), ("BK", bk), ("SG", sg)]
        .map(|(k, v)| (k, TemplateArg::Int(v as i32)))
        .to_vec();
    spec.output_shapes = vec![output("mixed", &[rows, 2048], DType::BF16)];
    spec.qualified_architectures = &[crate::device::G17D];
    (spec, [sg * 32 * (2048 / bn), rows / bm, 1], [sg * 32, 1, 1])
}

/// Select top-k finite logits, then normalize over the selected experts in F32.
/// Returns descending indices (ties by lower ID) and BF16 probabilities.
pub fn moe_router_softmax_topk(
    num_experts: usize,
    top_k: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!((1..=1024).contains(&num_experts) && (1..=num_experts.min(32)).contains(&top_k));
    let mut spec = KernelSpec::new(
        "moe_router_softmax_topk",
        gpu_body!("moe_router_softmax_topk.metal"),
    );
    spec.inputs = vec!["logits".into()];
    spec.header = include_hdr!("router_topk.h").into();
    spec.templates = vec![
        ("NE", TemplateArg::Int(num_experts as i32)),
        ("K", TemplateArg::Int(top_k as i32)),
    ];
    spec.output_shapes = vec![
        output("indices", &[1, top_k], DType::U32),
        output("scores", &[1, top_k], DType::BF16),
    ];
    (spec, [32, 1, 1], [32, 1, 1])
}

/// Sigmoid routing with FP32 per-expert correction, applied only to
/// selection. Inputs are [rows, experts] logits, [experts] bias and
/// a one-element FP32 scale. Outputs are U32 indices and FP32 scores.
pub fn moe_router_sigmoid_topk(
    rows: usize,
    num_experts: usize,
    top_k: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0);
    let (mut spec, _, group) = moe_router_softmax_topk(num_experts, top_k);
    spec.name = "moe_router_sigmoid_topk".into();
    spec.source = gpu_body!("moe_router_sigmoid_topk.metal").into();
    spec.inputs.extend(["correction".into(), "scale".into()]);
    spec.output_shapes = vec![
        output("indices", &[rows, top_k], DType::U32),
        output("scores", &[rows, top_k], DType::F32),
    ];
    (spec, [32, rows, 1], group)
}

/// BF16 routed rows [R,K,2048], BF16 or F32 scores [R,K], BF16 shared
/// branch [R,2048] and BF16 logits [R,1]. Reuse the shared buffer for
/// logits when the shared expert has no gate.
pub fn moe_combine_shared(
    rows: usize,
    top_k: usize,
    gated: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && matches!(top_k, 8 | 16));
    let mut spec = KernelSpec::new("moe_combine_shared", gpu_body!("moe_combine_shared.metal"))
        .with_exactness(ExactnessClass::BitExactMlx);
    spec.header = include_hdr!("bf16_math.h").into();
    spec.inputs = ["experts", "scores", "shared", "logits"].map(String::from).to_vec();
    spec.templates = vec![
        ("K", TemplateArg::Int(top_k as i32)),
        ("GATED", TemplateArg::Bool(gated)),
    ];
    spec.output_shapes = vec![output("out", &[rows, 2048], DType::BF16)];
    (spec, [512, rows, 1], [128, 1, 1])
}

/// Four BF16 query heads [4,M,128], shared keys [N,128] and four U32
/// parameters [M,N,compression,first_query]. Compression must be positive.
pub fn qsa_indexer_scores(
    q_rows: usize,
    k_rows: usize,
    head_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(q_rows > 0 && k_rows > 0 && head_dim == 128);
    let mut spec = KernelSpec::new("qsa_indexer_scores", gpu_body!("qsa_indexer_scores.metal")).with_exactness(ExactnessClass::ReorderedFp32);
    spec.inputs = ["q", "k", "params"].map(String::from).to_vec();
    spec.output_shapes = vec![output("out", &[1, q_rows, k_rows], DType::F32)];
    (
        spec,
        [32 * k_rows.div_ceil(8), q_rows.div_ceil(2), 1],
        [32, 1, 1],
    )
}

/// Full-tile Metal 4 variant of [qsa_indexer_scores] with the same buffers.
pub fn qsa_indexer_scores_mpp(
    q_rows: usize,
    k_rows: usize,
    head_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (bm, bn, bk, sg) = (32, 64, 64, 4);
    assert!(q_rows % bm == 0 && k_rows % bn == 0);
    let (mut spec, _, _) = qsa_indexer_scores(q_rows, k_rows, head_dim);
    spec.name = "qsa_indexer_scores_mpp".into();
    spec.source = gpu_body!("qsa_indexer_scores_mpp.metal").into();
    spec.header = include_hdr!("metal_tensor_mpp.h").into();
    spec.templates = [("BM", bm), ("BN", bn), ("BK", bk), ("SG", sg)]
        .map(|(key, v)| (key, TemplateArg::Int(v as i32)))
        .to_vec();
    (
        spec,
        [sg * 32 * (k_rows / bn), q_rows / bm, 1],
        [sg * 32, 1, 1],
    )
}

/// FP32 [rows, blocks] to Boolean [rows, 4 * blocks + tail]. Select
/// highest scores, earlier blocks first. Nonfinite and -FLT_MAX scores
/// are excluded. The optional 0..3 trailing decode tokens stay visible.
pub fn qsa_block_mask(
    rows: usize,
    blocks: usize,
    top_k: usize,
    tail: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && (1..=32768).contains(&blocks));
    assert!((1..=blocks).contains(&top_k) && tail < 4);
    // Register-heavy long rows can cap virtual GPUs below 1024 threads.
    let max_groups = if crate::device::system_is_g17d() { 32 } else { 8 };
    let groups = blocks.div_ceil(256).min(max_groups);
    let threads = 32 * groups;
    let mut spec = KernelSpec::new("qsa_block_mask", gpu_body!("qsa_decode_select_mask.metal"));
    spec.inputs = vec!["scores".into()];
    spec.header = include_hdr!("topk_radix.h").into();
    spec.templates = [
        ("GROUPS", groups),
        ("ITEMS", blocks.div_ceil(threads)),
        ("K", top_k),
        ("TAIL", tail),
    ]
    .map(|(key, v)| (key, TemplateArg::Int(v as i32)))
    .to_vec();
    spec.output_shapes = vec![output("mask", &[rows, 4 * blocks + tail], DType::Bool)];
    (spec, [threads, rows, 1], [threads, 1, 1])
}

/// QSA projection preparation. Per-head BF16 [Q, gate] pairs and K
/// are row-major. Scales [256], inverse frequencies [32] and epsilon
/// [1] are F32. Positions [rows] are U32. The gate is left untouched.
pub fn qsa_prep_qk(
    rows: usize,
    query_heads: usize,
    kv_heads: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && kv_heads > 0 && query_heads > 0 && query_heads % kv_heads == 0);
    let mut spec = KernelSpec::new("qsa_prep_qk", gpu_body!("qsa_prep_qk.metal"))
        .header(include_hdr!("qsa_rope.h"))
        .with_fp_contract_off();
    spec.inputs = [
        "q_proj",
        "k_proj",
        "q_scale",
        "k_scale",
        "positions",
        "inv_freq",
        "eps",
    ]
    .map(String::from)
    .to_vec();
    spec.templates = vec![
        ("QH", TemplateArg::Int(query_heads as i32)),
        ("KH", TemplateArg::Int(kv_heads as i32)),
    ];
    spec.output_shapes = vec![
        output("queries", &[1, query_heads, rows, 256], DType::BF16),
        output("keys", &[1, kv_heads, rows, 256], DType::BF16),
    ];
    (spec, [32, query_heads + kv_heads, rows], [32, 4, 1])
}

/// Four BF16 index queries [4,128] scored against already prepared BF16
/// keys [blocks,128]. Other inputs are a F32 scale [128], U32 position [1],
/// F32 inverse frequencies [32] and epsilon [1].
pub fn qsa_decode_scores(blocks: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(blocks > 0);
    let mut spec = KernelSpec::new(
        "qsa_decode_scores",
        gpu_body!("qsa_decode_index_score.metal"),
    )
    .header(include_hdr!("qsa_rope.h"))
    .with_fp_contract_off()
    .with_exactness(ExactnessClass::ReorderedFp32);
    spec.inputs = [
        "q_raw",
        "pooled_keys",
        "q_scale",
        "positions",
        "inv_freq",
        "eps",
    ]
    .map(String::from)
    .to_vec();
    spec.output_shapes = vec![output("scores", &[1, blocks], DType::F32)];
    (spec, [128 * blocks.div_ceil(4), 1, 1], [128, 1, 1])
}

/// Split one 256-wide BF16 decode query over interleaved key partitions.
/// Inputs are Q [1,Hq,1,256], K/V [1,Hkv,N,256], F32 scale [1] and,
/// when masked, a Boolean vector [N]. Strides are in elements.
pub fn qsa_attention_pass1(
    query_heads: usize,
    kv_heads: usize,
    splits: usize,
    masked: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(kv_heads > 0 && query_heads > 0 && query_heads % kv_heads == 0);
    let gqa = query_heads / kv_heads;
    assert!(gqa <= 32 && (32..=1024).contains(&splits) && splits % 32 == 0);
    let hpt = match (masked, gqa, splits) {
        (false, 8, 512 | 1024) => 4,
        (false, 8, 128) => 2,
        _ => 1,
    };
    let groups = gqa / hpt;
    let mut spec = if masked {
        KernelSpec::new(
            "qsa_masked_sdpa_pass1",
            gpu_body!("qsa_masked_sdpa_pass1.metal"),
        )
    } else {
        KernelSpec::new(
            "qsa_dense_sdpa_pass1",
            gpu_body!("qsa_dense_sdpa_pass1.metal"),
        )
    }
    .strided().with_exactness(ExactnessClass::ReorderedFp32);
    spec.header = [include_hdr!("limits.h"), include_hdr!("qsa_sdpa.h")].join("\n");
    spec.inputs = ["queries", "keys", "values", "scale"]
        .map(String::from)
        .to_vec();
    if masked {
        spec.inputs.push("mask".into());
    }
    spec.templates = vec![
        ("BLOCKS", TemplateArg::Int(splits as i32)),
        ("HPT", TemplateArg::Int(hpt as i32)),
    ];
    spec.output_shapes = vec![
        output("partials", &[query_heads, splits, 256], DType::BF16),
        output("sums", &[query_heads, splits], DType::F32),
        output("maxs", &[query_heads, splits], DType::F32),
    ];
    (spec, [32 * kv_heads, groups, splits], [32, groups, 1])
}

/// Merge [qsa_attention_pass1] outputs and apply the BF16 sigmoid gate
/// from the second half of each contiguous [1, Hq, 512] projection.
pub fn qsa_attention_pass2(
    query_heads: usize,
    splits: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(query_heads > 0 && (32..=1024).contains(&splits) && splits % 32 == 0);
    let mut spec = KernelSpec::new(
        "qsa_sdpa_pass2_gate",
        gpu_body!("qsa_sdpa_pass2_gate.metal"),
    ).with_exactness(ExactnessClass::ReorderedFp32);
    spec.header = [include_hdr!("limits.h"), include_hdr!("bf16_math.h")].join("\n");
    spec.inputs = ["partials", "sums", "maxs", "q_proj"]
        .map(String::from)
        .to_vec();
    spec.templates = vec![("BLOCKS", TemplateArg::Int(splits as i32))];
    spec.output_shapes = vec![output("out", &[1, 1, query_heads * 256], DType::BF16)];
    (spec, [1024 * query_heads, 1, 1], [1024, 1, 1])
}
