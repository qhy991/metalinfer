//! Qwen4 hyper-connection megakernel spec builders.
//!
//! One builder per body under `kernels/gpu/hc_mega_*.metal`, extracted by
//! `tools/extract_qwen4_engine.py` from EngineTailor's `qwen4_exp/fast_decode.py`.
//! The engine only builds this family for `hc_count == 4`, `hidden_size == 2048`
//! and `hc_lowrank == 256` ([`crate::shapes::qwen4`]), and the bodies hard-code
//! that geometry: `N_READS = 4` per thread in the norm pair, a `blockN = 1024`
//! row step in the down pair, and a `blockN = 128` row step with `HC = 4`
//! streams in the up pair.
//!
//! Every kernel takes the same header, `mlx_preamble.h` for `bfloat16_t` and
//! the `bfloat` math overloads, then `qwen4_hc_mega.h` for the exact BF16
//! epilogues and `hc_deq`. That header turns FP contraction off around the
//! BF16 epilogue functions and back on after them, so `fp_contract_off` is
//! set only on the builders whose body calls one.
//!
//! A [`KernelSpec`] names its inputs but not their shapes, so each doc comment
//! states the tensor the caller has to bind.
//!
//! Every spec sets `qualified_architectures = ["applegpu_g17d"]`, the
//! architecture EngineTailor's qwen4 gate verified this family on. There is no
//! paired metalinfer receipt for it.
//!
//! No builder declares [`ExactnessClass::BitExactMlx`]. EngineTailor's
//! `qwen4-native-hc-megakernel` run at candidate `362ac320` compared the
//! composed site with the stock MLX path using `mx.array_equal` on `uint16`
//! patterns, 50 random and 210 hard-magnitude trials, all exact on `written`,
//! `inj` and `mixed`, for both its two-launch and its three-launch variant.
//! It also probed the pieces it transcribed, the norm reduction on 50 and 280
//! trials, each GEMV on 20, and the BF16 epilogues on 4096 and 2048 values.
//! The record does not say that a probe ran one of these bodies alone on its
//! own output. The three templates and their header are identical at that
//! commit and at the revision `NOTICE` names. Each doc comment says what was
//! measured for its body.

use crate::{DType, ExactnessClass, KernelSpec, OutputSpec, TemplateArg};

/// The shared header every kernel in this family compiles against.
///
/// `mlx_preamble.h` supplies `bfloat16_t` and MLX's `bfloat` math overloads.
fn header() -> String {
    include_hdr!("mlx_preamble.h").to_string() + include_hdr!("qwen4_hc_mega.h")
}

/// `hc_mega_norm_write`, the residual write, the grouped RMSNorm and the FP32
/// scale in one launch.
///
/// Inputs: `hin` BF16 `[1, 1, hc_count * hidden]`, `brn` BF16
/// `[1, 1, hidden]`, `gte` BF16 `[1, 1, hc_count]`, `scl` F32
/// `[1, 1, hc_count, hidden]`, `eps` F32 `[1]`. The engine feeds `branch`,
/// `gate` and `norm_scale_fp32` into those slots; `scl` stays F32 because the
/// stock path multiplies by the FP32 scale before the BF16 cast.
///
/// Outputs: `won` and `normed`, both BF16 `[1, 1, hc_count * hidden]`. Stream
/// `g` gets `won = bf16(hin + bf16(brn * gte[g]))` per element and
/// `normed = bf16(won * rsqrt(mean(won^2) + eps) * scl)`, both over its own
/// `hidden` wide row.
///
/// Dispatch: `grid = [hidden / 4, hc_count, 1]`, `threadgroup =
/// [hidden / 4, 1, 1]`, which is the engine's `[512, 4, 1]` and `[512, 1, 1]`
/// at Qwen4's `hidden`. The thread group must be a multiple of 32 and at most
/// 1024, because the body reduces through `threadgroup float local_sums[32]`.
///
/// Exactness: [`ExactnessClass::Unspecified`]. The site probe compared
/// `written`, which is this body's `won` output, with the stock path's, 50/50
/// and 210/210. The probe does not name `normed`, which the two launches
/// after it read, and the 330/330 norm probe does not say which of the two
/// generated norm bodies it ran.
///
/// The body reduces with the compiler's default contraction, as the stock
/// `rms_single_row` does.
pub fn hc_mega_norm_write(
    hidden: usize,
    hc_count: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let width = hidden * hc_count;
    let threads = hidden / 4;
    let mut spec = KernelSpec::new("hc_mega_norm_write", gpu_body!("hc_mega_norm_write.metal"))
        .header(header());
    spec.inputs = vec![
        "hin".into(),
        "brn".into(),
        "gte".into(),
        "scl".into(),
        "eps".into(),
    ];
    spec.templates = vec![("HH", TemplateArg::Int(hidden as i32))];
    spec.output_shapes = vec![
        OutputSpec {
            name: "won".into(),
            shape: vec![1, 1, width],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "normed".into(),
            shape: vec![1, 1, width],
            dtype: DType::BF16,
        },
    ];
    spec.qualified_architectures = &["applegpu_g17d"];
    (spec, [threads, hc_count, 1], [threads, 1, 1])
}

/// `hc_mega_norm_nowrite`, the same grouped RMSNorm without the residual write.
///
/// Inputs: `hin` BF16 `[1, 1, hc_count * hidden]`, `scl` F32
/// `[1, 1, hc_count, hidden]`, `eps` F32 `[1]`. Output: `normed` BF16
/// `[1, 1, hc_count * hidden]`, which is
/// `bf16(hin * rsqrt(mean(hin^2) + eps) * scl)` per stream row.
///
/// Dispatch matches [`hc_mega_norm_write`].
///
/// Exactness: [`ExactnessClass::Unspecified`]. The body is
/// [`hc_mega_norm_write`]'s template with the residual write removed, so it
/// reduces the same way. The site probe compared `written`, which only the
/// write body produces, so this body has no recorded comparison with MLX.
pub fn hc_mega_norm_nowrite(
    hidden: usize,
    hc_count: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let width = hidden * hc_count;
    let threads = hidden / 4;
    let mut spec = KernelSpec::new("hc_mega_norm_nowrite", gpu_body!("hc_mega_norm_nowrite.metal"))
        .header(header());
    spec.inputs = vec!["hin".into(), "scl".into(), "eps".into()];
    spec.templates = vec![("HH", TemplateArg::Int(hidden as i32))];
    spec.output_shapes = vec![OutputSpec {
        name: "normed".into(),
        shape: vec![1, 1, width],
        dtype: DType::BF16,
    }];
    spec.qualified_architectures = &["applegpu_g17d"];
    (spec, [threads, hc_count, 1], [threads, 1, 1])
}

/// `hc_mega_down_inj`, the `[down; inject]` GEMV and both of its epilogues.
///
/// Inputs: `normed` BF16 `[1, 1, in_k]`, `w_in` BF16
/// `[lowrank + hc_count, in_k]`. Outputs: `mix_act` BF16 `[lowrank]`, `inj`
/// BF16 `[1, 1, hc_count]`.
///
/// Every row of `w_in` is dotted with `normed` in FP32. Rows below `lowrank`
/// then take `silu(v / 4)` and the rest take `2 * sigmoid(v / 4)`, both in
/// BF16, so `hc_count` has to be 4 and `in_k` a multiple of the body's
/// 1024-element row step.
///
/// Dispatch: `grid = [ceil((lowrank + hc_count) / tm) * 256, 1, 1]`,
/// `threadgroup = [256, 1, 1]`.
///
/// Exactness: [`ExactnessClass::Unspecified`]. The site probe compared the
/// site's `inj` output with the stock path's, 50/50 and 210/210. That output
/// is this body's, reached through the norm launch before it. The 20/20 probe
/// of the `(260, 8192)` GEMV and the 4096/4096 probe of the BF16 epilogues
/// measured the transcribed pieces; the record does not say they ran this
/// body.
pub fn hc_mega_down_inj(
    in_k: usize,
    lowrank: usize,
    hc_count: usize,
    tm: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let out_n = lowrank + hc_count;
    let mut spec = KernelSpec::new("hc_mega_down_inj", gpu_body!("hc_mega_down_inj.metal"))
        .header(header())
        .with_fp_contract_off();
    spec.inputs = vec!["normed".into(), "w_in".into()];
    spec.templates = vec![
        ("IN_K", TemplateArg::Int(in_k as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
        ("OUT_N", TemplateArg::Int(out_n as i32)),
        ("LOWRANK", TemplateArg::Int(lowrank as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "mix_act".into(),
            shape: vec![lowrank],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "inj".into(),
            shape: vec![1, 1, hc_count],
            dtype: DType::BF16,
        },
    ];
    spec.qualified_architectures = &["applegpu_g17d"];
    (spec, [out_n.div_ceil(tm) * 256, 1, 1], [256, 1, 1])
}

/// `hc_mega_down_noinj`, the down GEMV of a mixer site that has no injection.
///
/// Inputs: `normed` BF16 `[1, 1, in_k]`, `w_in` BF16 `[lowrank, in_k]`. Output:
/// `mix_act` BF16 `[lowrank]`, the same `silu(v / 4)` epilogue
/// [`hc_mega_down_inj`] applies.
///
/// Dispatch: `grid = [ceil(lowrank / tm) * 256, 1, 1]`,
/// `threadgroup = [256, 1, 1]`.
///
/// Exactness: [`ExactnessClass::Unspecified`]. No comparison in the run names
/// this body. The 20/20 probe of the `(256, 8192)` GEMV does not say whether
/// it ran this body or a bare transcription, and the site probe compared
/// `inj`, which only [`hc_mega_down_inj`] writes.
pub fn hc_mega_down_noinj(
    in_k: usize,
    lowrank: usize,
    tm: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("hc_mega_down_noinj", gpu_body!("hc_mega_down_noinj.metal"))
        .header(header())
        .with_fp_contract_off();
    spec.inputs = vec!["normed".into(), "w_in".into()];
    spec.templates = vec![
        ("IN_K", TemplateArg::Int(in_k as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
        ("OUT_N", TemplateArg::Int(lowrank as i32)),
        ("LOWRANK", TemplateArg::Int(lowrank as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "mix_act".into(),
        shape: vec![lowrank],
        dtype: DType::BF16,
    }];
    spec.qualified_architectures = &["applegpu_g17d"];
    (spec, [lowrank.div_ceil(tm) * 256, 1, 1], [256, 1, 1])
}

/// `hc_mega_up_mix`, the up GEMV and the four-stream mean.
///
/// Inputs: `mix_act` BF16 `[lowrank]`, `w_up` BF16
/// `[hc_count * hidden, lowrank]`, `normed` BF16 `[1, 1, hc_count * hidden]`.
/// Output: `mixed` BF16 `[1, 1, hidden]`.
///
/// Column `h` of every stream is `u[s] = w_up[s * hidden + h] . mix_act` in
/// FP32, and `mixed[h]` is the BF16 mean of the four `sigmoid(u[s]) * normed[s * hidden + h]`
/// products summed in stream order. The body reads exactly 256 activation
/// values and names four streams, so `lowrank` must be 256 and `hc_count` 4.
///
/// Dispatch: `grid = [hidden / (bm * tm) * bm * 32, 1, 1]`,
/// `threadgroup = [bm * 32, 1, 1]`. `bm * tm` must divide `hidden`. The engine
/// ships `bm = 8, tm = 2` as the default and `bm = 4, tm = 4` as its
/// alternative; both compute the same reduction with the same 32-lane order.
///
/// Exactness: [`ExactnessClass::Unspecified`]. The site probe compared the
/// site's `mixed` output with the stock path's, 50/50 and 210/210. That
/// output is this body's, reached through the norm and down launches before
/// it. The 20/20 probe of the `(8192, 256)` GEMV and the 2048/2048 probe of
/// the stream mean measured the transcribed pieces.
pub fn hc_mega_up_mix(
    hidden: usize,
    lowrank: usize,
    bm: usize,
    tm: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("hc_mega_up_mix", gpu_body!("hc_mega_up_mix.metal"))
        .header(header())
        .with_fp_contract_off();
    spec.inputs = vec!["mix_act".into(), "w_up".into(), "normed".into()];
    spec.templates = vec![
        ("HH", TemplateArg::Int(hidden as i32)),
        ("LOWRANK", TemplateArg::Int(lowrank as i32)),
        ("BM", TemplateArg::Int(bm as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "mixed".into(),
        shape: vec![1, 1, hidden],
        dtype: DType::BF16,
    }];
    spec.qualified_architectures = &["applegpu_g17d"];
    let threadgroup = bm * 32;
    (spec, [hidden / (bm * tm) * threadgroup, 1, 1], [threadgroup, 1, 1])
}

/// `hc_mega_down_q_inj`, [`hc_mega_down_inj`] reading affine quantized weights.
///
/// Inputs: `normed` BF16 `[1, 1, in_k]`, `w_q` U32
/// `[lowrank + hc_count, in_k / (32 / bits)]`, `w_s` and `w_b` BF16
/// `[lowrank + hc_count, in_k / group_size]`. Outputs and dispatch are
/// [`hc_mega_down_inj`]'s.
///
/// Element `k` of a row is `w_s[row, k / group_size] * q + w_b[row, k / group_size]`
/// with `q` taken from the low bits first, one `32 / bits` pack per word. The
/// engine accepts `bits` in `{4, 8}` and `group_size` in `{32, 64, 128}`, which
/// is what keeps the body's four consecutive reads inside one word and one
/// group.
pub fn hc_mega_down_q_inj(
    in_k: usize,
    lowrank: usize,
    hc_count: usize,
    tm: usize,
    bits: usize,
    group_size: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, grid, threadgroup) = hc_mega_down_inj(in_k, lowrank, hc_count, tm);
    spec.name = "hc_mega_down_q_inj".into();
    spec.source = gpu_body!("hc_mega_down_q_inj.metal").to_string();
    spec.inputs = vec!["normed".into(), "w_q".into(), "w_s".into(), "w_b".into()];
    spec.templates.push(("BITS_Q", TemplateArg::Int(bits as i32)));
    spec.templates.push(("GS_Q", TemplateArg::Int(group_size as i32)));
    spec.exactness = ExactnessClass::Quantized;
    (spec, grid, threadgroup)
}

/// `hc_mega_down_q_noinj`, [`hc_mega_down_noinj`] reading affine quantized
/// weights.
///
/// Inputs: `normed` BF16 `[1, 1, in_k]`, `w_q` U32
/// `[lowrank, in_k / (32 / bits)]`, `w_s` and `w_b` BF16
/// `[lowrank, in_k / group_size]`. Output, accepted `bits` and `group_size`,
/// and dispatch are [`hc_mega_down_noinj`]'s.
pub fn hc_mega_down_q_noinj(
    in_k: usize,
    lowrank: usize,
    tm: usize,
    bits: usize,
    group_size: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, grid, threadgroup) = hc_mega_down_noinj(in_k, lowrank, tm);
    spec.name = "hc_mega_down_q_noinj".into();
    spec.source = gpu_body!("hc_mega_down_q_noinj.metal").to_string();
    spec.inputs = vec!["normed".into(), "w_q".into(), "w_s".into(), "w_b".into()];
    spec.templates.push(("BITS_Q", TemplateArg::Int(bits as i32)));
    spec.templates.push(("GS_Q", TemplateArg::Int(group_size as i32)));
    spec.exactness = ExactnessClass::Quantized;
    (spec, grid, threadgroup)
}

/// `hc_mega_up_q_mix`, [`hc_mega_up_mix`] reading affine quantized weights.
///
/// Inputs: `mix_act` BF16 `[lowrank]`, `w_q` U32
/// `[hc_count * hidden, lowrank / (32 / bits)]`, `w_s` and `w_b` BF16
/// `[hc_count * hidden, lowrank / group_size]`, `normed` BF16
/// `[1, 1, hc_count * hidden]`. Output, accepted `bits` and `group_size`, and
/// dispatch are [`hc_mega_up_mix`]'s.
pub fn hc_mega_up_q_mix(
    hidden: usize,
    lowrank: usize,
    bm: usize,
    tm: usize,
    bits: usize,
    group_size: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, grid, threadgroup) = hc_mega_up_mix(hidden, lowrank, bm, tm);
    spec.name = "hc_mega_up_q_mix".into();
    spec.source = gpu_body!("hc_mega_up_q_mix.metal").to_string();
    spec.inputs = vec![
        "mix_act".into(),
        "w_q".into(),
        "w_s".into(),
        "w_b".into(),
        "normed".into(),
    ];
    spec.templates.push(("BITS_Q", TemplateArg::Int(bits as i32)));
    spec.templates.push(("GS_Q", TemplateArg::Int(group_size as i32)));
    spec.exactness = ExactnessClass::Quantized;
    (spec, grid, threadgroup)
}
