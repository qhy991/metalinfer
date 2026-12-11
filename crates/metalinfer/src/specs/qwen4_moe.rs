//! Qwen4 Mixture-of-Experts decode kernels: the MXFP8 routed experts, the
//! shared expert, and the router top-k.
//!
//! Geometry is an argument. The Qwen4 values come from [`crate::shapes::qwen4`]
//! at the call site; `NSG`, `RPS`, `GS` and the buffer offsets are dispatch
//! choices rather than checkpoint pins.
//!
//! Every spec sets `qualified_architectures = ["applegpu_g17d"]`, the
//! architecture EngineTailor's qwen4 gate verified this family on. There is no
//! paired metalinfer receipt for it.
//!
//! [`ExactnessClass::BitExactMlx`] on [`mxfp8_gather_gate_up_swiglu`] rests on
//! EngineTailor's `qwen4-native-mxfp8-gather-swiglu` run at candidate
//! `3963a8c2`. It compared the body's output with stock `mx.gather_qmm` in
//! `mxfp8` mode followed by the library `swiglu`, using `mx.array_equal` on
//! `uint16` patterns over 50 random and 280 hard-magnitude trials, all exact,
//! for all three `(NSG, RPS)` variants. The body is identical at that commit
//! and at the revision `NOTICE` names. No other builder declares a contract
//! with MLX.
//!
//! The shared header turns FP contraction off around the BF16 epilogues and
//! back on after them, so the weight dequantizers and the dot product run
//! with the default contraction.

use crate::{DType, ExactnessClass, KernelSpec, OutputSpec, TemplateArg};

/// The pair the three MXFP8 bodies need: MLX's implicit preamble, then the
/// E8M0/E4M3 dequantizers and the contract-off BF16 epilogues.
const MXFP8_HEADER: &str = concat!(include_hdr!("mlx_preamble.h"), include_hdr!("qwen4_mxfp8_moe.h"));

/// Qwen4's fused MXFP8 gate+up gather with the exact BF16 SwiGLU epilogue.
///
/// For each selected expert `rhs[slot]` this computes the `NI` activations
/// `y[slot, r] = silu(gate[r] . x) * (up[r] . x)` against that expert's stacked
/// gate-then-up MXFP8 block, accumulating in FP32 per 256-element block and
/// rounding the epilogue to BF16 at every step.
///
/// Inputs: `x` BF16 `[1, 1, K]`; `w` U32 `[E, 2 * NI, K / 4]`, the E4M3 weight
/// bytes the body views as `uint8_t`, gate rows first; `scales` U8
/// `[E, 2 * NI, K / 32]`, one E8M0 exponent per 32 weights; `rhs` U32
/// `[1, 1, TOP_K]` expert ids.
/// Output: `y` BF16 `[1, 1, TOP_K, 1, NI]`.
/// Templates: `K`, `NI`, `NSG`, `RPS`. `NSG * RPS` must divide `NI`.
///
/// Returns `(spec, grid, threadgroup)` with grid
/// `[32, (NI / (NSG * RPS)) * NSG, TOP_K]` and threadgroup `[32, NSG, 1]`.
/// The engine's default variant is `NSG = 2`, `RPS = 1`.
///
/// Exactness: [`ExactnessClass::BitExactMlx`]. The 330/330 comparison was
/// against `mx.gather_qmm` in `mxfp8` mode followed by the library `swiglu`,
/// for all three of the engine's `(NSG, RPS)` variants. The shared header
/// gained the two `moe_exact_combine_*` functions after that run; this body
/// does not call them.
pub fn mxfp8_gather_gate_up_swiglu(
    k: usize,
    ni: usize,
    top_k: usize,
    nsg: usize,
    rps: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "mxfp8_gather_gate_up_swiglu",
        gpu_body!("mxfp8_gather_gate_up_swiglu.metal"),
    )
    .header(MXFP8_HEADER)
    .with_exactness(ExactnessClass::BitExactMlx)
    .with_fp_contract_off();
    spec.inputs = vec!["x".into(), "w".into(), "scales".into(), "rhs".into()];
    spec.templates = vec![
        ("K", TemplateArg::Int(k as i32)),
        ("NI", TemplateArg::Int(ni as i32)),
        ("NSG", TemplateArg::Int(nsg as i32)),
        ("RPS", TemplateArg::Int(rps as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(),
        shape: vec![1, 1, top_k, 1, ni],
        dtype: DType::BF16,
    }];
    spec.qualified_architectures = &["applegpu_g17d"];
    let grid = [32, (ni / (nsg * rps)) * nsg, top_k];
    (spec, grid, [32, nsg, 1])
}

/// Qwen4's Seam 2: routed MXFP8 `down_proj` gather, shared-expert SwiGLU,
/// shared BF16 `down_proj` and the weighted combine, in one launch.
///
/// `TOPK` simdgroups reduce the routed experts' `K`-wide down projections into
/// threadgroup BF16 partials; simdgroup `TOPK` reduces the shared expert's
/// SwiGLU against `w_sdown`; simdgroup 0 then combines the partials weighted by
/// `scores` and adds `sigmoid(proj[S3]) * shared`, all in BF16.
///
/// Inputs: `x_act` BF16 `[1, 1, TOPK, 1, K]`, the gate+up output; `w` U32
/// `[E, N, K / 4]` E4M3 bytes; `scales` U8 `[E, N, K / 32]` E8M0; `rhs` U32
/// `[1, 1, TOPK]`; `scores` BF16 `[1, 1, TOPK]`; `proj` BF16 `[1, 1, S3 + 1]`,
/// holding the shared gate at `proj[S1:S2]`, the shared up at `proj[S2:S3]` and
/// the combine gate at `proj[S3]`; `w_sdown` BF16 `[N, KS]`.
/// Output: `out` BF16 `[1, 1, N]`.
/// Templates: `K`, `KS`, `N`, `TOPK`, `RPS`, `S1`, `S2`, `S3`. `KS % 128 == 0`,
/// `RPS` divides `N`, and `S2 - S1 == S3 - S2 == KS`.
///
/// Returns `(spec, grid, threadgroup)` with grid
/// `[32, (N / RPS) * (TOPK + 1), 1]` and threadgroup `[32, TOPK + 1, 1]`.
///
/// Exactness: [`ExactnessClass::Unspecified`]. EngineTailor's
/// `qwen4-native-moe-down-combine` run at candidate `33a5c40e` compared this
/// body with the tip `41f75e14` op sequence, 330/330 `uint16` `array_equal`
/// with the full `E = 256` weights. That sequence is `mx.gather_qmm`, the
/// shared SwiGLU, the shared `down_proj` GEMV and oMLX's `fused_moe_combine`,
/// a custom kernel rather than a stock MLX op, and no record compares that
/// kernel with the stock composition it replaces. So the run shows this body
/// matches the engine's decode path, not stock MLX.
#[allow(clippy::too_many_arguments)]
pub fn mxfp8_down_shared_combine(
    k: usize,
    ks: usize,
    n: usize,
    top_k: usize,
    rps: usize,
    s1: usize,
    s2: usize,
    s3: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "mxfp8_down_shared_combine",
        gpu_body!("mxfp8_down_shared_combine.metal"),
    )
    .header(MXFP8_HEADER)
    .with_fp_contract_off();
    spec.inputs = vec![
        "x_act".into(),
        "w".into(),
        "scales".into(),
        "rhs".into(),
        "scores".into(),
        "proj".into(),
        "w_sdown".into(),
    ];
    spec.templates = vec![
        ("K", TemplateArg::Int(k as i32)),
        ("KS", TemplateArg::Int(ks as i32)),
        ("N", TemplateArg::Int(n as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("RPS", TemplateArg::Int(rps as i32)),
        ("S1", TemplateArg::Int(s1 as i32)),
        ("S2", TemplateArg::Int(s2 as i32)),
        ("S3", TemplateArg::Int(s3 as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, 1, n],
        dtype: DType::BF16,
    }];
    spec.qualified_architectures = &["applegpu_g17d"];
    let grid = [32, (n / rps) * (top_k + 1), 1];
    (spec, grid, [32, top_k + 1, 1])
}

/// Qwen4's Seam 2-W8: [`mxfp8_down_shared_combine`] with the shared expert's
/// `down_proj` stored as affine 8-bit weights.
///
/// The shared simdgroup dequantizes inline, `w = scale * q + bias` per group of
/// `GS` columns, so the routed half is unchanged and only the shared half is
/// quantized. Opt-in.
///
/// Inputs: `x_act` BF16 `[1, 1, TOPK, 1, K]`; `w` U32 `[E, N, K / 4]`;
/// `scales` U8 `[E, N, K / 32]`; `rhs` U32 `[1, 1, TOPK]`; `scores` BF16
/// `[1, 1, TOPK]`; `sgu_buf` BF16 `[1, 1, ..]`, shared gate at `SG_OFF` and
/// shared up at `SU_OFF`; `gate_buf` BF16 `[1, 1, ..]`, combine gate at
/// `GATE_OFF`; `w_sq` U32 `[N, KS / 4]`, the affine bytes viewed as `uint8_t`;
/// `w_ss` and `w_sb` BF16 `[N, KS / GS]` group scales and biases.
/// Output: `out` BF16 `[1, 1, N]`.
/// Templates: `K`, `KS`, `GS`, `N`, `TOPK`, `RPS`, `SG_OFF`, `SU_OFF`,
/// `GATE_OFF`. `KS % 128 == 0`, `GS` in `{32, 64, 128}`, `KS % GS == 0`.
///
/// Returns `(spec, grid, threadgroup)` with the same geometry as
/// [`mxfp8_down_shared_combine`].
#[allow(clippy::too_many_arguments)]
pub fn mxfp8_down_shared_w8_combine(
    k: usize,
    ks: usize,
    gs: usize,
    n: usize,
    top_k: usize,
    rps: usize,
    sg_off: usize,
    su_off: usize,
    gate_off: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "mxfp8_down_shared_w8_combine",
        gpu_body!("mxfp8_down_shared_w8_combine.metal"),
    )
    .header(MXFP8_HEADER)
    .with_exactness(ExactnessClass::Quantized)
    .with_fp_contract_off();
    spec.inputs = vec![
        "x_act".into(),
        "w".into(),
        "scales".into(),
        "rhs".into(),
        "scores".into(),
        "sgu_buf".into(),
        "gate_buf".into(),
        "w_sq".into(),
        "w_ss".into(),
        "w_sb".into(),
    ];
    spec.templates = vec![
        ("K", TemplateArg::Int(k as i32)),
        ("KS", TemplateArg::Int(ks as i32)),
        ("GS", TemplateArg::Int(gs as i32)),
        ("N", TemplateArg::Int(n as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("RPS", TemplateArg::Int(rps as i32)),
        ("SG_OFF", TemplateArg::Int(sg_off as i32)),
        ("SU_OFF", TemplateArg::Int(su_off as i32)),
        ("GATE_OFF", TemplateArg::Int(gate_off as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, 1, n],
        dtype: DType::BF16,
    }];
    spec.qualified_architectures = &["applegpu_g17d"];
    let grid = [32, (n / rps) * (top_k + 1), 1];
    (spec, grid, [32, top_k + 1, 1])
}

/// Single-token MoE router: FP32 softmax over one BF16 logit row, descending
/// top-`K` by the BF16-rounded probability, and FP32 renormalization of the
/// selected probabilities.
///
/// One 32-thread simdgroup owns the whole row. Indices break probability ties
/// towards the higher expert id, and an expert that never reaches the top of
/// the key heap is reported as `NE`.
///
/// Inputs: `logits` BF16 `[1, 1, NE]`.
/// Outputs: `indices` U32 `[1, 1, K]`, `scores` BF16 `[1, 1, K]`.
/// Templates: `T` (BF16), `NE`, `K`. `NE % 128 == 0`, `NE <= 4096`, `0 < K <= NE`.
///
/// Returns `(spec, grid, threadgroup)` with `[32, 1, 1]` for both.
///
/// Exactness: [`ExactnessClass::Unspecified`]. ApxInf's `moe_decode.rs` opens
/// with "Bit-exact single-token MoE decode kernels", and no comparison with
/// MLX is recorded for this body. The `moe_router_softmax_topk` gate checks
/// the indices exactly and the scores to four BF16 ULP against a host model.
pub fn moe_router_softmax_topk(ne: usize, k: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "moe_router_softmax_topk",
        gpu_body!("moe_router_softmax_topk.metal"),
    )
    .header(include_hdr!("mlx_preamble.h").to_string() + include_hdr!("qwen4_moe_router_topk.h"));
    spec.inputs = vec!["logits".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::BF16)),
        ("NE", TemplateArg::Int(ne as i32)),
        ("K", TemplateArg::Int(k as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "indices".into(),
            shape: vec![1, 1, k],
            dtype: DType::U32,
        },
        OutputSpec {
            name: "scores".into(),
            shape: vec![1, 1, k],
            dtype: DType::BF16,
        },
    ];
    spec.qualified_architectures = &["applegpu_g17d"];
    (spec, [32, 1, 1], [32, 1, 1])
}
