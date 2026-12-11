//! Qwen4 decode-lane spec builders.
//!
//! Both specs set `qualified_architectures = ["applegpu_g17d"]`, the
//! architecture EngineTailor's qwen4 gate verified the Qwen4 model on. There is
//! no paired metalinfer receipt for them.

use crate::{DType, ExactnessClass, KernelSpec, OutputSpec, TemplateArg};

/// Head width the Gated-DeltaNet decode step and the pipelined recurrence are
/// compiled at. Both bodies address the key axis in 4-wide chunks across 32
/// lanes, which only tiles `Dk = 128`.
const DK: usize = 128;

/// Value head width of the decode step. Fixed like [`DK`]: the body splits the
/// 128 value rows of one head across 16 simdgroups.
const DV: usize = 128;

/// `gdn_decode_step`, one B=1, T=1 Gated-DeltaNet decode step in a single
/// launch (`kernels/gpu/gdn_decode_step.metal`).
///
/// The body fuses the causal depthwise conv over the three state rows and the
/// new `qkv` row with SiLU, the per-head L2 norm of Q and K times `q_scale`,
/// the `beta` and `g` gates, the FP32 delta recurrence against the
/// `[1, HV, DV, DK]` state, then RMSNorm and the `sigmoid(z)` output gate.
///
/// Inputs, in binding order: BF16 `qkv` `(1, 1, C)`, `z` `(1, 1, HV*DV)`,
/// `b_in` `(1, 1, HV)`, `a_in` `(1, 1, HV)`, `conv_state` `(1, 3, C)`,
/// `conv_w` `(C, 4, 1)`, `A_log` `(HV,)`, `dt_bias` `(HV,)`, `norm_w`
/// `(DV,)`; F32 `state_in` `(1, HV, DV, DK)`; and the two scalars, BF16
/// `q_scale` and F32 `eps`, which the body reads as `float(q_scale)` and
/// `float(eps)` and which therefore bind as shape-`[]` tensors.
/// Outputs: BF16 `conv_out` `(1, 3, C)`, F32 `state_out` `(1, HV, DV, DK)`,
/// BF16 `out` `(1, 1, HV*DV)`.
///
/// Templates: `T = BF16`, `HK`, `HV`, `DK = 128`, `DV = 128`,
/// `C = 2*HK*DK + HV*DV`. Dispatch: grid `[32, DV/8, HV]`, threadgroup
/// `[32, DV/8, 1]`, one 512-thread threadgroup per value head.
///
/// The host contract is `HK > 0` and `HK` dividing `HV`: the body maps a value
/// head to its key head with `hv / (HV / HK)`.
///
/// ApxInf's `gdn_decode.rs` calls the kernel "bit-exact" and says it matches
/// "the reference `FourValues` FP32 state and BF16 output bit-for-bit". That
/// is a claim against stock MLX, and no MLX reference was run for this spec,
/// so the exactness class is [`ExactnessClass::Unspecified`].
///
/// What was measured is the `qwen4_gdn_decode_step` and
/// `qwen4_gdn_decode_step_shared_keys` gates in `metalinfer-bench`. They run
/// the kernel against a host reference written from this body operation by
/// operation, reproducing every BF16 rounding, the FP32 multiply-adds the
/// compiler contracts to FMA, and both reduction trees. The kernel differs
/// from that reference, so it is not bit-identical to a host model of itself.
/// That is a statement about the host's libm, not about MLX.
///
/// `conv_out` matches bit for bit; its path calls no transcendental. The
/// `state_out` and `out` paths call `metal::precise::exp`, `rsqrt` and `log`,
/// whose device implementations differ from the host's by up to one ULP for
/// `exp` and `rsqrt` and three for `log`. Over 40 operand seeds at both
/// geometries that leaves `state_out` within 6.0e-8 absolute at a peak of
/// 0.48, about one FP32 ULP of the peak magnitude, and `out` within 4.9e-4,
/// which is two BF16 ULPs. Elements of `state_out` near zero deviate by more
/// than one ULP of their own magnitude, since the error is absolute rather
/// than relative.
///
/// The deviation is transcendental rounding, not reduction reordering: the
/// reference reproduces both simd trees exactly, so
/// [`ExactnessClass::ReorderedFp32`] would name the right tolerance for the
/// wrong reason. The MSL carries no `#pragma clang fp contract(off)`, so
/// `fp_contract_off` stays false and the body relies on the compiler
/// contracting the same way MLX's does.
pub fn gdn_decode_step(hk: usize, hv: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(
        hk > 0 && hv.is_multiple_of(hk),
        "gdn_decode_step needs HK > 0 dividing HV, got HK={hk} HV={hv}"
    );
    let channels = 2 * hk * DK + hv * DV;
    let mut spec = KernelSpec::new("gdn_decode_step", gpu_body!("gdn_decode_step.metal"));
    spec.header = include_hdr!("mlx_preamble.h").to_string() + include_hdr!("qwen4_gdn_decode.h");
    spec.inputs = [
        "qkv",
        "z",
        "b_in",
        "a_in",
        "conv_state",
        "conv_w",
        "q_scale",
        "A_log",
        "dt_bias",
        "state_in",
        "norm_w",
        "eps",
    ]
    .iter()
    .map(|name| name.to_string())
    .collect();
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::BF16)),
        ("HK", TemplateArg::Int(hk as i32)),
        ("HV", TemplateArg::Int(hv as i32)),
        ("DK", TemplateArg::Int(DK as i32)),
        ("DV", TemplateArg::Int(DV as i32)),
        ("C", TemplateArg::Int(channels as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "conv_out".into(),
            shape: vec![1, 3, channels],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "state_out".into(),
            shape: vec![1, hv, DV, DK],
            dtype: DType::F32,
        },
        OutputSpec {
            name: "out".into(),
            shape: vec![1, 1, hv * DV],
            dtype: DType::BF16,
        },
    ];
    spec.qualified_architectures = &["applegpu_g17d"];
    spec.exactness = ExactnessClass::Unspecified;
    (spec, [32, DV / 8, hv], [32, DV / 8, 1])
}

/// `gated_delta_pipelined_16`, the software-pipelined blocked-sequential gated
/// delta recurrence (`kernels/gpu/gated_delta_pipelined_16.metal`).
///
/// For each value head and time step `t`, with `S` the `[Dv, Dk]` state, the
/// body computes `S = g_t S`, `S += k_t (beta_t (v_t - S k_t))^T`, `y_t = S q_t`.
/// It walks the sequence in blocks of 12 with the next block's operands fetched
/// ahead, and reduces over `Dk` in FP32 by `simd_shuffle_xor(4, 2, 1)`.
///
/// Inputs, in binding order: BF16 `q` and `k` `(1, L, Hk, Dk)`, BF16 `v`
/// `(1, L, Hv, Dv)`, F32 `g` `(1, L, Hv)`, BF16 `beta` `(1, L, Hv)`, F32
/// `state` `(1, Hv, Dv, Dk)`, and the I32 scalar `length`, which the body reads
/// as `const int T = length` and which therefore binds as a shape-`[]` tensor.
/// Outputs: BF16 `y` `(1, L, Hv, Dv)`, F32 `next_state` `(1, Hv, Dv, Dk)`.
///
/// Templates: `InT = BF16`, `Dk`, `Dv`, `Hk`, `Hv`. Dispatch: grid
/// `[128 * (Dv/16), Hv, 1]`, threadgroup `[128, 1, 1]`; 16 value rows per
/// threadgroup, 8 lanes per row.
///
/// The host contract is `Dk == 128`, `Dv % 16 == 0`, `Hk > 0`, `Hk` dividing
/// `Hv`, and `L > 0`.
///
/// The spec declares [`ExactnessClass::ReorderedFp32`]: the body reduces over
/// `Dk` in FP32, eight lanes at a time, where the reference sums in index
/// order. What was measured is the two `qwen4_gated_delta_pipelined_16*`
/// gates, against a host reference of the recurrence in f64. At Qwen4's head
/// geometry `next_state` is within 3.7e-8 at a peak of 0.227 and `y` within
/// 9.7e-4 at a peak of 0.469, which is one BF16 ULP. No comparison with MLX's
/// own kernel exists. The MSL carries no `#pragma clang fp contract(off)`, so
/// `fp_contract_off` stays false.
pub fn gated_delta_pipelined_16(
    dk: usize,
    dv: usize,
    hk: usize,
    hv: usize,
    length: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(
        dk == DK,
        "gated_delta_pipelined_16 needs Dk == {DK}, got {dk}"
    );
    assert!(
        dv > 0 && dv.is_multiple_of(16),
        "gated_delta_pipelined_16 needs Dv a positive multiple of 16, got {dv}"
    );
    assert!(
        hk > 0 && hv.is_multiple_of(hk),
        "gated_delta_pipelined_16 needs Hk > 0 dividing Hv, got Hk={hk} Hv={hv}"
    );
    assert!(
        length > 0,
        "gated_delta_pipelined_16 needs a nonempty sequence"
    );
    let mut spec = KernelSpec::new(
        "gated_delta_pipelined_16",
        gpu_body!("gated_delta_pipelined_16.metal"),
    );
    spec.inputs = ["q", "k", "v", "g", "beta", "state", "length"]
        .iter()
        .map(|name| name.to_string())
        .collect();
    spec.templates = vec![
        ("InT", TemplateArg::DType(DType::BF16)),
        ("Dk", TemplateArg::Int(dk as i32)),
        ("Dv", TemplateArg::Int(dv as i32)),
        ("Hk", TemplateArg::Int(hk as i32)),
        ("Hv", TemplateArg::Int(hv as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "y".into(),
            shape: vec![1, length, hv, dv],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "next_state".into(),
            shape: vec![1, hv, dv, dk],
            dtype: DType::F32,
        },
    ];
    spec.qualified_architectures = &["applegpu_g17d"];
    spec.exactness = ExactnessClass::ReorderedFp32;
    (spec, [128 * (dv / 16), hv, 1], [128, 1, 1])
}
