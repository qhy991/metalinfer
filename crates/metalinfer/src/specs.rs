//! Spec builders for the kernels that have a bench harness in this repo.
//!
//! Each builder reads its MSL body from `kernels/gpu/` or `kernels/ane/` at
//! compile time and returns a [`KernelSpec`](crate::KernelSpec). Geometry is
//! not in the spec. The caller passes it at launch, because these kernels
//! take their dispatch size from the input shapes.

use crate::{DType, KernelSpec, OutputSpec, TemplateArg};

/// Read a kernel body from `kernels/gpu/`.
macro_rules! gpu_body {
    ($file:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/gpu/", $file))
    };
}

/// Read a shared MSL header from `kernels/include/`.
macro_rules! include_hdr {
    ($file:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/include/", $file))
    };
}

/// Contract-off preamble apxinf passes as the `MetalKernel` header for the
/// MoE combine and prefill residual out kernels.
const NO_FMA: &str = "\n#pragma clang fp contract(off)\n";

/// `packed_residual_rmsnorm`, fused residual add and RMSNorm over one BF16
/// row of width [`crate::shapes::PACKED_RMS_WIDTH`].
///
/// Inputs are `x`, `delta`, `weight`. The output `packed` holds the residual
/// in its first half and the normalized, weighted values in its second half.
/// The source names `EPSILON`, which is replaced with the checkpoint epsilon
/// before the wrapper builds the signature.
pub fn packed_residual_rmsnorm(epsilon: f32) -> Result<KernelSpec, crate::Error> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(crate::Error::Compile {
            name: "packed_residual_rmsnorm".to_string(),
            message: "epsilon must be finite and positive".to_string(),
        });
    }
    let source = gpu_body!("packed_residual_rmsnorm.metal")
        .replace("EPSILON", &format!("{epsilon:.12e}f"));
    let mut spec = KernelSpec::new(
        format!("packed_residual_rmsnorm_eps_{:08x}", epsilon.to_bits()),
        source,
    );
    spec.inputs = vec!["x".into(), "delta".into(), "weight".into()];
    spec.header = "#pragma clang fp contract(off)\n".into();
    spec.templates = vec![("T", TemplateArg::DType(DType::BF16))];
    spec.output_shapes = vec![OutputSpec {
        name: "packed".into(),
        shape: vec![crate::shapes::PACKED_RMS_LEN],
        dtype: DType::BF16,
    }];
    spec.qualified_architectures = &["applegpu_g16g"];
    Ok(spec)
}

/// `rmsnorm_bf16`, the baseline arm. Same two-stage reduction as the fused
/// kernel, so the two arms are bit-exact.
pub fn rmsnorm_bf16(epsilon: f32) -> Result<KernelSpec, crate::Error> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(crate::Error::Compile {
            name: "rmsnorm_bf16".to_string(),
            message: "epsilon must be finite and positive".to_string(),
        });
    }
    let source = gpu_body!("rmsnorm_bf16.metal")
        .replace("EPSILON", &format!("{epsilon:.12e}f"));
    let mut spec = KernelSpec::new("rmsnorm_bf16".to_string(), source);
    spec.inputs = vec!["x".into(), "weight".into()];
    spec.header = "#pragma clang fp contract(off)\n".into();
    spec.templates = vec![("T", TemplateArg::DType(DType::BF16))];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![crate::shapes::PACKED_RMS_WIDTH],
        dtype: DType::BF16,
    }];
    Ok(spec)
}

/// `add_bf16`, the other baseline arm. Elementwise BF16 add.
pub fn add_bf16() -> KernelSpec {
    let mut spec = KernelSpec::new("add_bf16", gpu_body!("add_bf16.metal").to_string());
    spec.inputs = vec!["a".into(), "b".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::BF16)),
        ("N", TemplateArg::Int(crate::shapes::PACKED_RMS_WIDTH as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![crate::shapes::PACKED_RMS_WIDTH],
        dtype: DType::BF16,
    }];
    spec
}

/// `causal_depthwise_conv`, BF16 depthwise causal convolution over `[1,L,C]`
/// with zero history. The bench uses this to exercise the launcher's
/// template and shape-driven geometry path.
pub fn causal_depthwise_conv(channels: usize) -> KernelSpec {
    let mut spec = KernelSpec::new(
        "causal_depthwise_conv",
        gpu_body!("causal_depthwise_conv.metal").to_string(),
    );
    spec.inputs = vec!["x".into(), "weight".into(), "length".into(), "kernel_size".into()];
    spec.templates = vec![
        ("InT", TemplateArg::DType(DType::BF16)),
        ("C", TemplateArg::Int(channels as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, 0, channels],
        dtype: DType::BF16,
    }];
    spec
}

// ---- Inkling-2 Tier-1 kernels (apxinf PR #270 / #271) -----------------------

/// Deterministic per-(seed, pos, token) Gumbel(0, 1) noise via SplitMix64.
/// Matches `et_gumbel` in `kernels/include/gumbel_splitmix64.h`.
#[inline]
pub fn gumbel_noise_f32(seed: u64, pos: u32, token: u32) -> f32 {
    let mut x = seed
        ^ u64::from(pos).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(token).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = (((x >> 40) & 0x00FF_FFFF) as f32 + 0.5) * (1.0 / 16_777_216.0);
    -(-u.ln()).ln()
}

/// Four BF16 GDN projections of one input. The last two are small enough
/// for MLX's eight-way K split. QKV and Z rows keep the standard SIMD tree.
pub fn gdn_input_gemv(
    width: usize, hk: usize, hv: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(hk > 0 && hv >= 4 && hv % hk == 0);
    assert!(width % 128 == 0 && width >= 16 * hv && width < 16 * hv * 128);
    let channels = (2 * hk + hv) * 128;
    let tm = 4;
    let mut spec = KernelSpec::new("gdn_input_gemv", gpu_body!("gdn_input_gemv.metal"));
    spec.header = include_hdr!("multirow_gemv.h").into();
    spec.inputs = ["x", "w_qkv", "w_z", "w_a", "w_b"].map(String::from).to_vec();
    spec.templates = vec![
        ("IN", TemplateArg::Int(width as i32)),
        ("HK", TemplateArg::Int(hk as i32)),
        ("HV", TemplateArg::Int(hv as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec { name: "qkv".into(), shape: vec![1, 1, channels], dtype: DType::BF16 },
        OutputSpec { name: "z".into(), shape: vec![1, 1, hv, 128], dtype: DType::BF16 },
        OutputSpec { name: "a_out".into(), shape: vec![1, 1, hv], dtype: DType::BF16 },
        OutputSpec { name: "b_out".into(), shape: vec![1, 1, hv], dtype: DType::BF16 },
    ];
    let groups = (channels + hv * 128) / (8 * tm) + 2 * hv.div_ceil(4);
    (spec, [256 * groups, 1, 1], [256, 1, 1])
}

/// Conventions for MLX-compatible Gated DeltaNet operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnVariant {
    /// BF16 normalization and softplus, SiLU output gate.
    Qwen35,
    /// FP32 normalization and softplus, sigmoid output gate.
    Qwen4,
}

impl GdnVariant {
    fn qk_dtype(self) -> DType {
        match self {
            Self::Qwen35 => DType::BF16,
            Self::Qwen4 => DType::F32,
        }
    }
}

/// One MLX-style BF16 Gated DeltaNet decode step, single batch and token.
/// Inputs are QKV, Z, A, B, convolution history, four taps per channel,
/// FP32 recurrent state, A_log, dt_bias, normalization weights and [eps].
/// Dispatch [512, 1, value_heads] in groups of [512, 1, 1].
pub fn gdn_decode_step(key_heads: usize, value_heads: usize, norm_type: DType) -> KernelSpec {
    gdn_decode_step_with_variant(key_heads, value_heads, norm_type, GdnVariant::Qwen35)
}

/// Same arguments and dispatch as `gdn_decode_step`, with explicit per-model conventions.
pub fn gdn_decode_step_with_variant(
    key_heads: usize, value_heads: usize, norm_type: DType, variant: GdnVariant,
) -> KernelSpec {
    assert!(key_heads > 0 && value_heads > 0 && value_heads % key_heads == 0);
    assert!(matches!(norm_type, DType::BF16 | DType::F32));
    let channels = 128 * (2 * key_heads + value_heads);
    let mut spec = KernelSpec::new("gdn_decode_step", gpu_body!("gdn_decode_step.metal"));
    spec.header = [include_hdr!("bf16_math.h"), include_hdr!("gdn_mlx.h")].join("\n");
    spec.inputs = ["qkv", "z", "a_in", "b_in", "conv_state", "conv_w", "state_in",
                   "A_log", "dt_bias", "norm_w", "params_f"].map(String::from).to_vec();
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::BF16)),
        ("W", TemplateArg::DType(norm_type)),
        ("QK", TemplateArg::DType(variant.qk_dtype())),
        ("SIGMOID", TemplateArg::Bool(variant == GdnVariant::Qwen4)),
        ("C", TemplateArg::Int(channels as i32)),
        ("DK", TemplateArg::Int(128)),
        ("DV", TemplateArg::Int(128)),
        ("HK", TemplateArg::Int(key_heads as i32)),
        ("HV", TemplateArg::Int(value_heads as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec { name: "out".into(), shape: vec![1, 1, value_heads, 128], dtype: DType::BF16 },
        OutputSpec { name: "conv_out".into(), shape: vec![1, 3, channels], dtype: DType::BF16 },
        OutputSpec { name: "state_out".into(), shape: vec![1, value_heads, 128, 128], dtype: DType::F32 },
    ];
    spec
}

/// Decode with A and B projections fused into the convolution stage.
/// Replace the two projected tensors with weight matrices and append
/// the BF16 input row. For affine Q4 append A scales, A biases, B scales
/// and B biases, each BF16 [value_heads, k / 64].
pub fn gdn_decode_with_gates(
    k: usize, norm_type: DType, variant: GdnVariant,
) -> KernelSpec {
    let (hv, define) = match (k, variant) {
        (1024, GdnVariant::Qwen35) => (16, "#define MI_GDN_BF16_GATES 1"),
        (2048, GdnVariant::Qwen4) => (32, "#define MI_GDN_BF16_GATES 1"),
        (4096, GdnVariant::Qwen35) => (32, "#define MI_GDN_Q4_GATES 1"),
        _ => panic!("unsupported GDN gate projections"),
    };
    let mut spec = gdn_decode_step_with_variant(16, hv, norm_type, variant);
    spec.name = "gdn_decode_with_gates".into();
    spec.header.push_str(&format!("\n{define}\n"));
    spec.inputs.push("gate_x".into());
    if k == 4096 {
        spec.header.push_str(include_hdr!("affine_q4.h"));
        spec.inputs.extend(["a_scale", "a_bias", "b_scale", "b_bias"].map(String::from));
    }
    spec.templates.push(("IN", TemplateArg::Int(k as i32)));
    spec
}

/// RMSNorm and SiLU gate after the GDN recurrence. Inputs are BF16 x
/// and z [batch, length, heads, 128], weight [128] and FP32 epsilon [1].
pub fn gdn_output(
    batch: usize, length: usize, heads: usize, norm_type: DType,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    gdn_output_with_variant(batch, length, heads, norm_type, GdnVariant::Qwen35)
}

/// Select the final activation for the given GDN variant.
pub fn gdn_output_with_variant(
    batch: usize, length: usize, heads: usize, norm_type: DType, variant: GdnVariant,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(batch > 0 && length > 0 && heads > 0);
    assert!(matches!(norm_type, DType::BF16 | DType::F32));
    let mut spec = KernelSpec::new("gdn_output", gpu_body!("gdn_output.metal"));
    spec.header = include_hdr!("gdn_mlx.h").into();
    spec.inputs = ["x", "z", "norm_w", "params_f"].map(String::from).to_vec();
    spec.templates = vec![("W", TemplateArg::DType(norm_type)),
                          ("SIGMOID", TemplateArg::Bool(variant == GdnVariant::Qwen4))];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(), shape: vec![batch, length, heads, 128], dtype: DType::BF16,
    }];
    (spec, [batch * length * heads * 32, 1, 1], [256, 1, 1])
}

/// MLX-style GDN prefill inputs and history update, four convolution taps.
/// QKV, A, B, history, conv weights, A_log (BF16 or F32) and dt_bias.
pub fn gdn_prefill_inputs(
    batch: usize, length: usize, hk: usize, hv: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    gdn_prefill_inputs_with_variant(batch, length, hk, hv, GdnVariant::Qwen35)
}

/// Select the precision of the Q/K outputs and softplus computation.
pub fn gdn_prefill_inputs_with_variant(
    batch: usize, length: usize, hk: usize, hv: usize, variant: GdnVariant,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(batch > 0 && length > 0 && hk > 0 && hv > 0 && hv % hk == 0);
    let channels = 128 * (2 * hk + hv);
    let mut spec = KernelSpec::new("gdn_prefill_inputs", gpu_body!("gdn_prefill_inputs.metal"));
    spec.header = [include_hdr!("bf16_math.h"), include_hdr!("gdn_mlx.h")].join("\n");
    spec.inputs = ["qkv", "a_in", "b_in", "history", "conv_w", "A_log", "dt_bias"]
        .map(String::from).to_vec();
    spec.templates = vec![
        ("QK", TemplateArg::DType(variant.qk_dtype())),
        ("HK", TemplateArg::Int(hk as i32)),
        ("HV", TemplateArg::Int(hv as i32)),
        ("C", TemplateArg::Int(channels as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec { name: "q".into(), shape: vec![batch, length, hk, 128], dtype: variant.qk_dtype() },
        OutputSpec { name: "k".into(), shape: vec![batch, length, hk, 128], dtype: variant.qk_dtype() },
        OutputSpec { name: "v".into(), shape: vec![batch, length, hv, 128], dtype: DType::BF16 },
        OutputSpec { name: "g".into(), shape: vec![batch, length, hv], dtype: DType::F32 },
        OutputSpec { name: "beta".into(), shape: vec![batch, length, hv], dtype: DType::BF16 },
        OutputSpec { name: "next_history".into(), shape: vec![batch, 3, channels], dtype: DType::BF16 },
    ];
    (spec, [32, length, batch * (2 * hk + hv)], [32, 4, 1])
}

/// BF16 unmasked recurrence over pre-normalized queries and keys.
/// q/k [B, L, Hk, 128], v [B, L, Hv, 128], g (FP32) and beta [B, L, Hv],
/// recurrent state [B, Hv, 128, 128] (FP32). Sequence length is read from q.
pub fn gated_delta_prefill(
    batch: usize, length: usize, hk: usize, hv: usize, lanes: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(batch > 0 && length > 0 && hk > 0 && hv > 0 && hv % hk == 0);
    assert!(matches!(lanes, 4 | 8 | 16 | 32));
    let mut spec = KernelSpec::new("gated_delta_prefill", gpu_body!("gated_delta_prefill.metal"));
    spec.header = include_hdr!("gdn_mlx.h").to_string();
    spec.inputs = ["q", "k", "v", "g", "beta", "state"].map(String::from).to_vec();
    spec.templates = vec![
        ("HK", TemplateArg::Int(hk as i32)),
        ("HV", TemplateArg::Int(hv as i32)),
        ("LANES", TemplateArg::Int(lanes as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec { name: "y".into(), shape: vec![batch, length, hv, 128], dtype: DType::BF16 },
        OutputSpec { name: "next_state".into(), shape: vec![batch, hv, 128, 128], dtype: DType::F32 },
    ];
    (spec, [32, 4 * lanes, batch * hv], [32, 2, 1])
}

/// Two BF16 projections [out_dim, k] and a shared [rows, k] input.
/// Outputs the SwiGLU activation with BF16 rounding after each projection.
pub fn swiglu_gemv(rows: usize, k: usize, out_dim: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && k > 0 && k % 128 == 0 && out_dim > 0);
    let mut spec = KernelSpec::new("swiglu_gemv", gpu_body!("swiglu_gemv.metal"));
    spec.header = include_hdr!("bf16_math.h").to_string();
    spec.inputs = ["gate", "up", "x"].map(String::from).to_vec();
    let tm = if (out_dim, k) == (512, 2048) && crate::device::system_architecture() == "applegpu_g17d" {
        1
    } else {
        2
    };
    spec.templates = vec![
        ("IN", TemplateArg::Int(k as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(), shape: vec![rows, out_dim], dtype: DType::BF16,
    }];
    (spec, [32, out_dim.div_ceil(tm), rows], [32, 4, 1])
}

/// Encode groups of 128 BF16 values. Descriptors equal to 256 must
/// be remapped to their offset in the raw group buffer before GEMV.
pub fn lossless_bf16_pack(groups: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(groups > 0 && groups <= i32::MAX as usize / 128);
    let mut spec = KernelSpec::new("lossless_bf16_pack", gpu_body!("lossless_bf16_pack.metal"));
    spec.header = include_hdr!("lossless_bf16.h").into();
    spec.inputs = vec!["weight".into()];
    spec.output_shapes = [("payload", 32), ("exponent", 16), ("descriptors", 1)]
        .map(|(key, size)| OutputSpec {
            name: key.into(), shape: vec![groups * size], dtype: DType::U32,
        }).to_vec();
    (spec, [32 * groups, 1, 1], [256, 1, 1])
}

/// Pack two [N,K] gate and up weights in alternating row order, without
/// first allocating the combined matrix.
pub fn lossless_bf16_pack_pair(k: usize, n: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(k > 0 && k % 128 == 0 && n > 0 && n <= i32::MAX as usize / 2 / k);
    let (mut spec, grid, group) = lossless_bf16_pack(n * 2 * (k / 128));
    spec.name = "lossless_bf16_pack_pair".into();
    spec.source = gpu_body!("lossless_bf16_pack_pair.metal").into();
    spec.inputs.push("up".into());
    spec.templates = vec![("G", TemplateArg::Int((k / 128) as i32))];
    (spec, grid, group)
}

/// Finalize descriptors and gather uncompressed groups from [weight, up,
/// bases, ranks]. Pass weight again for up in the single-matrix case.
/// Ranks are the inclusive prefix sum of (bases == 256), ending at raw.
pub fn lossless_bf16_compact(
    k: usize, n: usize, swiglu: bool, raw: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let planes = if swiglu { 2 } else { 1 };
    assert!(k > 0 && k % 128 == 0 && n > 0 && n <= i32::MAX as usize / planes / k);
    let groups = n * planes * (k / 128);
    assert!((1..=groups).contains(&raw));
    let mut spec = KernelSpec::new(
        "lossless_bf16_compact", gpu_body!("lossless_bf16_compact.metal"),
    );
    spec.header = include_hdr!("lossless_bf16.h").into();
    spec.inputs = ["weight", "up", "bases", "ranks"].map(String::from).to_vec();
    spec.templates = vec![
        ("G", TemplateArg::Int((k / 128) as i32)),
        ("SWIGLU", TemplateArg::Int(swiglu as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec { name: "descriptors".into(), shape: vec![groups], dtype: DType::U32 },
        OutputSpec { name: "overflow".into(), shape: vec![raw, 128], dtype: DType::BF16 },
    ];
    (spec, [groups, 1, 1], [256, 1, 1])
}

/// Lossless BF16 vector projection using separate sign/mantissa bytes,
/// exponent nibbles, group descriptors and uncompressed fallback groups.
pub fn lossless_bf16_gemv(
    rows: usize,
    k: usize,
    n: usize,
    swiglu: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, _, _) = swiglu_gemv(rows, k, n);
    assert!(n.checked_mul(k).and_then(|m| m.checked_mul(if swiglu { 2 } else { 1 }))
        .is_some_and(|m| m <= i32::MAX as usize));
    let split = swiglu && (n, k) == (512, 2048)
        && crate::device::system_architecture() == "applegpu_g17d";
    let tm = if swiglu && k >= 2048 && !split { 2 } else if !swiglu && n >= 65536 { 8 } else { 1 };
    spec.name = "lossless_bf16_gemv".into();
    spec.source = gpu_body!("lossless_bf16_gemv.metal").into();
    spec.inputs = ["payload", "exponent", "descriptors", "overflow", "x"]
        .map(String::from).to_vec();
    spec.templates = [("IN", k), ("OUT", n), ("TM", tm), ("SWIGLU", swiglu as usize),
                      ("FUSED_SILU", 0), ("SPLIT_PAIR", split as usize)]
        .map(|(key, value)| (key.into(), TemplateArg::Int(value as i32)))
        .to_vec();
    let group = if split { [64, 1, 1] } else { [32, 4, 1] };
    (spec, [group[0], n.div_ceil(tm), rows], group)
}

/// Pack one frozen projection or a pair in one pass. Keep the sources for
/// use with `lossless_bf16_shared_gemv`. Descriptor 255 selects a raw group.
pub fn lossless_bf16_shared_pack(
    k: usize, n: usize, swiglu: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(k > 0 && k % 128 == 0 && n > 0 && n <= i32::MAX as usize / k);
    let (mut spec, grid, group) = if swiglu {
        lossless_bf16_pack_pair(k, n)
    } else {
        lossless_bf16_pack(n * (k / 128))
    };
    spec.name.push_str("_shared");
    spec.output_shapes[2].dtype = DType::U8;
    (spec, grid, group)
}

/// Project from the three shared planes and the original frozen weights.
/// Bind [payload, exponent, descriptors, weight, up, x]. Repeat weight for
/// up in the single-projection case.
pub fn lossless_bf16_shared_gemv(
    rows: usize, k: usize, n: usize, swiglu: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, grid, group) = lossless_bf16_gemv(rows, k, n, swiglu);
    spec.name.push_str("_shared");
    spec.header.push_str("\n#define MI_BF16_SOURCE_FALLBACK 1\n");
    spec.inputs = ["payload", "exponent", "descriptors", "weight", "up", "x"]
        .map(String::from).to_vec();
    (spec, grid, group)
}

/// Metal 4 BF16 SwiGLU prefill. Inputs [gate, up, x] with gate and up
/// [out_dim, k] and x [rows, k]. All dimensions are multiples of 64.
pub fn mpp_swiglu_gemm(rows: usize, k: usize, out_dim: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!([rows, k, out_dim].iter().all(|&n| n > 0 && n % 64 == 0));
    let stripe = match (out_dim, k, rows) {
        (12288, 4096, 128 | 256 | 512 | 1024 | 2048)
        | (25600, 5120, 512 | 1024 | 2048)
            if crate::device::system_architecture() == "applegpu_g17d" => rows / 64,
        _ => 1,
    };
    let mut spec = KernelSpec::new("mpp_swiglu_gemm", gpu_body!("mpp_swiglu_gemm.metal"));
    spec.header = [include_hdr!("metal_tensor_mpp.h"), include_hdr!("bf16_math.h")].join("\n");
    spec.inputs = ["gate", "up", "x"].map(String::from).to_vec();
    spec.templates = vec![
        ("M", TemplateArg::Int(rows as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(out_dim as i32)),
        ("BM", TemplateArg::Int(64)),
        ("BN", TemplateArg::Int(64)),
        ("BK", TemplateArg::Int(64)),
        ("SG", TemplateArg::Int(4)),
        ("STRIPE", TemplateArg::Int(stripe as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(), shape: vec![rows, out_dim], dtype: DType::BF16,
    }];
    (spec, [128 * (out_dim / 64) * stripe, rows / (64 * stripe), 1], [128, 1, 1])
}

/// Geometry helper `(bm, bn, sm, sn, tm, tn)` matching `exact_gemv.rs`.
pub fn gemv_params(n_out: usize, k: usize) -> (usize, usize, usize, usize, usize, usize) {
    let (mut tm, tn, mut sm, mut sn, mut bn) = (4usize, 4usize, 1usize, 32usize, 1usize);
    let mut bm = if n_out >= 4096 { 8 } else { 4 };
    if k <= 64 {
        bm = 1;
        sm = 8;
        sn = 4;
    } else if k >= 16 * n_out {
        bm = 1;
        bn = 8;
    }
    if n_out < tm {
        tm = 1;
    }
    (bm, bn, sm, sn, tm, tn)
}

mod nucleus;
pub use nucleus::{sample_nucleus, sample_radix_byte, sample_radix_pass};

mod experts;
pub use experts::{
    bf16_moe, block_fp8_moe, moe_affine_q4, moe_slot_m4_qmv, moe_slot_m4_qmv_swiglu,
    moe_slot_plan_m4, with_moe_fused_dot, with_vectorized_fp8, MoeRouting, MoeStage,
};

/// Decode-bit-exact multi-row GEMV (`kernels/gpu/multirow_gemv_bf16.metal`).
/// Returns `(spec, grid, threadgroup)`.
pub fn multirow_gemv_bf16(
    dtype: DType,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (bm, bn, sm, sn, tm, tn) = gemv_params(out_dim, in_dim);
    let per_tgp = bm * sm * tm;
    let threads = 32 * bn * bm;
    let n_tgp = out_dim.div_ceil(per_tgp);
    let mut spec = KernelSpec::new("multirow_gemv_bf16", gpu_body!("multirow_gemv_bf16.metal"));
    spec.header = include_hdr!("multirow_gemv.h").to_string();
    spec.inputs = vec!["mat".into(), "vec".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("R", TemplateArg::Int(rows as i32)),
        ("IN", TemplateArg::Int(in_dim as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("BM", TemplateArg::Int(bm as i32)),
        ("BN", TemplateArg::Int(bn as i32)),
        ("SM", TemplateArg::Int(sm as i32)),
        ("SN", TemplateArg::Int(sn as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
        ("TN", TemplateArg::Int(tn as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, out_dim],
        dtype,
    }];
    (spec, [n_tgp * threads, 1, 1], [threads, 1, 1])
}

/// 3-way routed sliding-attention `in_proj` GEMV (`kernels/gpu/multirow_gemv_qkv3.metal`).
/// Routes rows `[0..c0)`, `[c0..c1)`, `[c1..c2)` to the 3 input slices of `vec` `[3, R, IN]`.
/// Any trailing rows from c2 to out_dim use the first slice.
/// Returns `(spec, grid, threadgroup)`.
pub fn multirow_gemv_qkv3(
    dtype: DType,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    c0: usize,
    c1: usize,
    c2: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (bm, bn, sm, sn, tm, tn) = gemv_params(out_dim, in_dim);
    // A tile uses exactly one input slice. Never straddle a routing boundary.
    let tm = if (c0 | c1 | c2) % tm == 0 { tm } else { 1 };
    let per_tgp = bm * sm * tm;
    let threads = 32 * bn * bm;
    let n_tgp = out_dim.div_ceil(per_tgp);
    let mut spec = KernelSpec::new("multirow_gemv_qkv3", gpu_body!("multirow_gemv_qkv3.metal"));
    spec.header = include_hdr!("multirow_gemv.h").to_string();
    spec.inputs = vec!["mat".into(), "vec".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("R", TemplateArg::Int(rows as i32)),
        ("IN", TemplateArg::Int(in_dim as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("C0", TemplateArg::Int(c0 as i32)),
        ("C1", TemplateArg::Int(c1 as i32)),
        ("C2", TemplateArg::Int(c2 as i32)),
        ("BM", TemplateArg::Int(bm as i32)),
        ("BN", TemplateArg::Int(bn as i32)),
        ("SM", TemplateArg::Int(sm as i32)),
        ("SN", TemplateArg::Int(sn as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
        ("TN", TemplateArg::Int(tn as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, out_dim],
        dtype,
    }];
    (spec, [n_tgp * threads, 1, 1], [threads, 1, 1])
}

/// Certified Q8 g64 LM-head upper/lower bound screen (`kernels/gpu/q8_screen_lm_head.metal`).
/// Uses `TM = 1` automatically for `rows > 4` to avoid register spills.
/// Returns `(spec, grid, threadgroup)`.
pub fn q8_screen_lm_head(
    dtype: DType,
    rows: usize,
    hidden: usize,
    vocab: usize,
    vocab_unpadded: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let bm = 8usize;
    let tm = if rows > 4 { 1usize } else { 2usize };
    let ntg = vocab.div_ceil(tm * bm);
    let mut spec = KernelSpec::new("q8_screen_lm_head", gpu_body!("q8_screen_lm_head.metal"));
    spec.inputs = vec![
        "wq".into(),
        "sc".into(),
        "bi".into(),
        "err".into(),
        "x".into(),
        "ca".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("R", TemplateArg::Int(rows as i32)),
        ("H", TemplateArg::Int(hidden as i32)),
        ("V", TemplateArg::Int(vocab as i32)),
        ("VU", TemplateArg::Int(vocab_unpadded as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
        ("BM", TemplateArg::Int(bm as i32)),
        ("NTG", TemplateArg::Int(ntg as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "upper".into(),
            shape: vec![rows, vocab],
            dtype: DType::F32,
        },
        OutputSpec {
            name: "tgmax".into(),
            shape: vec![rows, ntg],
            dtype: DType::F32,
        },
    ];
    (spec, [ntg * 32 * bm, 1, 1], [32 * bm, 1, 1])
}

/// One BF16 vector, width 1024 or 2048. Per row, pack eight affine codes
/// per packet. Store the low words first, then the remaining bytes.
/// Scales, biases and conservative L2 residuals are BF16 per 64 weights.
/// The two F32 group statistics are sum(x) and norm(x).
pub fn compact_screen_lm_head(
    hidden: usize,
    vocab: usize,
    bits: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(matches!(hidden, 1024 | 2048) && (1..=262144).contains(&vocab));
    assert!((4..=5).contains(&bits));
    let (tm, bm) = (2, 8);
    let mut spec = KernelSpec::new("compact_screen_lm_head", gpu_body!("compact_screen_lm_head.metal"));
    spec.inputs = ["codes", "scales", "biases", "errors", "x", "sums", "norms"]
        .map(String::from)
        .to_vec();
    spec.templates = [("H", hidden), ("V", vocab), ("TM", tm), ("BITS", bits)]
        .map(|(name, n)| (name.into(), TemplateArg::Int(n as i32)))
        .to_vec();
    spec.output_shapes = ["estimate", "upper"]
        .map(|name| OutputSpec { name: name.into(), shape: vec![vocab], dtype: DType::F32 })
        .to_vec();
    let threads = 32 * bm;
    (spec, [vocab.div_ceil(tm * bm) * threads, 1, 1], [threads, 1, 1])
}

/// Atomic sparse candidate selector for certified LM-head screening
/// (`kernels/gpu/q8_screen_select.metal`).
pub fn q8_screen_select(rows: usize, vocab: usize, cap: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("q8_screen_select", gpu_body!("q8_screen_select.metal"))
        .with_atomic_outputs()
        .with_init_value(0.0);
    spec.inputs = vec!["upper".into(), "thr".into()];
    spec.templates = vec![
        ("R", TemplateArg::Int(rows as i32)),
        ("V", TemplateArg::Int(vocab as i32)),
        ("CAP", TemplateArg::Int(cap as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "count".into(),
            shape: vec![1],
            dtype: DType::U32,
        },
        OutputSpec {
            name: "cand".into(),
            shape: vec![cap],
            dtype: DType::U32,
        },
    ];
    spec
}

/// Split-KV multi-row banded / sliding-window verify attention pass 1
/// (`kernels/gpu/xattn_pass1_rows.metal`).
/// Dispatch with `grid = [32 * hkv, gqa * rows, blocks]`, `threadgroup = [32, gqa * rows, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn xattn_pass1_rows(
    dtype: DType,
    head_dim: usize,
    hq: usize,
    gqa: usize,
    rows: usize,
    rel_width: usize,
    window: usize,
    blocks: usize,
) -> KernelSpec {
    let mut spec = KernelSpec::new("xattn_pass1_rows", gpu_body!("xattn_pass1_rows.metal")).strided();
    spec.header = include_hdr!("limits.h").to_string();
    spec.inputs = vec![
        "q".into(),
        "k".into(),
        "v".into(),
        "rel".into(),
        "sinks".into(),
        "scale".into(),
        "dims".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("D", TemplateArg::Int(head_dim as i32)),
        ("HQ", TemplateArg::Int(hq as i32)),
        ("GQA", TemplateArg::Int(gqa as i32)),
        ("L", TemplateArg::Int(rows as i32)),
        ("R", TemplateArg::Int(rel_width as i32)),
        ("WINDOW", TemplateArg::Int(window as i32)),
        ("BLOCKS", TemplateArg::Int(blocks as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "partials".into(),
            shape: vec![hq * rows, blocks, head_dim],
            dtype,
        },
        OutputSpec {
            name: "sums".into(),
            shape: vec![hq * rows, blocks],
            dtype: DType::F32,
        },
        OutputSpec {
            name: "maxs".into(),
            shape: vec![hq * rows, blocks],
            dtype,
        },
    ];
    spec
}

/// Split-KV verify attention reduction pass 2 (`kernels/gpu/xattn_pass2.metal`).
/// Dispatch with `grid = [hq * rows * 1024, 1, 1]`, `threadgroup = [1024, 1, 1]`.
/// `maxs` is BF16 in apxinf. `sums` is F32.
pub fn xattn_pass2(dtype: DType, head_dim: usize, hq: usize, rows: usize, blocks: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("xattn_pass2", gpu_body!("xattn_pass2.metal"));
    spec.header = include_hdr!("limits.h").to_string();
    spec.inputs = vec!["partials".into(), "sums".into(), "maxs".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("D", TemplateArg::Int(head_dim as i32)),
        ("BLOCKS", TemplateArg::Int(blocks as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![hq * rows, head_dim],
        dtype,
    }];
    spec
}

/// Chunked deterministic SplitMix64 Gumbel-Max argmax pass 1
/// (`kernels/gpu/sample_gumbel_p1.metal`).
/// Dispatch with `grid = [n_chunks * tg, rows, 1]`, `threadgroup = [tg, 1, 1]`.
pub fn sample_gumbel_p1(rows: usize, vocab: usize, chunk_size: usize, tg: usize) -> KernelSpec {
    let n_chunks = vocab.div_ceil(chunk_size);
    let mut spec = KernelSpec::new("sample_gumbel_p1", gpu_body!("sample_gumbel_p1.metal"));
    spec.header = include_hdr!("gumbel_splitmix64.h").to_string();
    spec.inputs = vec!["x".into(), "meta_u".into(), "inv_t".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(vocab as i32)),
        ("NC", TemplateArg::Int(n_chunks as i32)),
        ("CH", TemplateArg::Int(chunk_size as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "pv".into(),
            shape: vec![rows, n_chunks],
            dtype: DType::F32,
        },
        OutputSpec {
            name: "pi".into(),
            shape: vec![rows, n_chunks],
            dtype: DType::U32,
        },
    ];
    spec
}

/// Deterministic first-index argmax pass 2 (`kernels/gpu/argmax_p2.metal`).
/// Dispatch with `grid = [tg, rows, 1]`, `threadgroup = [tg, 1, 1]`.
pub fn argmax_p2(rows: usize, n_chunks: usize, tg: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("argmax_p2", gpu_body!("argmax_p2.metal"));
    spec.header = include_hdr!("gumbel_splitmix64.h").to_string();
    spec.inputs = vec!["pv".into(), "pi".into()];
    spec.templates = vec![
        ("NC", TemplateArg::Int(n_chunks as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows],
        dtype: DType::U32,
    }];
    spec
}

/// Per-row max logit and softmax normalizer for sparse nucleus compaction
/// (`kernels/gpu/sample_topkp_stats.metal`).
/// Dispatch with `grid = [tg, rows, 1]`, `threadgroup = [tg, 1, 1]` (`tg == 256`).
pub fn sample_topkp_stats(rows: usize, vocab: usize, tg: usize) -> KernelSpec {
    assert_eq!(tg, 256);
    let mut spec = KernelSpec::new("sample_topkp_stats", gpu_body!("sample_topkp_stats.metal"));
    spec.header = include_hdr!("topk_mass.h").to_string();
    spec.inputs = vec!["x".into(), "params_f".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(vocab as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "stats".into(),
        shape: vec![rows * 2],
        dtype: DType::F32,
    }];
    spec
}

/// Compact each 2048-logit block to k negative scores and IDs in token order.
/// Dispatch [ceil(vocab / 2048) * 256, rows, 1] in groups of [256, 1, 1].
/// Tail padding has +infinite score and out-of-range IDs. Only gather from
/// the first k positions of a stable ascending score permutation per row.
pub fn sample_topk_blocks(rows: usize, vocab: usize, k: usize) -> KernelSpec {
    assert!((1..=2048.min(vocab)).contains(&k));
    let mut spec = KernelSpec::new("sample_topk_blocks", gpu_body!("sample_topk_blocks.metal"));
    spec.header = include_hdr!("topk_radix.h").to_string();
    spec.inputs = vec!["x".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(vocab as i32)),
        ("K", TemplateArg::Int(k as i32)),
    ];
    let shape = vec![rows, vocab.div_ceil(2048) * k];
    spec.output_shapes = vec![
        OutputSpec { name: "scores".into(), shape: shape.clone(), dtype: DType::F32 },
        OutputSpec { name: "ids".into(), shape, dtype: DType::U32 },
    ];
    spec
}

/// GPU nucleus selection over stable descending indices [rows, width], width >= k.
/// Inputs are sanitized logits, u32 indices, row stats, [1/T, p] and
/// [seed_lo, seed_hi, position]. Dispatch [32, rows, 1] in groups of [32, 1, 1].
pub fn sample_topkp_select(rows: usize, vocab: usize, k: usize) -> KernelSpec {
    topkp_selector(rows, vocab, k.min(vocab), false)
}

/// Fused sampling over the paired negative scores and IDs from sample_topk_blocks.
/// Follow those buffers with row stats, [1/T, p] and [seed_lo, seed_hi, position].
/// Dispatch [256, rows, 1] in groups of [256, 1, 1].
pub fn sample_topkp_merge(rows: usize, vocab: usize, k: usize) -> KernelSpec {
    assert!((1..=64.min(vocab)).contains(&k));
    let width = vocab.div_ceil(2048) * k;
    // mi_topk_slots keeps one 32-bit candidate mask per thread.
    assert!(width <= 256 * 32);
    topkp_selector(rows, width, k, true)
}

/// Two-stage compact sampling with parallel softmax statistics, at most
/// 262144 logits and 8192 candidates per row. Both stages use 256 threads.
/// Feed [logits, params_f] to the block stage, then its three outputs
/// followed by [params_f, meta_u, logits] to the merge stage.
pub fn sample_topkp_parallel(rows: usize, vocab: usize, k: usize) -> (KernelSpec, KernelSpec) {
    assert!((2049..=262144).contains(&vocab) && (2..=64).contains(&k));
    let mut blocks = sample_topk_blocks(rows, vocab, k);
    let mut merge = sample_topkp_merge(rows, vocab, k);
    blocks.name = "sample_topk_blocks_mass".into();
    merge.name = "sample_topkp_merge_mass".into();
    for stage in [&mut blocks, &mut merge] {
        stage.header.push('\n');
        stage.header.push_str(include_hdr!("topk_mass.h"));
    }
    blocks.inputs.push("params_f".into());
    blocks.output_shapes.push(OutputSpec {
        name: "partials".into(),
        shape: vec![rows, vocab.div_ceil(2048) * 8, 2],
        dtype: DType::F32,
    });
    merge.inputs.push("logits".into());
    merge.templates.push(("V", TemplateArg::Int(vocab as i32)));
    (blocks, merge)
}

fn topkp_selector(rows: usize, width: usize, k: usize, merge: bool) -> KernelSpec {
    let name = if merge { "sample_topkp_merge" } else { "sample_topkp_select" };
    let mut spec = KernelSpec::new(name, gpu_body!("sample_topkp_select.metal"));
    spec.header = format!("{}\n{}", include_hdr!("gumbel_splitmix64.h"), include_hdr!("topk_radix.h"));
    spec.inputs = vec!["x".into(), "order".into(), "stats".into(), "params_f".into(), "meta_u".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(width as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("MERGE", TemplateArg::Bool(merge)),
        ("RETURN_ORDER", TemplateArg::Bool(false)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows],
        dtype: DType::I32,
    }];
    spec
}

/// Atomic GPU sparse nucleus compaction (`v >= max - 14 * T`) for exact
/// `top_k` / `top_p` Gumbel-Max sampling (`kernels/gpu/sample_topkp_collect.metal`).
/// Dispatch with `grid = [vocab.div_ceil(tg) * tg, rows, 1]`, `threadgroup = [tg, 1, 1]`.
pub fn sample_topkp_collect(rows: usize, vocab: usize, cap: usize) -> KernelSpec {
    let mut spec = KernelSpec::new(
        "sample_topkp_collect",
        gpu_body!("sample_topkp_collect.metal"),
    )
    .with_atomic_outputs()
    .with_init_value(0.0);
    spec.inputs = vec!["x".into(), "stats".into(), "params_f".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(vocab as i32)),
        ("CAP", TemplateArg::Int(cap as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "counts".into(),
            shape: vec![rows],
            dtype: DType::U32,
        },
        OutputSpec {
            name: "c_ids".into(),
            shape: vec![rows, cap],
            dtype: DType::U32,
        },
        OutputSpec {
            name: "c_vals".into(),
            shape: vec![rows, cap],
            dtype: DType::U32,
        },
    ];
    spec
}

/// Fused Markov draft logit + softcap + bias + Gumbel-Max + chunk normalizer pass 1
/// (`kernels/gpu/markov_sample_p1.metal`).
/// Dispatch with `grid = [n_chunks * tg, 1, 1]`, `threadgroup = [tg, 1, 1]` (`tg == 256`).
pub fn markov_sample_p1(vocab: usize, chunk_size: usize, tg: usize, has_vb: bool) -> KernelSpec {
    let n_chunks = vocab.div_ceil(chunk_size);
    let mut spec = KernelSpec::new("markov_sample_p1", gpu_body!("markov_sample_p1.metal"));
    spec.header = include_hdr!("gumbel_splitmix64.h").to_string();
    spec.inputs = vec![
        "base".into(),
        "delta".into(),
        "fbias".into(),
        "vb".into(),
        "params_f".into(),
        "seed_u".into(),
        "pos_u".into(),
    ];
    spec.templates = vec![
        ("N", TemplateArg::Int(vocab as i32)),
        ("CH", TemplateArg::Int(chunk_size as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
        ("HAS_VB", TemplateArg::Bool(has_vb)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "chunks".into(),
        shape: vec![n_chunks * 5],
        dtype: DType::U32,
    }];
    spec
}

/// Fused Markov draft Gumbel-Max token + exact probability pass 2
/// (`kernels/gpu/markov_sample_p2.metal`).
/// Dispatch with `grid = [tg, 1, 1]`, `threadgroup = [tg, 1, 1]` (`tg == 256`).
pub fn markov_sample_p2(n_chunks: usize, tg: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("markov_sample_p2", gpu_body!("markov_sample_p2.metal"));
    spec.inputs = vec!["chunks".into(), "params_f".into()];
    spec.templates = vec![
        ("NC", TemplateArg::Int(n_chunks as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![2],
        dtype: DType::U32,
    }];
    spec
}

/// `accept_len`, GPU speculative accept prefix length (`kernels/gpu/accept_len.metal`).
/// Dispatch with `grid = [1, 1, 1]`, `threadgroup = [1, 1, 1]`.
pub fn accept_len(k: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("accept_len", gpu_body!("accept_len.metal"));
    spec.inputs = vec!["target".into(), "props".into()];
    spec.templates = vec![("K", TemplateArg::Int(k as i32))];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1],
        dtype: DType::I32,
    }];
    spec
}

/// Exact wide GEMV for looped-pass `in_proj` (`kernels/gpu/wide_gemv.metal`).
/// One SIMD group per row, `SGS` groups and `RPS` rows per threadgroup.
/// Returns `(spec, grid, threadgroup)`.
pub fn wide_gemv(
    dtype: DType,
    rows_in: usize,
    in_dim: usize,
    out_dim: usize,
    sgs: usize,
    rps: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let per_tg = sgs * rps;
    let n_tg = out_dim.div_ceil(per_tg);
    let mut spec = KernelSpec::new("wide_gemv", gpu_body!("wide_gemv.metal"));
    spec.inputs = vec!["mat".into(), "xv".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("V", TemplateArg::Int(rows_in as i32)),
        ("K", TemplateArg::Int(in_dim as i32)),
        ("N", TemplateArg::Int(out_dim as i32)),
        ("SGS", TemplateArg::Int(sgs as i32)),
        ("RPS", TemplateArg::Int(rps as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows_in, out_dim],
        dtype,
    }];
    (spec, [n_tg * 32 * sgs, 1, 1], [32 * sgs, 1, 1])
}

/// Sorted MoE combine (`kernels/gpu/moe_combine_sorted.metal`). Reads expert
/// output rows through `inv` and weights `rows * top_k` pairs.
/// Dispatch with `grid = [hd / VEC, rows, 1]`, `threadgroup = [min(hd/VEC,256), 1, 1]`.
pub fn moe_combine_sorted(
    dtype: DType,
    rows: usize,
    hd: usize,
    top_k: usize,
    has_s2: bool,
) -> KernelSpec {
    let mut spec = KernelSpec::new("moe_combine_sorted", gpu_body!("moe_combine_sorted.metal"))
        .header(NO_FMA);
    spec.inputs = vec!["z".into(), "inv".into(), "weights".into(), "s2".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("HD", TemplateArg::Int(hd as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("VEC", TemplateArg::Int(4)),
        ("HAS_S2", TemplateArg::Bool(has_s2)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, hd],
        dtype,
    }];
    spec
}

/// Unsorted MoE combine (`kernels/gpu/moe_combine_rows.metal`). Reads expert
/// output rows by pair index and gathers optional NVFP4 `gs` / `c` scale.
/// Dispatch with `grid = [hd / VEC, rows, 1]`, `threadgroup = [min(hd/VEC,256), 1, 1]`.
pub fn moe_combine_rows(
    dtype: DType,
    rows: usize,
    hd: usize,
    top_k: usize,
    has_s2: bool,
) -> KernelSpec {
    let mut spec = KernelSpec::new("moe_combine_rows", gpu_body!("moe_combine_rows.metal"))
        .header(NO_FMA);
    spec.inputs = vec!["z".into(), "weights".into(), "inds".into(), "gs".into(), "c".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("HD", TemplateArg::Int(hd as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("VEC", TemplateArg::Int(4)),
        ("HAS_S2", TemplateArg::Bool(has_s2)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, hd],
        dtype,
    }];
    spec
}

/// Q8 screen L* threshold (`kernels/gpu/screen_lstar.metal`). Reduces the
/// per-threadgroup `tgmax` upper bound to one threshold per row.
/// Dispatch with `grid = [TG, rows, 1]`, `threadgroup = [TG, 1, 1]` (`TG = 1024`).
pub fn screen_lstar(rows: usize, n_tg: usize, tg: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("screen_lstar", gpu_body!("screen_lstar.metal"));
    spec.inputs = vec!["tgmax".into(), "ptab".into()];
    spec.templates = vec![
        ("NTG", TemplateArg::Int(n_tg as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "thr".into(),
        shape: vec![rows],
        dtype: DType::F32,
    }];
    spec
}

/// Candidate-gather GEMV for the screen (`kernels/gpu/gather_gemv.metal`).
/// Reads weight rows through `cand[0..count)`. Returns `(spec, grid, threadgroup)`.
pub fn gather_gemv(
    dtype: DType,
    rows: usize,
    in_dim: usize,
    cap: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (bm, bn, sm, sn, tm, tn) = gemv_params(cap, in_dim);
    let per_tgp = bm * sm * tm;
    let threads = 32 * bn * bm;
    let n_tgp = cap.div_ceil(per_tgp);
    let mut spec = KernelSpec::new("gather_gemv", gpu_body!("gather_gemv.metal"));
    spec.header = include_hdr!("multirow_gemv.h").to_string();
    spec.inputs = vec!["mat".into(), "vec".into(), "cand".into(), "count".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("R", TemplateArg::Int(rows as i32)),
        ("IN", TemplateArg::Int(in_dim as i32)),
        ("OUT", TemplateArg::Int(cap as i32)),
        ("BM", TemplateArg::Int(bm as i32)),
        ("BN", TemplateArg::Int(bn as i32)),
        ("SM", TemplateArg::Int(sm as i32)),
        ("SN", TemplateArg::Int(sn as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
        ("TN", TemplateArg::Int(tn as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, cap],
        dtype,
    }];
    (spec, [n_tgp * threads, 1, 1], [threads, 1, 1])
}

/// Screen final exact argmax (`kernels/gpu/screen_final.metal`). Requires
/// `ARGMAX_BETTER` tie-break header.
/// Dispatch with `grid = [TG, rows, 1]`, `threadgroup = [TG, 1, 1]`.
pub fn screen_final(rows: usize, cap: usize, tg: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("screen_final", gpu_body!("screen_final.metal"));
    spec.header = include_hdr!("gumbel_splitmix64.h").to_string();
    spec.inputs = vec![
        "rech".into(),
        "cand".into(),
        "count".into(),
        "ttab".into(),
        "bias".into(),
        "thr".into(),
    ];
    spec.templates = vec![
        ("CAP", TemplateArg::Int(cap as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
        ("R", TemplateArg::Int(rows as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows],
        dtype: DType::I32,
    }];
    spec
}

/// Prefill residual add + RMSNorm (`kernels/gpu/prefill_residual_rms.metal`).
/// Two F32 outputs, `res` (the residual) and `nrm` (residual * rsqrt(mean + eps)).
/// Threadgroup is `rms_tg(d) = 32 * ceil(ceil(d/4) / 32)`.
/// Dispatch with `grid = [rows * tg, 1, 1]`, `threadgroup = [tg, 1, 1]`.
pub fn prefill_residual_rms(d: usize, rows: usize, boundary: bool) -> KernelSpec {
    let mut spec = KernelSpec::new("prefill_residual_rms", gpu_body!("prefill_residual_rms.metal"));
    spec.inputs = vec!["h".into(), "a".into(), "eps".into()];
    spec.templates = vec![
        ("D", TemplateArg::Int(d as i32)),
        ("BOUNDARY", TemplateArg::Bool(boundary)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "res".into(),
            shape: vec![rows, d],
            dtype: DType::F32,
        },
        OutputSpec {
            name: "nrm".into(),
            shape: vec![rows, d],
            dtype: DType::F32,
        },
    ];
    spec
}

/// Prefill residual out cast (`kernels/gpu/prefill_residual_out.metal`):
/// `(residual + f32(m)).astype(out_dtype)`. Requires `NO_FMA` header.
/// Dispatch with `grid = [N, 1, 1]`, `threadgroup = [256, 1, 1]`.
pub fn prefill_residual_out(dtype: DType, n: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("prefill_residual_out", gpu_body!("prefill_residual_out.metal"))
        .header(NO_FMA);
    spec.inputs = vec!["res".into(), "m".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(n as i32)),
        ("T", TemplateArg::DType(dtype)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![n],
        dtype,
    }];
    spec
}

/// Markov argmax pass 1 (`kernels/gpu/markov_argmax_p1.metal`): draft logit
/// + softcap + optional VB + per-chunk Gumbel-Max, writes `[nc * 3]` U32
/// `[bv_bits, bi, gs_bits]` chunks.
/// Dispatch with `grid = [nc * TG, 1, 1]`, `threadgroup = [TG, 1, 1]`.
pub fn markov_argmax_p1(vocab: usize, chunk_size: usize, tg: usize, has_vb: bool) -> KernelSpec {
    let nc = vocab.div_ceil(chunk_size);
    let mut spec = KernelSpec::new("markov_argmax_p1", gpu_body!("markov_argmax_p1.metal"));
    spec.inputs = vec!["base".into(), "delta".into(), "fbias".into(), "vb".into(), "cap_arr".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(vocab as i32)),
        ("CH", TemplateArg::Int(chunk_size as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
        ("HAS_VB", TemplateArg::Bool(has_vb)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "chunks".into(),
        shape: vec![nc * 3],
        dtype: DType::U32,
    }];
    spec
}

/// Markov argmax pass 2 (`kernels/gpu/markov_argmax_p2.metal`): exact
/// per-chunk winner with exact probability, writes `[2]` U32 `[tok_id, prob_bits]`.
/// Dispatch with `grid = [TG, 1, 1]`, `threadgroup = [TG, 1, 1]`.
pub fn markov_argmax_p2(n_chunks: usize, tg: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("markov_argmax_p2", gpu_body!("markov_argmax_p2.metal"));
    spec.inputs = vec!["chunks".into()];
    spec.templates = vec![
        ("NC", TemplateArg::Int(n_chunks as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![2],
        dtype: DType::U32,
    }];
    spec
}

/// Loopmix GEMV_T (`kernels/gpu/loopmix_gemv_t.metal`): `[B, rows, K]` x
/// `[B, K, N]` BF16 with FP32 accumulation and float output.
/// Returns `(spec, grid, threadgroup)`; `u`, `tn`, `sgs`, `sgs_total` come from
/// `loopmix_launch(k, n)` in apxinf.
pub fn loopmix_gemv_t(
    rows: usize,
    k: usize,
    n: usize,
    u: usize,
    tn: usize,
    sgs: usize,
    sgs_total: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("loopmix_gemv_t", gpu_body!("loopmix_gemv_t.metal"));
    spec.inputs = vec!["mat".into(), "vec".into()];
    spec.templates = vec![
        ("R", TemplateArg::Int(rows as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(n as i32)),
        ("U", TemplateArg::Int(u as i32)),
        ("TN", TemplateArg::Int(tn as i32)),
        ("SGS", TemplateArg::Int(sgs as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, n],
        dtype: DType::F32,
    }];
    (spec, [sgs_total * 32, rows, 1], [32 * sgs, 1, 1])
}

/// Loopmix fused down pair (`kernels/gpu/loopmix_down.metal`): two batch
/// halves paired through threadgroup `partner`, FP32 output.
/// Returns `(spec, grid, threadgroup)`.
pub fn loopmix_down(
    rows: usize,
    k: usize,
    n_cols: usize,
    u: usize,
    tn: usize,
    sgs: usize,
    sgs_total: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("loopmix_down", gpu_body!("loopmix_down.metal"));
    spec.inputs = vec!["mat".into(), "vec".into()];
    spec.templates = vec![
        ("R", TemplateArg::Int(rows as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(n_cols as i32)),
        ("U", TemplateArg::Int(u as i32)),
        ("TN", TemplateArg::Int(tn as i32)),
        ("SGS", TemplateArg::Int(sgs as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, n_cols],
        dtype: DType::F32,
    }];
    (spec, [sgs_total * 64, rows, 1], [64 * sgs, 1, 1])
}

/// Loopmix fused down pair over pre-permuted weight
/// (`kernels/gpu/loopmix_down_perm.metal`). `U = LOOPMIX_PERM_U = 6`,
/// `SGS = LOOPMIX_PERM_SGS = 2`.
/// Returns `(spec, grid, threadgroup)`.
pub fn loopmix_down_perm(
    rows: usize,
    k: usize,
    n_cols: usize,
    sgs_total: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("loopmix_down_perm", gpu_body!("loopmix_down_perm.metal"));
    spec.inputs = vec!["mat".into(), "vec".into()];
    spec.templates = vec![
        ("R", TemplateArg::Int(rows as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(n_cols as i32)),
        ("U", TemplateArg::Int(6)),
        ("TN", TemplateArg::Int(1)),
        ("SGS", TemplateArg::Int(2)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, n_cols],
        dtype: DType::F32,
    }];
    (spec, [sgs_total * 64, rows, 1], [128, 1, 1])
}

/// Loopmix gain/forget gates mix
/// (`kernels/gpu/loopmix_gates.metal`, strided): gain/forget GEMV_T plus
/// `(1 - tanh(forget)) * x + tanh(gain) * msg`. Requires `x_shape` and
/// `x_strides` / `msg_strides`, so the spec is strided.
/// Returns `(spec, grid, threadgroup)`.
pub fn loopmix_gates(
    rows: usize,
    k: usize,
    hh: usize,
    u: usize,
    tn: usize,
    sgs: usize,
    sgs_half: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("loopmix_gates", gpu_body!("loopmix_gates.metal")).strided();
    spec.inputs = vec!["mat".into(), "vec".into(), "x".into(), "msg".into()];
    spec.templates = vec![
        ("R", TemplateArg::Int(rows as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int((2 * hh) as i32)),
        ("HH", TemplateArg::Int(hh as i32)),
        ("U", TemplateArg::Int(u as i32)),
        ("TN", TemplateArg::Int(tn as i32)),
        ("SGS", TemplateArg::Int(sgs as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, hh],
        dtype: DType::F32,
    }];
    (spec, [sgs_half * 64, rows, 1], [64 * sgs, 1, 1])
}

/// Concatenate three `[1, 1, C]` F32 state rows and `[1, L, C]` `x` (cast to
/// F32) into `[1, 3 + L, C]` (`kernels/gpu/conv_window.metal`, strided).
/// Dispatch with `grid = [C, 3 + L, 1]`, `threadgroup = [min(C, 256), 1, 1]`.
pub fn conv_window(length: usize, c: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("conv_window", gpu_body!("conv_window.metal")).strided();
    spec.inputs = vec!["s0".into(), "s1".into(), "s2".into(), "x".into()];
    spec.templates = vec![("C", TemplateArg::Int(c as i32))];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, 3 + length, c],
        dtype: DType::F32,
    }];
    (spec, [c, 3 + length, 1], [c.min(256), 1, 1])
}

/// Static-K prefill causal conv (`kernels/gpu/prefill_static_conv.metal`,
/// strided). Returns `(out, nstate)`; `nstate` is `[1, K - 1, C]` F32.
/// Dispatch with `grid = [C, L, 1]`, `threadgroup = [min(C, 256), 1, 1]`.
pub fn prefill_static_conv(
    dtype: DType,
    length: usize,
    c: usize,
    k: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("prefill_static_conv", gpu_body!("prefill_static_conv.metal"))
        .strided()
        .header(NO_FMA);
    spec.inputs = vec!["x".into(), "w".into(), "state".into(), "scale".into()];
    spec.templates = vec![
        ("C", TemplateArg::Int(c as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("TW", TemplateArg::DType(dtype)),
        ("TO", TemplateArg::DType(dtype)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "out".into(),
            shape: vec![1, length, c],
            dtype,
        },
        OutputSpec {
            name: "nstate".into(),
            shape: vec![1, k - 1, c],
            dtype: DType::F32,
        },
    ];
    (spec, [c, length, 1], [c.min(256), 1, 1])
}

/// Gather QMV tile (`kernels/gpu/gather_qmv_tile.metal`). NVFP4/MXFP8
/// tile-major QMV with expert gather, output `[rows * top_k, n_out]`.
/// Dispatch with `grid = [32, 2 * tiles * rows * top_k, 1]`,
/// `threadgroup = [32, 2, 1]`.
pub fn gather_qmv_tile(
    dtype: DType,
    rows: usize,
    top_k: usize,
    n_out: usize,
    k: usize,
    bits: i32,
    group_size: i32,
    x_per_pair: bool,
) -> KernelSpec {
    let fast = n_out % 8 == 0 && k % (32 * (32 / bits as usize) * 2) == 0;
    let mut spec = KernelSpec::new("gather_qmv_tile", gpu_body!("gather_qmv_tile.metal"));
    spec.header = include_hdr!("moe_slot_m4_lut.h").to_string();
    spec.inputs = vec!["w".into(), "scales".into(), "x".into(), "idx".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("BITS", TemplateArg::Int(bits)),
        ("GS", TemplateArg::Int(group_size)),
        ("IN", TemplateArg::Int(k as i32)),
        ("OUT", TemplateArg::Int(n_out as i32)),
        ("LR", TemplateArg::Int(rows as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("XPER", TemplateArg::Int(if x_per_pair { top_k as i32 } else { 1 })),
        ("FAST", TemplateArg::Bool(fast)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(),
        shape: vec![rows * top_k, 1, n_out],
        dtype,
    }];
    spec
}

/// Prefill MoE SwiGLU v4 (`kernels/gpu/prefill_moe_swiglu_v4.metal`): fused
/// softcapped SwiGLU over `[pairs, 2 * I]`, optional NVFP4 post-scale.
/// Dispatch with `grid = [I/4, pairs, 1]`, `threadgroup = [tg_x, 1, 1]`.
pub fn prefill_moe_swiglu_v4(
    dtype: DType,
    pairs: usize,
    i_dim: usize,
    has_s: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let gx = i_dim / 4;
    let tg_x = if gx % 144 == 0 { 144 } else { gx.min(256) };
    let mut spec = KernelSpec::new("prefill_moe_swiglu_v4", gpu_body!("prefill_moe_swiglu_v4.metal"))
        .header(NO_FMA);
    spec.inputs = vec!["y".into(), "idx".into(), "gs".into(), "c".into(), "gcap".into(), "ucap".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("I", TemplateArg::Int(i_dim as i32)),
        ("HAS_S", TemplateArg::Bool(has_s)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "act".into(),
        shape: vec![pairs, i_dim],
        dtype,
    }];
    (spec, [gx, pairs, 1], [tg_x, 1, 1])
}

/// Softcapped SwiGLU with optional NVFP4 post-scale and four-wide 16-bit prefill.
pub fn moe_swiglu_scaled(
    dtype: DType,
    pairs: usize,
    i_dim: usize,
    has_s: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let vectorized = pairs >= 64 && i_dim % 4 == 0 && matches!(dtype, DType::BF16 | DType::F16);
    let lanes = if vectorized { 4 } else { 1 };
    let threads = i_dim / lanes;
    let group = if vectorized && threads % 144 == 0 { 144 } else { threads.min(256) };
    let mut spec = KernelSpec::new("moe_swiglu_scaled", gpu_body!("moe_swiglu_scaled.metal"))
        .header(format!("{NO_FMA}\n#define MI_SWIGLU_PAIRS {lanes}\n"));
    spec.inputs = vec!["y".into(), "idx".into(), "gs".into(), "c".into(), "gcap".into(), "ucap".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("I", TemplateArg::Int(i_dim as i32)),
        ("HAS_S", TemplateArg::Bool(has_s)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "act".into(),
        shape: vec![pairs, i_dim],
        dtype,
    }];
    (spec, [threads, pairs, 1], [group, 1, 1])
}

/// F32 router GEMV over an exact BF16 weight copy
/// (`kernels/gpu/multirow_gemv_router16.metal`). Uses TM = 1. Returns `(spec, grid, threadgroup)`.
pub fn multirow_gemv_router16(
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (bm, bn, sm, sn, _, tn) = gemv_params(out_dim, in_dim);
    let tm = 1usize;
    let per_tgp = bm * sm * tm;
    let threads = 32 * bn * bm;
    let n_tgp = out_dim.div_ceil(per_tgp);
    let mut spec = KernelSpec::new("multirow_gemv_router16", gpu_body!("multirow_gemv_router16.metal"));
    spec.header = include_hdr!("multirow_gemv.h").to_string();
    spec.inputs = vec!["mat".into(), "vec".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::F32)),
        ("R", TemplateArg::Int(rows as i32)),
        ("IN", TemplateArg::Int(in_dim as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("BM", TemplateArg::Int(bm as i32)),
        ("BN", TemplateArg::Int(bn as i32)),
        ("SM", TemplateArg::Int(sm as i32)),
        ("SN", TemplateArg::Int(sn as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
        ("TN", TemplateArg::Int(tn as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, out_dim],
        dtype: DType::F32,
    }];
    (spec, [n_tgp * threads, 1, 1], [threads, 1, 1])
}

/// Gather QMV tile with fused softcapped SwiGLU
/// (`kernels/gpu/gather_qmv_tile_swiglu.metal`). Output `[rows*top_k, n_out/2]`.
/// Dispatch with `grid = [32, 2 * tiles * rows * top_k, 1]`,
/// `threadgroup = [32, 2, 1]`.
pub fn gather_qmv_tile_swiglu(
    dtype: DType,
    rows: usize,
    top_k: usize,
    n_out: usize,
    k: usize,
    bits: i32,
    group_size: i32,
    has_s: bool,
) -> KernelSpec {
    let fast = n_out % 8 == 0 && k % (32 * (32 / bits as usize) * 2) == 0;
    let mut spec = KernelSpec::new("gather_qmv_tile_swiglu", gpu_body!("gather_qmv_tile_swiglu.metal"));
    spec.header = include_hdr!("moe_slot_m4_lut.h").to_string();
    spec.inputs = vec![
        "w".into(),
        "scales".into(),
        "x".into(),
        "idx".into(),
        "gs".into(),
        "c".into(),
        "gcap".into(),
        "ucap".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("BITS", TemplateArg::Int(bits)),
        ("GS", TemplateArg::Int(group_size)),
        ("IN", TemplateArg::Int(k as i32)),
        ("OUT", TemplateArg::Int(n_out as i32)),
        ("LR", TemplateArg::Int(rows as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("XPER", TemplateArg::Int(1)),
        ("FAST", TemplateArg::Bool(fast)),
        ("HAS_S", TemplateArg::Bool(has_s)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "act".into(),
        shape: vec![rows * top_k, 1, n_out / 2],
        dtype,
    }];
    spec
}

/// GPU simd_sum butterfly parity probe (`kernels/gpu/xattn_xr_probe.metal`).
/// Dispatch with `grid = [n, 1, 1]`, `threadgroup = [256, 1, 1]`.
pub fn xattn_xr_probe(n: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("xattn_xr_probe", gpu_body!("xattn_xr_probe.metal"));
    spec.inputs = vec!["dummy".into()];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![n],
        dtype: DType::U32,
    }];
    spec
}

/// Gated verify-attention reduction pass 2 (`kernels/gpu/xattn_pass2_gate.metal`).
/// Dispatch with `grid = [hq * rows * 1024, 1, 1]`, `threadgroup = [1024, 1, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn xattn_pass2_gate(
    dtype: DType,
    head_dim: usize,
    hq: usize,
    rows: usize,
    blocks: usize,
) -> KernelSpec {
    let mut spec = KernelSpec::new("xattn_pass2_gate", gpu_body!("xattn_pass2_gate.metal")).strided();
    spec.header = include_hdr!("limits.h").to_string();
    spec.inputs = vec!["partials".into(), "sums".into(), "maxs".into(), "gate".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("D", TemplateArg::Int(head_dim as i32)),
        ("L", TemplateArg::Int(rows as i32)),
        ("HQ", TemplateArg::Int(hq as i32)),
        ("BLOCKS", TemplateArg::Int(blocks as i32)),
        ("GT", TemplateArg::DType(dtype)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, hq * rows * head_dim],
        dtype,
    }];
    spec
}

/// NAX full attention (header-only; `kernels/include/nax_kernel.h` +
/// `nax_kernel_body.h`). Header is the inlined MLX 0.32.4
/// `steel/attn/nax.h` + `steel/utils.h` in `steel_attn_nax.h`, reproduced
/// from apxinf's `build.rs inline_header()` during extraction.
/// Dispatch with `grid = [length.div_ceil(BQ) * 128, hq, b]`,
/// `threadgroup = [128, 1, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn nax_full_attention(
    dtype: DType,
    head_dim: usize,
    hq: usize,
    hkv: usize,
    b: usize,
    length: usize,
    rel_width: usize,
    bq: usize,
    bk: usize,
) -> KernelSpec {
    // The namespace body (NAX_KERNEL_FN) is inlined into the header; NAX_BODY
    // is the call site and must sit inside the [[kernel]] wrapper so it can see
    // the template parameters and builtin attribute parameters.
    let mut spec = KernelSpec::new("nax_full_attention", include_hdr!("nax_kernel_body.h")).strided();
    spec.header = include_hdr!("limits.h").to_string()
        + include_hdr!("steel_attn_nax.h")
        + include_hdr!("nax_kernel.h");
    spec.inputs = vec![
        "q".into(),
        "k".into(),
        "v".into(),
        "rel".into(),
        "sink".into(),
        "dims".into(),
        "scale".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("BQ", TemplateArg::Int(bq as i32)),
        ("BK", TemplateArg::Int(bk as i32)),
        ("HQ", TemplateArg::Int(hq as i32)),
        ("HKV", TemplateArg::Int(hkv as i32)),
        ("R", TemplateArg::Int(rel_width as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![b, length, hq, head_dim],
        dtype,
    }];
    spec
}

/// Fused L2 clip on `[B, L, H, D]` (`kernels/gpu/l2_clip_fused.metal`), strided.
#[allow(clippy::too_many_arguments)]
pub fn l2_clip_fused(
    d: usize,
    heads: usize,
    length: usize,
    rows: usize,
    d_is_simd: bool,
    scale_full: bool,
) -> KernelSpec {
    let nrows = rows * length * heads;
    let mut spec = KernelSpec::new("l2_clip_fused", gpu_body!("l2_clip_fused.metal")).strided();
    spec.inputs = vec!["x".into(), "scale".into(), "threshold".into(), "tau".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(DType::F32)),
        ("D", TemplateArg::Int(d as i32)),
        ("D_IS_SIMD", TemplateArg::Bool(d_is_simd)),
        ("HEADS", TemplateArg::Int(heads as i32)),
        ("NROWS", TemplateArg::Int(nrows as i32)),
        ("LROWS", TemplateArg::Int(length as i32)),
        ("HAS_TAU", TemplateArg::Bool(true)),
        ("SCALE_FULL", TemplateArg::Bool(scale_full)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, length, heads, d],
        dtype: DType::F32,
    }];
    spec
}

/// Fused RMS norm with register casts (`kernels/gpu/rms_fused.metal`).
/// Dispatch with `grid = [rows * tg, 1, 1]`, `threadgroup = [tg, 1, 1]` where
/// `tg = 32 * d.div_ceil(4).div_ceil(32)`.
pub fn rms_fused(
    tx: DType,
    tc: DType,
    to: DType,
    d: usize,
    has_w: bool,
) -> KernelSpec {
    let mut spec = KernelSpec::new("rms_fused", gpu_body!("rms_fused.metal"));
    spec.inputs = vec!["x".into(), "w".into(), "eps".into()];
    spec.templates = vec![
        ("TX", TemplateArg::DType(tx)),
        ("TC", TemplateArg::DType(tc)),
        ("TO", TemplateArg::DType(to)),
        ("D", TemplateArg::Int(d as i32)),
        ("HAS_W", TemplateArg::Bool(has_w)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, 1, 1, d],
        dtype: to,
    }];
    spec
}

/// Decode/verify fused short causal conv (`kernels/gpu/conv_fused.metal`),
/// strided, no-FMA header. `mode`: 0 none, 1 residual-start, 2 residual-out.
/// `is_dyn`: adds the `dyn` input and uses DYN=1. Returns `(out, xp)`.
#[allow(clippy::too_many_arguments)]
pub fn conv_fused(
    to: DType,
    tw: DType,
    length: usize,
    c: usize,
    k: usize,
    is_dyn: bool,
    mode: u8,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut inputs = vec!["s0".into(), "s1".into(), "s2".into(), "x".into(), "w".into(), "scale".into()];
    if is_dyn {
        inputs.push("dyn".into());
    }
    if mode == 1 {
        inputs.push("h".into());
    } else if mode == 2 {
        inputs.push("res".into());
    }
    let mut spec = KernelSpec::new("conv_fused", gpu_body!("conv_fused.metal")).strided();
    spec.header = NO_FMA.to_string();
    spec.inputs = inputs;
    spec.templates = vec![
        ("C", TemplateArg::Int(c as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("TO", TemplateArg::DType(to)),
        ("TW", TemplateArg::DType(tw)),
        ("BOUNDARY", TemplateArg::Bool(false)),
        ("TH", TemplateArg::DType(to)),
    ];
    let y_dtype = if mode == 1 { DType::F32 } else { to };
    spec.output_shapes = vec![
        OutputSpec { name: "out".into(), shape: vec![1, length, c], dtype: y_dtype },
        OutputSpec { name: "xp".into(), shape: vec![1, k - 1 + length, c], dtype: DType::F32 },
    ];
    let grid = [c, length, 1];
    let threadgroup = [c.min(256), 1, 1];
    (spec, grid, threadgroup)
}

/// Prefill dynamic causal conv (`kernels/gpu/prefill_dynamic_conv.metal`),
/// strided, no-FMA header. Dispatch `grid = [c, length, 1]`,
/// `threadgroup = [c.min(256), 1, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn prefill_dynamic_conv(length: usize, c: usize, k: usize, heads: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("prefill_dynamic_conv", gpu_body!("prefill_dynamic_conv.metal")).strided();
    spec.header = NO_FMA.to_string();
    spec.inputs = vec!["x".into(), "dyn".into(), "sw".into(), "state".into(), "scale".into()];
    spec.templates = vec![
        ("C", TemplateArg::Int(c as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("D", TemplateArg::Int((c / heads) as i32)),
        ("TO", TemplateArg::DType(DType::F32)),
    ];
    spec.output_shapes = vec![
        OutputSpec { name: "out".into(), shape: vec![1, length, c], dtype: DType::F32 },
        OutputSpec { name: "nstate".into(), shape: vec![1, k - 1, c], dtype: DType::F32 },
    ];
    spec
}

/// Prefill unit-RMS stack of `x` and `msg` (`kernels/gpu/prefill_mix_head.metal`),
/// strided. Dispatch `grid = [2 * n * rows * tg, 1, 1]`, `threadgroup = [tg, 1, 1]`.
pub fn prefill_mix_head(n: usize, length: usize, d: usize) -> KernelSpec {
    let rows = length;
    let tg = 32 * d.div_ceil(4).div_ceil(32);
    let _ = tg;
    let mut spec = KernelSpec::new("prefill_mix_head", gpu_body!("prefill_mix_head.metal")).strided();
    spec.inputs = vec!["x".into(), "msg".into(), "eps".into()];
    spec.templates = vec![
        ("D", TemplateArg::Int(d as i32)),
        ("TB", TemplateArg::DType(DType::BF16)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![2 * n, rows, d],
        dtype: DType::F32,
    }];
    spec
}

/// Vectorized float4 + optional dedup `x` variant of `prefill_mix_head`
/// (`kernels/gpu/prefill_mix_head_opt.metal`), strided.
pub fn prefill_mix_head_opt(n: usize, length: usize, d: usize, dedup_x: bool) -> KernelSpec {
    let mut spec = KernelSpec::new("prefill_mix_head_opt", gpu_body!("prefill_mix_head_opt.metal")).strided();
    spec.inputs = vec!["x".into(), "msg".into(), "eps".into()];
    spec.templates = vec![
        ("D", TemplateArg::Int(d as i32)),
        ("TB", TemplateArg::DType(DType::BF16)),
        ("DEDUP_X", TemplateArg::Bool(dedup_x)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![2 * n, length, d],
        dtype: DType::F32,
    }];
    spec
}

/// Prefill loop-message tail mix (`kernels/gpu/prefill_mix_tail.metal`),
/// strided, no-FMA header. `gates` has width `2 * d`.
pub fn prefill_mix_tail(n: usize, length: usize, d: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("prefill_mix_tail", gpu_body!("prefill_mix_tail.metal")).strided();
    spec.header = NO_FMA.to_string();
    spec.inputs = vec!["gates".into(), "x".into(), "msg".into()];
    spec.templates = vec![("H", TemplateArg::Int(d as i32))];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![n, 1, length, d],
        dtype: DType::F32,
    }];
    spec
}

/// Prefill loop-message tail mix fused with RMS norm
/// (`kernels/gpu/prefill_mix_tail_rms.metal`), strided.
pub fn prefill_mix_tail_rms(to: DType, n: usize, length: usize, d: usize, multi_w: bool) -> KernelSpec {
    let mut spec = KernelSpec::new("prefill_mix_tail_rms", gpu_body!("prefill_mix_tail_rms.metal")).strided();
    spec.header = include_hdr!("mix_tail_rms.h").to_string();
    spec.inputs = vec!["gates".into(), "x".into(), "msg".into(), "w0".into(), "w1".into(), "w2".into(), "eps".into()];
    spec.templates = vec![
        ("D", TemplateArg::Int(d as i32)),
        ("TW", TemplateArg::DType(DType::BF16)),
        ("TO", TemplateArg::DType(to)),
        ("MULTI_W", TemplateArg::Bool(multi_w)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![n, 1, length, d],
        dtype: to,
    }];
    spec
}

/// Prefill attention output gate (`kernels/gpu/prefill_gate_out.metal`),
/// strided, no-FMA header. `attn` is `[B, nh, L, hd]`, `gate` is `[B, L, nh*hd]`.
pub fn prefill_gate_out(to: DType, nh: usize, length: usize, hd: usize) -> KernelSpec {
    let c = nh * hd;
    let mut spec = KernelSpec::new("prefill_gate_out", gpu_body!("prefill_gate_out.metal")).strided();
    spec.header = NO_FMA.to_string();
    spec.inputs = vec!["attn".into(), "gate".into()];
    spec.templates = vec![
        ("C", TemplateArg::Int(c as i32)),
        ("HD", TemplateArg::Int(hd as i32)),
        ("T", TemplateArg::DType(to)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, length, c],
        dtype: to,
    }];
    spec
}

/// Fused attention-residual depth mixing (`kernels/gpu/attn_res.metal`).
/// `blocks` + `partial_n` are `[B, L, H]`; `query` is `[Q, H]`; output is
/// `[B, L, Q, H]` F32. Dispatch `grid = [B * L * tg, 1, 1]`, `threadgroup = [tg, 1, 1]`.
pub fn attn_res(blocks: usize, queries: usize, h: usize, batch_length: usize, tg: usize, regs: bool) -> KernelSpec {
    let mut spec = KernelSpec::new("attn_res", gpu_body!("attn_res.metal"));
    spec.header = format!("#define MI_ATTN_BLOCKS {blocks}\n");
    if regs && batch_length <= 8 && h == 2304 && tg == 256 && queries <= 4 {
        spec.header.push_str("#define MI_ATTN_CACHE 1\n");
    }
    // apxinf names the mixed source `p` (the accumulated partial); the blocks
    // themselves are `b0..b{blocks-1}`.
    spec.inputs = (0..blocks).map(|i| format!("b{i}")).chain([
        "p".into(),
        "query".into(),
        "scale".into(),
    ]).collect();
    spec.templates = vec![
        ("Q", TemplateArg::Int(queries as i32)),
        ("H", TemplateArg::Int(h as i32)),
        ("TG", TemplateArg::Int(tg as i32)),
        ("REGS", TemplateArg::Bool(regs)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, batch_length, queries, h],
        dtype: DType::F32,
    }];
    spec
}

// ---------------------------------------------------------------------------
// General lane (apxinf native/ bare bodies). Contracts read from apxinf's
// actual call sites; see kernels/gpu/README.md. Geometry is returned alongside
// the spec because these kernels take their dispatch size from input shapes.
// ---------------------------------------------------------------------------

/// Affine Q4 group-64 transpose decode, FP16 arithmetic
/// (`kernels/gpu/q4_transpose_decode_f16.metal`). Inputs `weight` U32
/// `[N, K/8]`, `scales`/`biases` BF16 `[N, K/64]`; output `out` F16 `[K, rows]`
/// (the [K, N] block at `row0`). Dispatch `grid = [K/64*256, rows/32, 1]`,
/// `threadgroup = [256, 1, 1]`.
pub fn q4_transpose_decode_f16(
    n: usize,
    k: usize,
    row0: usize,
    rows: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("q4_transpose_decode_f16", gpu_body!("q4_transpose_decode_f16.metal"));
    spec.inputs = vec!["weight".into(), "scales".into(), "biases".into()];
    spec.templates = vec![
        ("N", TemplateArg::Int(rows as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("R0", TemplateArg::Int(row0 as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![k, rows],
        dtype: DType::F16,
    }];
    let _ = n;
    (spec, [k / 64 * 256, rows / 32, 1], [256, 1, 1])
}

/// Affine Q4 group-64 transpose decode, BF16 arithmetic widened to FP16
/// (`kernels/gpu/q4_transpose_decode_bf16.metal`). Same contract as the FP16
/// variant; needs `mlx_preamble.h` for `bfloat16_t`.
pub fn q4_transpose_decode_bf16(
    n: usize,
    k: usize,
    row0: usize,
    rows: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, grid, tgp) = q4_transpose_decode_f16(n, k, row0, rows);
    spec.name = "q4_transpose_decode_bf16".into();
    spec.source = gpu_body!("q4_transpose_decode_bf16.metal").to_string();
    spec.header = include_hdr!("mlx_preamble.h").to_string();
    (spec, grid, tgp)
}

/// Affine Q4 row decode, FP16 scales (`kernels/gpu/q4_row_decode_f16.metal`).
/// Inputs `weight` U32 `[N, K/8]`, `scales`/`biases` BF16 `[N, K/64]`; output
/// `out` F16 `[N, K]`. Dispatch `grid = [N*K/8, 1, 1]`,
/// `threadgroup = [256, 1, 1]`.
pub fn q4_row_decode_f16(
    n: usize,
    k: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("q4_row_decode_f16", gpu_body!("q4_row_decode_f16.metal"));
    spec.inputs = vec!["weight".into(), "scales".into(), "biases".into()];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![n, k],
        dtype: DType::F16,
    }];
    (spec, [n * k / 8, 1, 1], [256, 1, 1])
}

/// Cast BF16 `[1, T, D]` to FP16 `[1, P, D]` and zero padded rows
/// (`kernels/gpu/pad_rows_f16.metal`). Dispatch
/// `grid = [P*D, 1, 1]`, `threadgroup = [256, 1, 1]`.
pub fn pad_rows_f16(
    t: usize,
    d: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let mut spec = KernelSpec::new("pad_rows_f16", gpu_body!("pad_rows_f16.metal"));
    spec.inputs = vec!["h".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("D", TemplateArg::Int(d as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, padded, d],
        dtype: DType::F16,
    }];
    (spec, [padded * d, 1, 1], [256, 1, 1])
}

/// FP16 gate GEMM with SwiGLU epilogue (`kernels/gpu/f16_gate_swiglu.metal`).
/// Inputs `x` F16 `[1, P, K]`, `weight` F16 `[N, K]`, `up` F16 `[1, P, N]`,
/// `iterations` I32 `[1] = K/32`; output `out` F16 `[1, P, N]`. Dispatch
/// `grid = [N, P/64*4, 1]`, `threadgroup = [32, 4, 1]`.
pub fn f16_gate_swiglu(
    k: usize,
    n: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("f16_gate_swiglu", gpu_body!("f16_gate_swiglu.metal"));
    spec.header = include_hdr!("mlx_complex.h").to_string()
        + include_hdr!("steel_gate_swiglu.h");
    spec.inputs = vec!["x".into(), "weight".into(), "up".into(), "iterations".into()];
    spec.templates = vec![
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(n as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, 64, n],
        dtype: DType::F16,
    }];
    (spec, [n, 4, 1], [32, 4, 1])
}

/// Interleaved Q/K RMSNorm + pair RoPE
/// (`kernels/gpu/interleaved_qk_norm_rope.metal`). Strided (reads `*_strides`
/// on q, k, wq, wk, cos_t, sin_t). Templates `TQ`/`TK` DType plus
/// `B`/`L`/`H`/`D` Int. Dispatch `grid = [B*L*H*32, 1, 1]`,
/// `threadgroup = [256, 1, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn interleaved_qk_norm_rope(
    dtype: DType,
    b: usize,
    l: usize,
    h: usize,
    d: usize,
) -> KernelSpec {
    let mut spec = KernelSpec::new("interleaved_qk_norm_rope", gpu_body!("interleaved_qk_norm_rope.metal")).strided();
    spec.inputs = vec![
        "q".into(),
        "k".into(),
        "wq".into(),
        "wk".into(),
        "cos_t".into(),
        "sin_t".into(),
    ];
    spec.templates = vec![
        ("TQ", TemplateArg::DType(dtype)),
        ("TK", TemplateArg::DType(dtype)),
        ("B", TemplateArg::Int(b as i32)),
        ("L", TemplateArg::Int(l as i32)),
        ("H", TemplateArg::Int(h as i32)),
        ("D", TemplateArg::Int(d as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec { name: "out_q".into(), shape: vec![b, h, l, d], dtype },
        OutputSpec { name: "out_k".into(), shape: vec![b, h, l, d], dtype },
    ];
    spec
}

/// One row, row4-packed down projection
/// (`kernels/gpu/swiglu_down_m1_packed.metal`). Inputs `packed_down` BF16
/// `[256, 3072, 4]`, `activation` BF16 `[3072]`; output `output` BF16 `[1024]`.
/// Dispatch `grid = [2048, 1, 4]`, `threadgroup = [32, 1, 4]`.
pub fn swiglu_down_m1_packed() -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("swiglu_down_m1_packed", gpu_body!("swiglu_down_m1_packed.metal"));
    spec.header = include_hdr!("mlx_preamble.h").to_string();
    spec.inputs = vec!["packed_down".into(), "activation".into()];
    spec.output_shapes = vec![OutputSpec {
        name: "output".into(),
        shape: vec![1024],
        dtype: DType::BF16,
    }];
    (spec, [2048, 1, 4], [32, 1, 4])
}

/// Two rows, fused gate/up projection
/// (`kernels/gpu/swiglu_gate_up_m2.metal`). Inputs `w_gate`/`w_up` BF16
/// `[3072, 1024]`, `x` BF16 `[1, 2, 1024]`; output `activation` BF16
/// `[1, 2, 3072]`. Dispatch `grid = [32, 3072, 1]`,
/// `threadgroup = [32, 4, 1]`.
pub fn swiglu_gate_up_m2() -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("swiglu_gate_up_m2", gpu_body!("swiglu_gate_up_m2.metal"));
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("swiglu_activation.h")
    );
    spec.inputs = vec!["w_gate".into(), "w_up".into(), "x".into()];
    spec.output_shapes = vec![OutputSpec {
        name: "activation".into(),
        shape: vec![1, 2, 3072],
        dtype: DType::BF16,
    }];
    (spec, [32, 3072, 1], [32, 4, 1])
}

/// FP16 GEMM, FP32 accumulate, BF16 output (`kernels/gpu/f16_gemm_bf16.metal`).
/// Unreferenced in apxinf's Rust; contract inferred from the body: inputs
/// `x` F16 `[1, P, K]`, `weight` F16 `[K, N]`; output `out` BF16 `[1, T, N]`.
/// Dispatch `grid = [N/64*128, P/64, 1]`, `threadgroup = [128, 1, 1]`.
pub fn f16_gemm_bf16(
    t: usize,
    k: usize,
    n: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let mut spec = KernelSpec::new("f16_gemm_bf16", gpu_body!("f16_gemm_bf16.metal"));
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("simdgroup_mma.h")
    );
    spec.inputs = vec!["x".into(), "weight".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(n as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, t, n],
        dtype: DType::BF16,
    }];
    (spec, [n / 64 * 128, padded / 64, 1], [128, 1, 1])
}

/// High-half FP16 GEMM plus low-half output copy
/// (`kernels/gpu/f16_gemm_bf16_high.metal`). Unreferenced in apxinf's Rust;
/// contract inferred from the body: inputs `weight` F16 `[K, NW]`, `lo` BF16
/// `[1, T, NW]`, `x` F16 `[1, P, K]`; output `out` BF16 `[1, T, N]` with
/// `N = 2*NW`. Dispatch `grid = [NW/64*128, P/64, 1]`,
/// `threadgroup = [128, 1, 1]`.
pub fn f16_gemm_bf16_high(
    t: usize,
    k: usize,
    nw: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let n = nw * 2;
    let mut spec = KernelSpec::new("f16_gemm_bf16_high", gpu_body!("f16_gemm_bf16_high.metal"));
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("simdgroup_mma.h")
    );
    spec.inputs = vec!["weight".into(), "lo".into(), "x".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("NW", TemplateArg::Int(nw as i32)),
        ("N", TemplateArg::Int(n as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, t, n],
        dtype: DType::BF16,
    }];
    (spec, [nw / 64 * 128, padded / 64, 1], [128, 1, 1])
}

/// Steel unpipelined-K FP16 GEMM (`kernels/gpu/f16_gemm_bf16_steel.metal`).
/// apxinf `F16Gemm::new`: inputs `x` F16 `[1, P, K]`, `weight` F16 `[K, N]`;
/// output `out` BF16 `[1, T, N]`. Dispatch `grid = [N/64*128, P/64, 1]`,
/// `threadgroup = [128, 1, 1]`.
pub fn f16_gemm_bf16_steel(
    t: usize,
    k: usize,
    n: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let mut spec = KernelSpec::new("f16_gemm_bf16_steel", gpu_body!("f16_gemm_bf16_steel.metal"));
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("simdgroup_mma.h")
    );
    spec.inputs = vec!["x".into(), "weight".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(n as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, t, n],
        dtype: DType::BF16,
    }];
    (spec, [n / 64 * 128, padded / 64, 1], [128, 1, 1])
}

/// MLX class-g FP16 NN tile, low half (`kernels/gpu/f16_gemm_bf16_wn2.metal`).
/// apxinf `SplitF16Gemm::low` prefixes the body with
/// `constexpr int WS = N, OFF = 0;`. Inputs `x` F16 `[1, P, K]`, `weight` F16
/// `[K, NW]`; output `out` BF16 `[1, T, NW]`. Dispatch
/// `grid = [NW/64*64, P/64, 1]`, `threadgroup = [64, 1, 1]`.
pub fn f16_gemm_bf16_wn2(
    t: usize,
    k: usize,
    nw: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let source = format!("    constexpr int WS = N, OFF = 0;\n{}", gpu_body!("f16_gemm_bf16_wn2.metal"));
    let mut spec = KernelSpec::new("f16_gemm_bf16_wn2", source);
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("simdgroup_mma.h")
    );
    spec.inputs = vec!["x".into(), "weight".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(nw as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, t, nw],
        dtype: DType::BF16,
    }];
    (spec, [nw / 64 * 64, padded / 64, 1], [64, 1, 1])
}

/// High-half FP16 GEMM with low-half copy prologue
/// (`kernels/gpu/f16_gemm_bf16_wn2_copy_low.metal`). apxinf
/// `SplitF16Gemm::high` concatenates the copy body then
/// `constexpr int WS = NW, OFF = NW;` then the wn2 body. Inputs `weight` F16
/// `[K, NW]`, `lo` BF16 `[1, T, NW]`, `x` F16 `[1, P, K]`; output `out` BF16
/// `[1, T, 2*NW]`. Dispatch `grid = [NW/64*64, P/64, 1]`,
/// `threadgroup = [64, 1, 1]`.
pub fn f16_gemm_bf16_wn2_copy_low(
    t: usize,
    k: usize,
    nw: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let n = nw * 2;
    let source = format!(
        "{}    constexpr int WS = NW, OFF = NW;\n{}",
        gpu_body!("f16_gemm_bf16_wn2_copy_low.metal"),
        gpu_body!("f16_gemm_bf16_wn2.metal")
    );
    let mut spec = KernelSpec::new("f16_gemm_bf16_wn2_copy_low", source);
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("simdgroup_mma.h")
    );
    spec.inputs = vec!["weight".into(), "lo".into(), "x".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("NW", TemplateArg::Int(nw as i32)),
        ("N", TemplateArg::Int(n as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, t, n],
        dtype: DType::BF16,
    }];
    (spec, [nw / 64 * 64, padded / 64, 1], [64, 1, 1])
}

/// Metal 4 MPP FP16 GEMM, low half (`kernels/gpu/mpp_f16_gemm_bf16.metal`).
/// apxinf `SplitMppF16Gemm::low` prefixes `constexpr int WS = N, OFF = 0;`.
/// Inputs `x` F16 `[1, P, K]`, `weight` F16 `[K, NW]`; output `out` BF16
/// `[1, T, NW]`. Dispatch `grid = [NW/64*128, P/64, 1]`,
/// `threadgroup = [128, 1, 1]`. Reads `x_shape`, so the wrapper injects the
/// `x_shape` metadata binding.
pub fn mpp_f16_gemm_bf16(
    t: usize,
    k: usize,
    n: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let source = format!("    constexpr int WS = N, OFF = 0;\n{}", gpu_body!("mpp_f16_gemm_bf16.metal"));
    let mut spec = KernelSpec::new("mpp_f16_gemm_bf16", source);
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("metal_tensor_mpp.h")
    );
    spec.inputs = vec!["x".into(), "weight".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(n as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, t, n],
        dtype: DType::BF16,
    }];
    (spec, [n / 64 * 128, padded / 64, 1], [128, 1, 1])
}

/// Metal 4 MPP FP16 GEMM high half with low-half copy prologue
/// (`kernels/gpu/mpp_f16_gemm_bf16_copy_low.metal`). apxinf
/// `SplitMppF16Gemm::high` concatenates the copy body then
/// `constexpr int WS = NW, OFF = NW;` then the mpp body. Inputs `weight` F16
/// `[K, NW]`, `lo` BF16 `[1, T, NW]`, `x` F16 `[1, P, K]`; output `out` BF16
/// `[1, T, 2*NW]`. Dispatch `grid = [NW/64*128, P/64, 1]`,
/// `threadgroup = [128, 1, 1]`.
pub fn mpp_f16_gemm_bf16_copy_low(
    t: usize,
    k: usize,
    nw: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let padded = t.div_ceil(64) * 64;
    let n = nw * 2;
    let source = format!(
        "{}    constexpr int WS = NW, OFF = NW;\n{}",
        gpu_body!("mpp_f16_gemm_bf16_copy_low.metal"),
        gpu_body!("mpp_f16_gemm_bf16.metal")
    );
    let mut spec = KernelSpec::new("mpp_f16_gemm_bf16_copy_low", source);
    spec.header = format!(
        "{}{}",
        include_hdr!("mlx_preamble.h"),
        include_hdr!("metal_tensor_mpp.h")
    );
    spec.inputs = vec!["weight".into(), "lo".into(), "x".into()];
    spec.templates = vec![
        ("T", TemplateArg::Int(t as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("NW", TemplateArg::Int(nw as i32)),
        ("N", TemplateArg::Int(n as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, t, n],
        dtype: DType::BF16,
    }];
    (spec, [nw / 64 * 128, padded / 64, 1], [128, 1, 1])
}

fn h3_gate_inputs(spec: &mut KernelSpec, rows: usize, width: usize, slots: usize, indices: [usize; 3]) {
    assert!(rows > 0 && (1..=5376).contains(&width));
    assert!(indices.iter().all(|&i| i < slots));
    let [gate_slot, shift_slot, scale_slot] = indices;
    spec.inputs = vec![
        "residual".into(),
        "branch".into(),
        "gate_modulation".into(),
        "row_map".into(),
        "weight".into(),
        "norm_modulation".into(),
        "eps".into(),
    ];
    spec.templates = vec![
        ("ROWS", TemplateArg::Int(rows as i32)),
        ("WIDTH", TemplateArg::Int(width as i32)),
        ("SLOTS", TemplateArg::Int(slots as i32)),
        ("GATE_SLOT", TemplateArg::Int(gate_slot as i32)),
        ("SHIFT_SLOT", TemplateArg::Int(shift_slot as i32)),
        ("SCALE_SLOT", TemplateArg::Int(scale_slot as i32)),
    ];
}

/// Fused MiniMax-H3 BF16 residual gate + exact 256-way SIMD-shuffle RMSNorm + AdaLN modulation.
pub fn h3_gate_adaln_bf16_exact_simd(
    rows: usize,
    width: usize,
    slots: usize,
    gate_slot: usize,
    shift_slot: usize,
    scale_slot: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "h3_gate_adaln_bf16_exact_simd",
        gpu_body!("h3_gate_adaln_bf16_exact_simd.metal"),
    );
    spec.header = include_hdr!("h3_adaln.h").into();
    h3_gate_inputs(&mut spec, rows, width, slots, [gate_slot, shift_slot, scale_slot]);
    spec.output_shapes = vec![
        OutputSpec {
            name: "gated_residual".into(),
            shape: vec![rows, width],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "output".into(),
            shape: vec![rows, width],
            dtype: DType::BF16,
        },
    ];
    (spec, [rows * 256, 1, 1], [256, 1, 1])
}

/// Fused MiniMax-H3 cooperative BF16 QKV split + per-head Q/K RMSNorm + split-half RoPE.
pub fn h3_qkv_rope_bf16_coop(
    seq: usize,
    heads: usize,
    rope_half: usize,
    grouped: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let spec = KernelSpec::new(
        "h3_qkv_rope_bf16_coop",
        gpu_body!("h3_qkv_rope_bf16_coop.metal"),
    );
    h3_qkv_spec(spec, seq, heads, rope_half, grouped)
}

/// H3 QKV projection postprocessing with MLX BF16 weighted RMSNorm boundaries.
pub fn h3_qkv_rope_bf16_simd(
    seq: usize,
    heads: usize,
    rope_half: usize,
    grouped: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert_eq!(rope_half % 4, 0, "SIMD RoPE half width must be a multiple of 4");
    let spec = KernelSpec::new(
        "h3_qkv_rope_bf16_simd",
        gpu_body!("h3_qkv_rope_bf16_simd.metal"),
    );
    h3_qkv_spec(spec, seq, heads, rope_half, grouped)
}

fn h3_qkv_spec(
    mut spec: KernelSpec,
    seq: usize,
    heads: usize,
    rope_half: usize,
    grouped: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(seq > 0 && heads > 0 && (1..=64).contains(&rope_half));
    let head_dim = 128usize;
    spec.inputs = vec![
        "qkv".into(),
        "q_weight".into(),
        "k_weight".into(),
        "rope_cos".into(),
        "rope_sin".into(),
        "eps".into(),
    ];
    spec.templates = vec![
        ("SEQ", TemplateArg::Int(seq as i32)),
        ("HEADS", TemplateArg::Int(heads as i32)),
        ("ROPE_HALF", TemplateArg::Int(rope_half as i32)),
        ("GROUPED", TemplateArg::Bool(grouped)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "query".into(),
            shape: vec![seq, heads, head_dim],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "key".into(),
            shape: vec![seq, heads, head_dim],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "value".into(),
            shape: vec![seq, heads, head_dim],
            dtype: DType::BF16,
        },
    ];
    let head_groups = heads.div_ceil(4);
    (spec, [head_groups * 128, seq, 1], [128, 1, 1])
}

/// Fused non-affine LayerNorm (width=4096, eps=1e-6) + AdaLN scale modulation `(1 + mod)`.
pub fn layer_norm_modulate_4096(rows: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "layer_norm_modulate_4096",
        gpu_body!("layer_norm_modulate_4096.metal"),
    )
    .strided();
    spec.inputs = vec!["x".into(), "mod".into()];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, rows, 4096],
        dtype: DType::BF16,
    }];
    (spec, [256, rows, 1], [256, 1, 1])
}

/// Fused tanh-gated residual + LayerNorm-4096 + AdaLN scale modulation (`qwen_image21`).
pub fn gated_residual_layer_norm_modulate_4096(rows: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "gated_residual_layer_norm_modulate_4096",
        gpu_body!("gated_residual_layer_norm_modulate_4096.metal"),
    )
    .strided();
    spec.inputs = vec!["x".into(), "a".into(), "gate_mod".into(), "mod".into()];
    spec.output_shapes = vec![
        OutputSpec {
            name: "x1".into(),
            shape: vec![1, rows, 4096],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "out".into(),
            shape: vec![1, rows, 4096],
            dtype: DType::BF16,
        },
    ];
    (spec, [256, rows, 1], [256, 1, 1])
}

/// Fused MiniMax-H3 BF16 residual gate + SIMD RMSNorm + AdaLN + dynamic per-row INT8 quantizer.
pub fn h3_gate_adaln_quantize_int8(
    rows: usize,
    width: usize,
    slots: usize,
    gate_slot: usize,
    shift_slot: usize,
    scale_slot: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "h3_gate_adaln_quantize_int8",
        gpu_body!("h3_gate_adaln_quantize_int8.metal"),
    );
    spec.header = [include_hdr!("h3_adaln.h"), include_hdr!("h3_quantize.h")].join("\n");
    h3_gate_inputs(&mut spec, rows, width, slots, [gate_slot, shift_slot, scale_slot]);
    spec.output_shapes = vec![
        OutputSpec {
            name: "gated_residual".into(),
            shape: vec![rows, width],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "quantized".into(),
            shape: vec![rows, width],
            dtype: DType::I8,
        },
        OutputSpec {
            name: "quantized_scales".into(),
            shape: vec![rows],
            dtype: DType::F32,
        },
    ];
    (spec, [rows * 256, 1, 1], [256, 1, 1])
}

/// Dynamic per-row symmetric BF16 -> INT8 quantizer with SIMD max-abs reduction.
pub fn h3_quantize_bf16_int8_rows(rows: usize, width: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && width > 0);
    let mut spec = KernelSpec::new(
        "h3_quantize_bf16_int8_rows",
        gpu_body!("h3_quantize_bf16_int8_rows.metal"),
    );
    spec.header = include_hdr!("h3_quantize.h").into();
    spec.inputs = vec!["input".into()];
    spec.templates = vec![
        ("ROWS", TemplateArg::Int(rows as i32)),
        ("WIDTH", TemplateArg::Int(width as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "output".into(),
            shape: vec![rows, width],
            dtype: DType::I8,
        },
        OutputSpec {
            name: "scales".into(),
            shape: vec![rows],
            dtype: DType::F32,
        },
    ];
    (spec, [rows * 256, 1, 1], [256, 1, 1])
}

/// True in-place PagedAttention KV-cache scatter (`key`/`value` -> `k_cache`/`v_cache` via `slot_mapping`).
pub fn paged_kv_write(
    dtype: DType,
    num_tokens: usize,
    num_blocks: usize,
    block_size: usize,
    hkv: usize,
    head_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("paged_kv_write", gpu_body!("paged_kv_write.metal"));
    spec.inputs = vec!["key".into(), "value".into(), "slot_mapping".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("NUM_TOKENS", TemplateArg::Int(num_tokens as i32)),
        ("HKV", TemplateArg::Int(hkv as i32)),
        ("HEAD_DIM", TemplateArg::Int(head_dim as i32)),
        ("BLOCK_SIZE", TemplateArg::Int(block_size as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "k_cache".into(),
            shape: vec![num_blocks, block_size, hkv, head_dim],
            dtype,
        },
        OutputSpec {
            name: "v_cache".into(),
            shape: vec![num_blocks, block_size, hkv, head_dim],
            dtype,
        },
    ];
    (spec, [head_dim, hkv, num_tokens], [head_dim.min(256), 1, 1])
}

/// 8-SIMD-group online-softmax GQA PagedAttention decode.
pub fn paged_attention_decode(
    dtype: DType,
    batch: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    block_size: usize,
    max_blocks_per_seq: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(batch > 0 && hkv > 0 && hq > 0 && hq % hkv == 0);
    assert!(head_dim > 0 && head_dim % 32 == 0 && head_dim <= 512);
    assert!(block_size > 0 && max_blocks_per_seq > 0);
    assert!(matches!(dtype, DType::BF16 | DType::F16 | DType::F32));
    let mut spec = KernelSpec::new(
        "paged_attention_decode",
        gpu_body!("paged_attention_decode.metal"),
    );
    spec.inputs = vec![
        "query".into(),
        "k_cache".into(),
        "v_cache".into(),
        "block_tables".into(),
        "context_lens".into(),
        "scale".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("PARTS", TemplateArg::Int(1)),
        ("Q_TILE", TemplateArg::Int(1)),
        ("HQ", TemplateArg::Int(hq as i32)),
        ("HKV", TemplateArg::Int(hkv as i32)),
        ("HEAD_DIM", TemplateArg::Int(head_dim as i32)),
        ("BLOCK_SIZE", TemplateArg::Int(block_size as i32)),
        ("MAX_BLOCKS_PER_SEQ", TemplateArg::Int(max_blocks_per_seq as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![batch, hq, head_dim],
        dtype,
    }];
    (spec, [256 * hq, batch, 1], [256, 1, 1])
}

/// Two launches for split-KV paged attention. Allocate the first output
/// from its declared shape as FP32 scratch and bind it as the sole input
/// of the second launch on the same stream.
pub fn paged_attention_decode_split(
    dtype: DType,
    batch: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    block_size: usize,
    max_blocks_per_seq: usize,
    splits: usize,
) -> [(KernelSpec, [usize; 3], [usize; 3]); 2] {
    assert!((2..=256).contains(&splits));
    let (mut partial, mut grid, tg) =
        paged_attention_decode(dtype, batch, hq, hkv, head_dim, block_size, max_blocks_per_seq);
    let mut reduce = KernelSpec::new(
        "paged_attention_reduce",
        gpu_body!("paged_attention_reduce.metal"),
    );
    reduce.inputs = vec!["partials".into()];
    reduce.output_shapes = partial.output_shapes;
    reduce.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("HQ", TemplateArg::Int(hq as i32)),
        ("HEAD_DIM", TemplateArg::Int(head_dim as i32)),
        ("PARTS", TemplateArg::Int(splits as i32)),
    ];
    let tile = [4, 2, 1]
        .into_iter()
        .find(|&tile| hq % (hkv * tile) == 0 && head_dim * tile <= 512)
        .unwrap();
    for (key, arg) in &mut partial.templates {
        match *key {
            "PARTS" => *arg = TemplateArg::Int(splits as i32),
            "Q_TILE" => *arg = TemplateArg::Int(tile as i32),
            _ => {}
        }
    }
    grid[0] /= tile;
    partial.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![batch, hq, splits * (head_dim + 2)],
        dtype: DType::F32,
    }];
    grid[2] = splits;
    [
        (partial, grid, tg),
        (reduce, [32 * hq, batch, 1], [32, 1, 1]),
    ]
}

mod hybrid;
pub use hybrid::{
    hyper_add_norm, hyper_down_act, hyper_norm, hyper_norm_rows, hyper_up_mix, hyper_up_mix_mpp,
    moe_combine_shared, moe_router_sigmoid_topk, moe_router_softmax_topk, qsa_block_mask,
    qsa_attention_pass1, qsa_attention_pass2, qsa_decode_scores, qsa_indexer_scores, qsa_indexer_scores_mpp, qsa_prep_qk,
};

fn qk_outputs(batch: usize, length: usize, hq: usize, hkv: usize, dim: usize) -> Vec<OutputSpec> {
    [("out_q", hq), ("out_k", hkv)].map(|(name, heads)| OutputSpec {
        name: name.into(), shape: vec![batch, heads, length, dim], dtype: DType::BF16,
    }).to_vec()
}

/// Half-split partial RoPE on BF16 query and key heads after RMSNorm.
/// The inputs are Q, K [batch, length, heads, dim], two [dim] weights,
/// an FP32 [length, rotary] table of cosine/sine halves and an FP32 epsilon.
pub fn split_qk_norm_rope(
    batch: usize, length: usize, hq: usize, hkv: usize, dim: usize, rotary: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(batch > 0 && length > 0 && hq > 0 && hkv > 0 && hq % hkv == 0);
    assert!(matches!(dim, 128 | 256) && matches!(rotary, 64 | 128));
    let mut spec = KernelSpec::new("split_qk_norm_rope", gpu_body!("split_qk_norm_rope.metal")).strided();
    spec.header = include_hdr!("bf16_rope.h").into();
    spec.inputs = ["q", "k", "wq", "wk", "coeff", "eps"].map(String::from).to_vec();
    spec.templates = vec![
        ("HQ", TemplateArg::Int(hq as i32)), ("HKV", TemplateArg::Int(hkv as i32)),
        ("LENGTH", TemplateArg::Int(length as i32)), ("DIM", TemplateArg::Int(dim as i32)),
        ("ROT", TemplateArg::Int(rotary as i32)),
    ];
    spec.output_shapes = qk_outputs(batch, length, hq, hkv, dim);
    (spec, [32 * batch * length * (hq + hkv), 1, 1], [128, 1, 1])
}

/// Metal 4 BF16 Q/K projection, per-head RMSNorm and half-split RoPE.
/// A single sequence of rows uses 128-wide heads and a full FP32 rotary table.
pub fn mpp_project_qk_norm_rope(
    rows: usize, k: usize, hq: usize, hkv: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && rows % 64 == 0 && k > 0 && k % 64 == 0);
    assert!(hq > 0 && hkv > 0 && hq % hkv == 0);
    let mut spec = KernelSpec::new("mpp_project_qk_norm_rope", gpu_body!("mpp_project_qk_norm_rope.metal"));
    spec.output_shapes = qk_outputs(1, rows, hq, hkv, 128);
    spec.header = [include_hdr!("metal_tensor_mpp.h"), include_hdr!("bf16_rope.h")].join("\n");
    spec.inputs = ["x", "proj_q", "proj_k", "wq", "wk", "coeff", "eps"].map(String::from).to_vec();
    spec.templates = [("M", rows), ("K", k), ("HQ", hq), ("HKV", hkv)]
        .map(|(key, value)| (key.into(), TemplateArg::Int(value as i32))).to_vec();
    (spec, [128 * (rows / 64), hq + hkv, 1], [128, 1, 1])
}
