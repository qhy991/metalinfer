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
/// row of width 2048.
///
/// Inputs are `x`, `delta`, `weight`. The output `packed` holds the residual
/// in its first 2048 elements and the normalized, weighted values in its
/// second 2048. The source names `EPSILON`, which is replaced with the
/// checkpoint epsilon before the wrapper builds the signature.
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
        shape: vec![4096],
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
        shape: vec![2048],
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
        ("N", TemplateArg::Int(2048)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![2048],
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

/// M=4 shared-weight MoE slot planner (`kernels/gpu/moe_slot_plan_m4.metal`).
/// Groups routing pairs sharing an expert into up to 4-pair slots.
/// Dispatch with `grid = [experts, 1, 1]`, `threadgroup = [experts, 1, 1]`.
pub fn moe_slot_plan_m4(experts: usize, n_pairs: usize, np_max: usize, slot_cap: usize) -> KernelSpec {
    let mut spec = KernelSpec::new("moe_slot_plan_m4", gpu_body!("moe_slot_plan_m4.metal"));
    spec.inputs = vec!["idx".into()];
    spec.templates = vec![
        ("E", TemplateArg::Int(experts as i32)),
        ("NP", TemplateArg::Int(n_pairs as i32)),
        ("NPMAX", TemplateArg::Int(np_max as i32)),
        ("SCAP", TemplateArg::Int(slot_cap as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "plan".into(),
        shape: vec![slot_cap, 5],
        dtype: DType::U32,
    }];
    spec
}

/// Vectorized M=4 shared-weight MoE QMV (`kernels/gpu/moe_slot_m4_qmv.metal`).
/// Dispatch with `grid = [32, 4 * (out_dim / 8) * slot_cap, 1]`, `threadgroup = [32, 4, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_slot_m4_qmv(
    dtype: DType,
    bits: i32,
    group_size: i32,
    in_dim: usize,
    out_dim: usize,
    rows: usize,
    top_k: usize,
    x_per_token: usize,
    slot_cap: usize,
) -> KernelSpec {
    let block = 32 * (32 / (bits as usize)) * 2;
    let fast = out_dim % 8 == 0 && in_dim % block == 0;
    let mut spec = KernelSpec::new("moe_slot_m4_qmv", gpu_body!("moe_slot_m4_qmv.metal"));
    spec.header = include_hdr!("moe_slot_m4_lut.h").to_string();
    spec.inputs = vec!["w".into(), "scales".into(), "x".into(), "plan".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("BITS", TemplateArg::Int(bits)),
        ("GS", TemplateArg::Int(group_size)),
        ("IN", TemplateArg::Int(in_dim as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("XPER", TemplateArg::Int(x_per_token as i32)),
        ("SCAP", TemplateArg::Int(slot_cap as i32)),
        ("FAST", TemplateArg::Bool(fast)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(),
        shape: vec![rows * top_k, out_dim],
        dtype,
    }];
    spec
}

/// Fused M=4 shared-weight MoE gate+up QMV with exact capped SwiGLU epilogue
/// (`kernels/gpu/moe_slot_m4_qmv_swiglu.metal`).
/// Dispatch with `grid = [32, 4 * (out_dim / 8) * slot_cap, 1]`, `threadgroup = [32, 4, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_slot_m4_qmv_swiglu(
    dtype: DType,
    bits: i32,
    group_size: i32,
    in_dim: usize,
    out_dim: usize,
    rows: usize,
    top_k: usize,
    slot_cap: usize,
    has_scale: bool,
) -> KernelSpec {
    let block = 32 * (32 / (bits as usize)) * 2;
    let fast = out_dim % 8 == 0 && in_dim % block == 0;
    let mut spec = KernelSpec::new(
        "moe_slot_m4_qmv_swiglu",
        gpu_body!("moe_slot_m4_qmv_swiglu.metal"),
    );
    spec.header = include_hdr!("moe_slot_m4_lut.h").to_string();
    spec.inputs = vec![
        "w".into(),
        "scales".into(),
        "x".into(),
        "plan".into(),
        "gs".into(),
        "c".into(),
        "gcap".into(),
        "ucap".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("BITS", TemplateArg::Int(bits)),
        ("GS", TemplateArg::Int(group_size)),
        ("IN", TemplateArg::Int(in_dim as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("XPER", TemplateArg::Int(1)),
        ("SCAP", TemplateArg::Int(slot_cap as i32)),
        ("FAST", TemplateArg::Bool(fast)),
        ("HAS_S", TemplateArg::Bool(has_scale)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "act".into(),
        shape: vec![rows * top_k, out_dim / 2],
        dtype,
    }];
    spec
}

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
    let per_tgp = bm * sm * tm;
    let threads = 32 * bn * bm;
    let n_tgp = out_dim.div_ceil(per_tgp);
    let mut spec = KernelSpec::new("multirow_gemv_qkv3", gpu_body!("multirow_gemv_qkv3.metal"));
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
    let mut spec = KernelSpec::new("sample_topkp_stats", gpu_body!("sample_topkp_stats.metal"));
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

/// Scaled MoE SwiGLU (`kernels/gpu/moe_swiglu_scaled.metal`): one thread per
/// output element, softcapped SwiGLU with optional NVFP4 post-scale.
/// Dispatch with `grid = [I, pairs, 1]`, `threadgroup = [min(I, 256), 1, 1]`.
pub fn moe_swiglu_scaled(
    dtype: DType,
    pairs: usize,
    i_dim: usize,
    has_s: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("moe_swiglu_scaled", gpu_body!("moe_swiglu_scaled.metal"))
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
    (spec, [i_dim, pairs, 1], [i_dim.min(256), 1, 1])
}

/// F32 router GEMV over an exact BF16 weight copy
/// (`kernels/gpu/multirow_gemv_router16.metal`). Body is the multirow kernel
/// with `matp` forced to `bfloat`; `TM = 1`. Returns `(spec, grid, threadgroup)`.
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
