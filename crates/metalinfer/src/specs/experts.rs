//! Routed expert projection builders. The route plan is reusable across
//! interleaved low-bit and separate gate/up matrices.
use crate::{DType, ExactnessClass, KernelSpec, OutputSpec, TemplateArg};

/// The down projection consumes one activation per routed pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeStage {
    SwiGLU,
    Down,
}

/// E4M3 weights in U8 storage, FP32 scales in [experts, out/128, in/128]
/// order and BF16 input and output.
pub fn block_fp8_moe(
    stage: MoeStage,
    rows: usize,
    top_k: usize,
    in_dim: usize,
    out_dim: usize,
    routing: MoeRouting,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    selected_experts(stage, rows, top_k, in_dim, out_dim, routing, true)
}

/// Separate gate, up and down matrices in BF16 [experts, out, in] order.
pub fn bf16_moe(
    stage: MoeStage,
    rows: usize,
    top_k: usize,
    in_dim: usize,
    out_dim: usize,
    routing: MoeRouting,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    selected_experts(stage, rows, top_k, in_dim, out_dim, routing, false)
}

fn selected_experts(
    stage: MoeStage,
    rows: usize,
    top_k: usize,
    k: usize,
    n: usize,
    routing: MoeRouting,
    fp8: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && top_k > 0 && k > 0 && k % 128 == 0 && n > 0 && n % 128 == 0);
    let (mut spec, names) = match (stage, fp8) {
        (MoeStage::SwiGLU, true) => (
            KernelSpec::new("block_fp8_swiglu", gpu_body!("block_fp8_swiglu.metal")),
            vec!["x", "ids", "gate", "gate_scales", "up", "up_scales"],
        ),
        (MoeStage::Down, true) => (
            KernelSpec::new("block_fp8_down", gpu_body!("block_fp8_down.metal")),
            vec!["act", "ids", "down", "down_scales"],
        ),
        (MoeStage::SwiGLU, false) => (
            KernelSpec::new("bf16_moe_swiglu", gpu_body!("bf16_moe_swiglu.metal")),
            vec!["x", "ids", "gate", "up"],
        ),
        (MoeStage::Down, false) => (
            KernelSpec::new("bf16_moe_down", gpu_body!("bf16_moe_down.metal")),
            vec!["act", "ids", "down"],
        ),
    };
    spec.exactness = if fp8 { ExactnessClass::Quantized } else { ExactnessClass::ReorderedFp32 };
    let (output, shape, tile) = match stage {
        MoeStage::SwiGLU => ("act", vec![rows * top_k, n], 2),
        MoeStage::Down => ("y", vec![rows, top_k, 1, n], 4),
    };
    spec.header = [
        include_hdr!("moe_slot_m4_lut.h"),
        include_hdr!("bf16_math.h"),
        include_hdr!("expert_gemv.h"),
    ]
    .join("\n");
    spec.inputs = names.into_iter().map(String::from).collect();
    spec.templates = vec![
        ("IN", TemplateArg::Int(k as i32)),
        ("OUT", TemplateArg::Int(n as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("TM", TemplateArg::Int(tile as i32)),
        ("DIRECT", TemplateArg::Bool(routing == MoeRouting::Direct)),
    ];
    if fp8 {
        spec.templates.push(("VECTORIZED", TemplateArg::Bool(false)));
    }
    spec.output_shapes = vec![OutputSpec {
        name: output.into(),
        shape,
        dtype: DType::BF16,
    }];
    (
        spec,
        [32, n / tile, routing.slots(rows * top_k)],
        [32, 4, 1],
    )
}

/// Decode four consecutive E4M3 codes together without changing the
/// weight format, scales, or order of BF16 rounding.
pub fn with_vectorized_fp8(mut spec: KernelSpec) -> KernelSpec {
    let (_, flag) = spec
        .templates
        .iter_mut()
        .find(|(name, _)| *name == "VECTORIZED")
        .expect("expected a block FP8 MoE projection");
    *flag = TemplateArg::Bool(true);
    spec
}

/// M=4 shared-weight MoE slot planner (`kernels/gpu/moe_slot_plan_m4.metal`).
/// Groups routing pairs sharing an expert into up to 4-pair slots.
/// Dispatch with `grid = [experts, 1, 1]`, `threadgroup = [experts, 1, 1]`.
pub fn moe_slot_plan_m4(
    experts: usize,
    n_pairs: usize,
    np_max: usize,
    slot_cap: usize,
) -> KernelSpec {
    assert!((1..=1024).contains(&experts) && n_pairs > 0 && np_max >= n_pairs);
    assert!(slot_cap >= n_pairs.div_ceil(4));
    let mut spec = KernelSpec::new("moe_slot_plan_m4", gpu_body!("moe_slot_plan_m4.metal"));
    spec.inputs = vec!["idx".into()];
    spec.templates = vec![
        ("E", TemplateArg::Int(experts as i32)),
        ("NP", TemplateArg::Int(n_pairs as i32)),
        ("SCAP", TemplateArg::Int(slot_cap as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "plan".into(),
        shape: vec![slot_cap, 5],
        dtype: DType::U32,
    }];
    spec
}

/// Format of the fourth input to an M=4 MoE projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeRouting {
    /// The [capacity, 5] U32 output of `moe_slot_plan_m4`.
    Slots(usize),
    /// Flat U32 expert IDs. Use one slot per pair and skip planning.
    Direct,
}

impl From<usize> for MoeRouting {
    fn from(capacity: usize) -> Self {
        Self::Slots(capacity)
    }
}

impl MoeRouting {
    pub fn slots(self, pairs: usize) -> usize {
        match self {
            Self::Slots(n) => {
                assert!(n >= pairs.div_ceil(4));
                n
            }
            Self::Direct => pairs,
        }
    }

    pub fn grid(self, pairs: usize, out_dim: usize) -> [usize; 3] {
        [32, out_dim.div_ceil(2) * self.slots(pairs), 1]
    }
}

/// Opt a shared-weight MoE projection into FP4 dot products using FMA.
/// The scaled group result is still rounded before adding it to the lane.
/// FP32 activations and FP8 weights always keep separate multiplication.
pub fn with_moe_fused_dot(mut spec: KernelSpec) -> KernelSpec {
    let (_, fused) = spec
        .templates
        .iter_mut()
        .find(|(name, _)| *name == "FUSED_DOT")
        .expect("expected an M=4 MoE projection");
    *fused = TemplateArg::Bool(true);
    spec
}

/// Routed group-64 affine Q4 with BF16 scales, biases and activations.
/// Gate and up rows are interleaved. The gate stage also takes two F32 caps.
pub fn moe_affine_q4(
    stage: MoeStage,
    rows: usize,
    top_k: usize,
    k: usize,
    n: usize,
    routing: MoeRouting,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && top_k > 0 && k > 0 && k % 64 == 0 && n > 0);
    let (mut spec, names, output, shape) = match stage {
        MoeStage::SwiGLU => {
            assert_eq!(n % 2, 0);
            (
                KernelSpec::new(
                    "moe_affine_q4_swiglu",
                    gpu_body!("moe_affine_q4_swiglu.metal"),
                ),
                vec!["w", "scales", "biases", "x", "plan", "gcap", "ucap"],
                "act",
                vec![rows * top_k, n / 2],
            )
        }
        MoeStage::Down => (
            KernelSpec::new("moe_affine_q4_down", gpu_body!("moe_affine_q4_down.metal")),
            vec!["w", "scales", "biases", "act", "plan"],
            "y",
            vec![rows, top_k, 1, n],
        ),
    };
    spec.header = [
        include_hdr!("moe_slot_m4_lut.h"),
        include_hdr!("moe_slot_m4.h"),
    ]
    .join("\n");
    spec.inputs = names.into_iter().map(String::from).collect();
    spec.templates = vec![
        ("IN", TemplateArg::Int(k as i32)),
        ("OUT", TemplateArg::Int(n as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("DIRECT", TemplateArg::Bool(routing == MoeRouting::Direct)),
        ("FAST", TemplateArg::Bool(k % 512 == 0)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: output.into(),
        shape,
        dtype: DType::BF16,
    }];
    (spec, routing.grid(rows * top_k, n), [32, 4, 1])
}

/// Vectorized M=4 shared-weight MoE QMV (`kernels/gpu/moe_slot_m4_qmv.metal`).
/// Dispatch with `routing.grid(rows * top_k, out_dim)` and `threadgroup = [32, 4, 1]`.
/// Passing an integer capacity is equivalent to `MoeRouting::Slots(capacity)`.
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
    routing: impl Into<MoeRouting>,
) -> KernelSpec {
    assert!(matches!((bits, group_size), (4, 16 | 32) | (8, 32)));
    assert!(in_dim > 0 && in_dim % group_size as usize == 0 && out_dim > 0);
    assert!(rows > 0 && top_k > 0);
    let routing = routing.into();
    routing.slots(rows * top_k);
    let block = 32 * (32 / (bits as usize)) * 2;
    let fast = in_dim % block == 0;
    assert!(x_per_token == 1 || x_per_token == top_k);
    let mut spec = KernelSpec::new("moe_slot_m4_qmv", gpu_body!("moe_slot_m4_qmv.metal"));
    spec.header = [
        include_hdr!("moe_slot_m4_lut.h"),
        include_hdr!("moe_slot_m4.h"),
    ]
    .join("\n");
    spec.inputs = vec!["w".into(), "scales".into(), "x".into(), "plan".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("BITS", TemplateArg::Int(bits)),
        ("GS", TemplateArg::Int(group_size)),
        ("IN", TemplateArg::Int(in_dim as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("TOPK", TemplateArg::Int(top_k as i32)),
        ("XPER", TemplateArg::Int(x_per_token as i32)),
        ("DIRECT", TemplateArg::Bool(routing == MoeRouting::Direct)),
        ("FUSED_DOT", TemplateArg::Bool(false)),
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
/// Dispatch with `routing.grid(rows * top_k, out_dim)` and `threadgroup = [32, 4, 1]`.
/// Passing an integer capacity is equivalent to `MoeRouting::Slots(capacity)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_slot_m4_qmv_swiglu(
    dtype: DType,
    bits: i32,
    group_size: i32,
    in_dim: usize,
    out_dim: usize,
    rows: usize,
    top_k: usize,
    routing: impl Into<MoeRouting>,
    has_scale: bool,
) -> KernelSpec {
    assert!(matches!((bits, group_size), (4, 16 | 32) | (8, 32)));
    assert!(in_dim > 0 && in_dim % group_size as usize == 0 && out_dim > 0);
    assert!(rows > 0 && top_k > 0);
    let routing = routing.into();
    routing.slots(rows * top_k);
    let block = 32 * (32 / (bits as usize)) * 2;
    let fast = in_dim % block == 0;
    assert_eq!(
        out_dim % 2,
        0,
        "gate/up projection requires interleaved pairs"
    );
    let mut spec = KernelSpec::new(
        "moe_slot_m4_qmv_swiglu",
        gpu_body!("moe_slot_m4_qmv_swiglu.metal"),
    );
    spec.header = [
        include_hdr!("moe_slot_m4_lut.h"),
        include_hdr!("moe_slot_m4.h"),
    ]
    .join("\n");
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
        ("DIRECT", TemplateArg::Bool(routing == MoeRouting::Direct)),
        ("FUSED_DOT", TemplateArg::Bool(false)),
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
