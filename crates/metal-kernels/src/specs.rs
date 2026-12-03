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
