use crate::DType;

/// Numerical equivalence contract of a kernel against its stock MLX reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactnessClass {
    /// No explicit contract declared yet.
    Unspecified,
    /// Bit-identical to stock MLX on its qualified architectures (same reduction
    /// order and `#pragma clang fp contract(off)` where required).
    BitExactMlx,
    /// FP32 accumulation or reordered rounding. Error bounds are operator-specific.
    ReorderedFp32,
    /// Quantized or decision-changing fast path (requires opt-in or certified fallback).
    Quantized,
}

/// Zero-copy descriptor bridging a [`KernelSpec`] directly into an MLX
/// `fast::metal_kernel` host (such as `apxinf-mlx::MetalKernel`) without
/// duplicating `.metal` sources or launch geometry across repositories.
#[derive(Clone, Debug, PartialEq)]
pub struct MlxKernelDescriptor {
    pub name: String,
    pub source: String,
    pub header: String,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub output_shapes: Vec<Vec<usize>>,
    pub output_dtypes: Vec<DType>,
    pub templates: Vec<(&'static str, TemplateArg)>,
    pub grid: [usize; 3],
    pub threadgroup: [usize; 3],
    pub row_contiguous: bool,
    pub atomic_outputs: bool,
    pub init_value: Option<f32>,
    pub exactness: ExactnessClass,
    pub fp_contract_off: bool,
}

/// Compile-time argument of a custom Metal kernel template.
///
/// The MSL `template<typename InT, int C, bool Flag>` header is built from
/// this list in declaration order. Kernels carried from apxinf pass their
/// templates through unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TemplateArg {
    DType(DType),
    Int(i32),
    Bool(bool),
}

/// One declared shape and element type of an output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// The complete declaration of one kernel.
///
/// The spec is the only engine facing type. It names the MSL body, the input
/// and output bindings, and the template arguments. Geometry is passed at
/// launch. Most of these kernels take their dispatch size from the input
/// shapes.
#[derive(Clone, Debug)]
pub struct KernelSpec {
    pub name: String,
    pub source: String,
    /// Extra MSL included before the wrapper, shared by several kernels.
    pub header: String,
    pub inputs: Vec<String>,
    /// When false the source indexes each input through `<name>_strides`.
    pub row_contiguous: bool,
    pub templates: Vec<(&'static str, TemplateArg)>,
    pub output_shapes: Vec<OutputSpec>,
    /// When true, output buffers are declared as `device atomic<T>*` (matching
    /// MLX `fast::metal_kernel` `atomic_outputs=true`).
    pub atomic_outputs: bool,
    /// Optional constant fill applied to every output buffer immediately before
    /// the compute pass (matching MLX `init_value`). `Some(0.0)` uses a GPU
    /// blit fill so chained command buffers stay strictly ordered.
    pub init_value: Option<f32>,
    /// Architectures this kernel has a paired receipt on. Empty means the
    /// kernel is architecture agnostic.
    pub qualified_architectures: &'static [&'static str],
    /// Declared numerical equivalence contract against stock MLX.
    pub exactness: ExactnessClass,
    /// The MSL requires a contraction barrier, possibly local to a single
    /// operation. Only `exactness` describes the kernel result.
    pub fp_contract_off: bool,
}

impl KernelSpec {
    pub fn new(name: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            source: source.into(),
            header: String::new(),
            inputs: Vec::new(),
            row_contiguous: true,
            templates: Vec::new(),
            output_shapes: Vec::new(),
            atomic_outputs: false,
            init_value: None,
            qualified_architectures: &[],
            exactness: ExactnessClass::Unspecified,
            fp_contract_off: false,
        }
    }

    pub fn strided(mut self) -> Self {
        self.row_contiguous = false;
        self
    }

    pub fn header(mut self, header: impl Into<String>) -> Self {
        self.header = header.into();
        self
    }

    pub fn with_atomic_outputs(mut self) -> Self {
        self.atomic_outputs = true;
        self
    }

    pub fn with_init_value(mut self, value: f32) -> Self {
        self.init_value = Some(value);
        self
    }

    pub fn with_exactness(mut self, exactness: ExactnessClass) -> Self {
        self.exactness = exactness;
        self
    }

    pub fn with_fp_contract_off(mut self) -> Self {
        self.fp_contract_off = true;
        self
    }

    /// Export this kernel spec and its launch geometry into an
    /// [`MlxKernelDescriptor`] consumable by `apxinf-mlx::MetalKernel` or MLX Python.
    pub fn to_mlx_descriptor(
        &self,
        grid: [usize; 3],
        threadgroup: [usize; 3],
    ) -> MlxKernelDescriptor {
        MlxKernelDescriptor {
            name: self.name.clone(),
            source: self.source.clone(),
            header: self.header.clone(),
            input_names: self.inputs.clone(),
            output_names: self.output_shapes.iter().map(|o| o.name.clone()).collect(),
            output_shapes: self.output_shapes.iter().map(|o| o.shape.clone()).collect(),
            output_dtypes: self.output_shapes.iter().map(|o| o.dtype).collect(),
            templates: self.templates.clone(),
            grid,
            threadgroup,
            row_contiguous: self.row_contiguous,
            atomic_outputs: self.atomic_outputs,
            init_value: self.init_value,
            exactness: self.exactness,
            fp_contract_off: self.fp_contract_off,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_descriptor_preserves_exactness_and_bindings() {
        let mut spec = KernelSpec::new("demo_kernel", "// body")
            .with_exactness(ExactnessClass::BitExactMlx)
            .with_fp_contract_off();
        spec.inputs = vec!["x".into(), "w".into()];
        spec.output_shapes = vec![OutputSpec {
            name: "out".into(),
            shape: vec![1, 4, 2048],
            dtype: DType::BF16,
        }];
        let desc = spec.to_mlx_descriptor([2048, 1, 1], [256, 1, 1]);
        assert_eq!(desc.name, "demo_kernel");
        assert_eq!(desc.input_names, vec!["x", "w"]);
        assert_eq!(desc.output_names, vec!["out"]);
        assert_eq!(desc.output_shapes, vec![vec![1, 4, 2048]]);
        assert_eq!(desc.output_dtypes, vec![DType::BF16]);
        assert_eq!(desc.exactness, ExactnessClass::BitExactMlx);
        assert!(desc.fp_contract_off);
    }
}
