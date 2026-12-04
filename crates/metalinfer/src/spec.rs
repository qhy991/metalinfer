use crate::DType;

/// Compile-time argument of a custom Metal kernel template.
///
/// The MSL `template<typename InT, int C, bool Flag>` header is built from
/// this list in declaration order. Kernels carried from apxinf pass their
/// templates through unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
}
