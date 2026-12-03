use crate::DType;

/// Compile-time argument of a custom Metal kernel template.
///
/// The MSL `template<typename InT, int C, bool Flag>` header is built by
/// [`Launcher`](crate::Launcher) from this list, in declaration order. Kernels
/// carried from apxinf pass their templates through unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateArg {
    DType(DType),
    Int(i32),
    Bool(bool),
}

impl TemplateArg {
    /// The MSL declaration fragment for this argument.
    pub fn decl(&self, name: &str) -> String {
        match self {
            TemplateArg::DType(DType::F32) => format!("typename {name}"),
            TemplateArg::DType(DType::F16) => format!("typename {name}"),
            TemplateArg::DType(DType::BF16) => format!("typename {name}"),
            TemplateArg::DType(DType::I32) => format!("typename {name}"),
            TemplateArg::DType(DType::U32) => format!("typename {name}"),
            TemplateArg::DType(DType::Bool) => format!("bool {name}"),
            TemplateArg::Int(v) => format!("int {name} = {v}"),
            TemplateArg::Bool(v) => format!("bool {name} = {v}"),
        }
    }
}

/// One declared shape and element type of an output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// Launch geometry of a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub grid: [usize; 3],
    pub threadgroup: [usize; 3],
}

/// The complete declaration of one kernel.
///
/// The spec is the only engine facing type. Everything the launcher needs to
/// build the MSL wrapper and issue a launch is here. A kernel with a fixed
/// geometry sets `grid` and `threadgroup` and ignores `shape`. A shape driven
/// kernel sets them to zero and supplies a closure that computes geometry from
/// the input shapes.
#[derive(Clone, Debug)]
pub struct KernelSpec {
    pub name: String,
    pub source: String,
    /// Extra MSL included before the wrapper, shared by several kernels.
    pub header: String,
    pub inputs: Vec<String>,
    /// When true the launcher makes every input row contiguous before the
    /// launch. When false the source indexes each input through
    /// `<name>_strides`.
    pub row_contiguous: bool,
    pub templates: Vec<(&'static str, TemplateArg)>,
    pub fixed_geometry: Option<Geometry>,
    pub output_shapes: Vec<OutputSpec>,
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
            fixed_geometry: None,
            output_shapes: Vec::new(),
            qualified_architectures: &[],
        }
    }

    pub fn strided(mut self) -> Self {
        self.row_contiguous = false;
        self
    }
}
