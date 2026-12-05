/// Element type of a Metal buffer binding.
///
/// The numeric codes match MLX's `Dtype` ABI so that a kernel spec carried
/// from apxinf keeps its values. BF16 and U32 exist because affine quantized
/// weights are stored as packed U32 words with BF16 scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I32 = 3,
    U32 = 6,
    Bool = 7,
    U8 = 8,
    I8 = 9,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::Bool | DType::U8 | DType::I8 => 1,
        }
    }

    /// Name used as the `template<typename T>` argument in a kernel spec.
    pub fn msl_name(self) -> &'static str {
        match self {
            DType::F32 => "float",
            DType::F16 => "half",
            DType::BF16 => "bfloat",
            DType::I32 => "int",
            DType::U32 => "uint",
            DType::Bool => "bool",
            DType::U8 => "uint8_t",
            DType::I8 => "int8_t",
        }
    }

    /// Underlying MSL scalar name for `atomic<T>` output bindings.
    pub fn msl_atomic_name(self) -> Option<&'static str> {
        match self {
            DType::U32 => Some("uint"),
            DType::I32 => Some("int"),
            DType::F32 => Some("float"),
            _ => None,
        }
    }
}
