#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no Metal device is available")]
    NoDevice,

    #[error("cannot pack BF16 projection: {0}")]
    InvalidProjection(&'static str),

    #[error("kernel `{name}` failed to compile: {message}")]
    Compile { name: String, message: String },

    #[error("argument `{name}` is missing")]
    MissingArgument { name: String },

    #[error("argument `{name}` has dtype {expected:?}, got {actual:?}")]
    DTypeMismatch {
        name: String,
        expected: DTypeName,
        actual: DTypeName,
    },

    #[error("argument `{name}` has rank {actual}, expected {expected}")]
    RankMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error("shape of `{name}` does not match: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("flattened element count of `{name}` overflows the signed 32-bit index")]
    IndexOverflow { name: String },

    #[error("buffer of `{name}` is smaller than its declared extent")]
    BufferTooSmall { name: String },

    #[error("shape is empty for output `{name}`")]
    EmptyOutput { name: String },

    #[error("device architecture `{0}` is not qualified for this kernel")]
    UnqualifiedArchitecture(String),
}

/// Error payloads carry dtype names rather than [`DType`](crate::DType) so
/// that the error type stays constructible when a spec names an unknown code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DTypeName(pub &'static str);

pub type Result<T> = std::result::Result<T, Error>;
