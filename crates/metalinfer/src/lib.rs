//! Apple Silicon GPU and ANE inference kernels with a raw Metal launcher.
//!
//! A kernel is an MSL source string plus a [`KernelSpec`] that says how to
//! launch it. [`Launcher`] owns the device, the command queue, and the
//! compiled libraries. The spec is the only engine facing type.
//!
//! The spec mirrors the `mx::fast::metal_kernel` contract that apxinf used to
//! launch these kernels. An apxinf kernel's spec can be carried over without
//! rewriting the MSL.

mod device;
mod dtype;
mod error;
mod launcher;
mod lossless;
mod spec;
mod tensor;

pub use device::{Architecture, Device, Stream};
pub use dtype::DType;
pub use error::{Error, Result};
pub use launcher::{BoundLaunch, ComputeBatch, Launch, Launcher, Tensor};
pub use lossless::{LosslessBf16, PreparedBf16, SharedBf16};
pub use spec::{ExactnessClass, KernelSpec, MlxKernelDescriptor, OutputSpec, TemplateArg};
pub use tensor::row_major_strides;

pub mod shapes;
pub mod specs;
pub mod wrapper;

#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "ane")]
pub mod ane;
