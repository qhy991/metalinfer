//! ANE lane kernels: the GPU to Neural Engine tile exchange. See
//! `kernels/ane/` for the MSL sources and `evidence/ane/` for receipts.

/// The `kernels/ane/` directory, resolved relative to the workspace root at
/// compile time.
pub const KERNEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/ane");
