//! GPU lane kernels. See `kernels/gpu/` for the MSL sources and
//! `evidence/gpu/` for the measurement receipts.

/// The `kernels/gpu/` directory, resolved relative to the workspace root at
/// compile time. Kernel spec builders read sources from here.
pub const KERNEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/gpu");
