use crate::{DType, Error, Result};

/// One bound buffer with its shape, dtype and strides.
///
/// The launcher issues bindings in this order: data, shape, strides, ndim for
/// each input, then one data binding per output. [`Tensor`] is the data
/// binding. Shape and stride arrays are derived from it.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub buffer: metal::Buffer,
    pub shape: Vec<usize>,
    pub strides: Vec<i64>,
    pub dtype: DType,
}

impl Tensor {
    pub fn new(buffer: metal::Buffer, shape: &[usize], dtype: DType) -> Self {
        let strides = row_major_strides(shape);
        Self {
            buffer,
            shape: shape.to_vec(),
            strides,
            dtype,
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn validate_index_extent(&self, name: &str) -> Result<()> {
        let extent: usize = self.shape.iter().product();
        if extent > i32::MAX as usize {
            return Err(Error::IndexOverflow {
                name: name.to_string(),
            });
        }
        Ok(())
    }

    /// Allocate a zeroed output buffer of `shape` and `dtype`.
    pub fn allocate(device: &metal::Device, shape: &[usize], dtype: DType) -> Result<Self> {
        if shape.is_empty() {
            return Err(Error::EmptyOutput {
                name: "output".to_string(),
            });
        }
        let bytes = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|n| n.checked_mul(dtype.size()))
            .ok_or_else(|| Error::IndexOverflow {
                name: "output".to_string(),
            })?;
        let buffer = device.new_buffer(bytes as u64, metal::MTLResourceOptions::StorageModeShared);
        Ok(Self::new(buffer, shape, dtype))
    }
}

/// Row major strides of a shape, in elements.
pub fn row_major_strides(shape: &[usize]) -> Vec<i64> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1i64;
    for &d in shape.iter().rev() {
        strides.push(stride);
        stride *= d as i64;
    }
    strides.reverse();
    strides
}
