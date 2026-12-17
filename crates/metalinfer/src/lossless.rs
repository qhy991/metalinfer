//! Host preparation for the packed BF16 decode projection.

mod prepared;
pub use prepared::{PreparedBf16, SharedBf16};

use crate::{specs, DType, Error, KernelSpec, Result, Tensor};

const GROUP: usize = 128;
const RAW: u32 = 256;

/// Lossless storage for one frozen BF16 projection or interleaved SwiGLU
/// gate and up matrices. Packing and upload are one-time costs.
pub struct LosslessBf16 {
    width: usize,
    outputs: usize,
    paired: bool,
    payload: Vec<u32>,
    exponent: Vec<u32>,
    descriptors: Vec<u32>,
    overflow: Vec<u16>,
}

impl LosslessBf16 {
    /// Pass row-major BF16 bit patterns. Both matrices have the same
    /// dimensions [outputs, width]. Width must be divisible by 128.
    pub fn new(width: usize, weight: &[u16], up: Option<&[u16]>) -> Result<Self> {
        if width == 0 || width % GROUP != 0 || weight.is_empty() || weight.len() % width != 0 {
            return Err(Error::InvalidProjection(
                "expected nonempty rows of 128-element groups",
            ));
        }
        if up.is_some_and(|other| other.len() != weight.len()) {
            return Err(Error::InvalidProjection("gate and up shapes differ"));
        }
        let paired = up.is_some();
        let count = weight
            .len()
            .checked_mul(if paired { 2 } else { 1 })
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| Error::IndexOverflow {
                name: "projection".into(),
            })?;
        let mut pack = Self {
            width,
            outputs: weight.len() / width,
            paired,
            payload: Vec::with_capacity(count / 4),
            exponent: Vec::with_capacity(count / 8),
            descriptors: Vec::with_capacity(count / GROUP),
            overflow: vec![],
        };
        for i in (0..weight.len()).step_by(width) {
            pack.push_row(&weight[i..i + width]);
            if let Some(other) = up {
                pack.push_row(&other[i..i + width]);
            }
        }
        if pack.overflow.is_empty() {
            pack.overflow.resize(GROUP, 0);
        }
        Ok(pack)
    }

    fn push_row(&mut self, row: &[u16]) {
        for group in row.chunks_exact(GROUP) {
            let (lo, hi) = group.iter().fold((255, 0), |(lo, hi), &v| {
                let e = (v >> 7) & 255;
                (lo.min(e), hi.max(e))
            });
            if hi - lo > 15 {
                self.descriptors
                    .push(RAW + (self.overflow.len() / GROUP) as u32);
                self.overflow.extend_from_slice(group);
                self.payload.extend([0; GROUP / 4]);
                self.exponent.extend([0; GROUP / 8]);
                continue;
            }
            self.descriptors.push(lo as u32);
            for packet in group.chunks_exact(8) {
                let mut bytes = [0u8; 8];
                let mut deltas = 0;
                for (i, &v) in packet.iter().enumerate() {
                    bytes[i] = ((v & 127) | ((v >> 8) & 128)) as u8;
                    deltas |= ((((v >> 7) & 255) - lo) as u32) << (4 * i);
                }
                self.payload
                    .push(u32::from_le_bytes(bytes[..4].try_into().unwrap()));
                self.payload
                    .push(u32::from_le_bytes(bytes[4..].try_into().unwrap()));
                self.exponent.push(deltas);
            }
        }
    }

    /// Device bytes excluding activations. Groups with wide exponent
    /// ranges are stored in full and can make this larger than the input.
    pub fn nbytes(&self) -> usize {
        (self.payload.len() + self.exponent.len() + self.descriptors.len()) * 4
            + self.overflow.len() * 2
    }

    /// Reuse the resulting four buffers for each call. Append the BF16
    /// input [rows, width] as the fifth binding of the returned spec.
    pub fn upload(&self, device: &metal::Device) -> [Tensor; 4] {
        fn tensor<T>(device: &metal::Device, data: &[T], dtype: DType) -> Tensor {
            let buffer = device.new_buffer_with_data(
                data.as_ptr().cast(),
                std::mem::size_of_val(data) as u64,
                metal::MTLResourceOptions::StorageModeShared,
            );
            Tensor::new(buffer, &[data.len()], dtype)
        }
        [
            tensor(device, &self.payload, DType::U32),
            tensor(device, &self.exponent, DType::U32),
            tensor(device, &self.descriptors, DType::U32),
            tensor(device, &self.overflow, DType::BF16),
        ]
    }

    pub fn spec(&self, rows: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
        specs::lossless_bf16_gemv(rows, self.width, self.outputs, self.paired)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_every_bit_pattern_and_interleaving() {
        let weight: Vec<_> = (0..=u16::MAX).collect();
        let mut other = weight.clone();
        for (i, row) in other.chunks_exact_mut(GROUP).enumerate() {
            if i % 2 == 0 {
                row[7] ^= 0x7800;
            } else {
                for (j, x) in row.iter_mut().enumerate() {
                    *x ^= ((j as u16) & 15) << 7;
                }
            }
        }
        let pack = LosslessBf16::new(GROUP, &weight, Some(&other)).unwrap();
        for (i, &descriptor) in pack.descriptors.iter().enumerate() {
            let row = if i % 2 == 0 { &weight } else { &other };
            for j in 0..GROUP {
                let k = i * GROUP + j;
                let bits = if descriptor >= RAW {
                    pack.overflow[(descriptor - RAW) as usize * GROUP + j]
                } else {
                    let byte = (pack.payload[k / 4] >> (8 * (k % 4))) & 255;
                    let offset = (pack.exponent[k / 8] >> (4 * (k % 8))) & 15;
                    (((byte & 128) << 8) | ((descriptor + offset) << 7) | (byte & 127)) as u16
                };
                assert_eq!(bits, row[i / 2 * GROUP + j]);
            }
        }
        assert!(LosslessBf16::new(0, &weight, None).is_err());
        assert!(LosslessBf16::new(128, &weight, Some(&other[1..])).is_err());
    }
}
