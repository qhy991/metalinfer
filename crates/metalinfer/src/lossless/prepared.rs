//! Pack resident Metal tensors without copying BF16 weights to host arrays.

use super::{GROUP, RAW};
use crate::{specs, DType, Error, KernelSpec, Launcher, Result, Tensor};

/// A frozen vector projection prepared from one or two row-major Metal
/// tensors. The resulting buffers are independent of the source weights.
pub struct PreparedBf16 {
    width: usize,
    outputs: usize,
    paired: bool,
    buffers: [Tensor; 4],
}

impl PreparedBf16 {
    /// The sources must have completed any earlier writes before preparation.
    /// Supply a second matrix for a fused SwiGLU projection.
    pub fn new(launcher: &Launcher, weight: &Tensor, up: Option<&Tensor>) -> Result<Self> {
        Ok(Self::prepare_many(launcher, &[(weight, up)])?.remove(0))
    }

    /// Pack several projections in input order. The two GPU phases share
    /// one synchronization each. Only the group descriptors cross to the CPU.
    /// Peak temporary storage is proportional to the number of groups.
    pub fn prepare_many(
        launcher: &Launcher,
        matrices: &[(&Tensor, Option<&Tensor>)],
    ) -> Result<Vec<Self>> {
        if matrices.is_empty() {
            return Ok(Vec::new());
        }
        let encoded = encode_many(launcher, matrices, false)?;
        let device = launcher.device().device();
        let mut results = Vec::with_capacity(matrices.len());
        let mut stream = launcher.device().stream();
        let mut has_raw = false;
        {
            let mut batch = launcher.batch(&mut stream);
            for (&(w, up), [payload, exponents, bases]) in matrices.iter().zip(encoded) {
                let (n, k) = (w.shape[0], w.shape[1]);
                let paired = up.is_some();
                let (ranks, count) = raw_ranks(device, &bases)?;
                let overflow = Tensor::allocate(device, &[count.max(1) * GROUP], DType::BF16)?;
                let desc = if count == 0 {
                    bases
                } else {
                    has_raw = true;
                    let (spec, grid, tg) = specs::lossless_bf16_compact(k, n, paired, count);
                    let desc = Tensor::allocate(device, &bases.shape, DType::U32)?;
                    let inputs = [w.clone(), up.unwrap_or(w).clone(), bases, ranks];
                    batch.launch(&spec, &inputs, &[desc.clone(), overflow.clone()], grid, tg)?;
                    desc
                };
                results.push(Self {
                    width: k,
                    outputs: n,
                    paired,
                    buffers: [payload, exponents, desc, overflow],
                });
            }
        }
        if has_raw {
            stream
                .run()
                .ok_or(Error::InvalidProjection("raw group command failed"))?;
        }
        Ok(results)
    }

    /// The first four bindings of the same kernel as `LosslessBf16::upload`.
    /// Append the BF16 activation matrix [rows, width] as the fifth input.
    pub fn buffers(&self) -> &[Tensor; 4] {
        &self.buffers
    }

    /// Move these bindings into an existing launch plan without cloning.
    pub fn into_buffers(self) -> [Tensor; 4] {
        self.buffers
    }

    pub fn nbytes(&self) -> usize {
        self.buffers
            .iter()
            .map(|t| t.elements() * t.dtype.size())
            .sum()
    }

    pub fn spec(&self, rows: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
        specs::lossless_bf16_gemv(rows, self.width, self.outputs, self.paired)
    }
}

/// One-pass projection for a model keeping its original BF16 matrices
/// resident. References to those Metal buffers stay alive in this object.
/// Do not modify either matrix while using the projection.
pub struct SharedBf16 {
    paired: bool,
    buffers: [Tensor; 5],
}

impl SharedBf16 {
    /// Prepare one frozen row-major projection or a SwiGLU gate and up pair.
    pub fn new(launcher: &Launcher, weight: &Tensor, up: Option<&Tensor>) -> Result<Self> {
        Ok(Self::prepare_many(launcher, &[(weight, up)])?.remove(0))
    }

    /// Encode all projections in one batch. Requires completed source writes.
    pub fn prepare_many(
        launcher: &Launcher,
        matrices: &[(&Tensor, Option<&Tensor>)],
    ) -> Result<Vec<Self>> {
        let encoded = encode_many(launcher, matrices, true)?;
        Ok(matrices
            .iter()
            .zip(encoded)
            .map(|(&(w, up), [payload, exponents, bases])| Self {
                paired: up.is_some(),
                buffers: [
                    payload,
                    exponents,
                    bases,
                    w.clone(),
                    up.unwrap_or(w).clone(),
                ],
            })
            .collect())
    }

    /// Append a BF16 activation matrix [rows, width] as the sixth input.
    pub fn buffers(&self) -> &[Tensor; 5] {
        &self.buffers
    }

    /// Additional bytes in the three packed planes, excluding source weights.
    pub fn nbytes(&self) -> usize {
        self.buffers[..3]
            .iter()
            .map(|t| t.elements() * t.dtype.size())
            .sum()
    }

    pub fn spec(&self, rows: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
        let w = &self.buffers[3];
        specs::lossless_bf16_shared_gemv(rows, w.shape[1], w.shape[0], self.paired)
    }
}

fn encode_many(
    launcher: &Launcher,
    matrices: &[(&Tensor, Option<&Tensor>)],
    share_weights: bool,
) -> Result<Vec<[Tensor; 3]>> {
    if matrices.is_empty() {
        return Ok(Vec::new());
    }
    let device = launcher.device().device();
    for &(w, up) in matrices {
        validate(device, w)?;
        if let Some(second) = up {
            validate(device, second)?;
            if w.shape != second.shape {
                return Err(Error::InvalidProjection("gate and up shapes differ"));
            }
            if w.elements() > i32::MAX as usize / 2 {
                return Err(Error::IndexOverflow {
                    name: "gate and up".into(),
                });
            }
        }
    }

    let mut encoded = Vec::with_capacity(matrices.len());
    let mut stream = launcher.device().stream();
    {
        let mut batch = launcher.batch(&mut stream);
        for &(w, up) in matrices {
            let groups = w.elements() / GROUP;
            let mut inputs = vec![w.clone()];
            if let Some(second) = up {
                inputs.push(second.clone());
            }
            let (spec, grid, tg) = if share_weights {
                specs::lossless_bf16_shared_pack(w.shape[1], w.shape[0], up.is_some())
            } else if up.is_some() {
                specs::lossless_bf16_pack_pair(w.shape[1], w.shape[0])
            } else {
                specs::lossless_bf16_pack(groups)
            };
            let alloc = |i: usize| {
                Tensor::allocate(
                    device,
                    &spec.output_shapes[i].shape,
                    spec.output_shapes[i].dtype,
                )
            };
            let outputs = [alloc(0)?, alloc(1)?, alloc(2)?];
            batch.launch(&spec, &inputs, &outputs, grid, tg)?;
            encoded.push(outputs);
        }
    }
    stream
        .run()
        .ok_or(Error::InvalidProjection("encoding command failed"))?;

    Ok(encoded)
}

fn validate(device: &metal::Device, w: &Tensor) -> Result<()> {
    let [n, k] = w.shape.as_slice() else {
        return Err(Error::InvalidProjection(
            "expected a two-dimensional matrix",
        ));
    };
    if w.dtype != DType::BF16
        || *n == 0
        || *k == 0
        || *k % GROUP != 0
        || w.strides != [*k as i64, 1]
    {
        return Err(Error::InvalidProjection(
            "expected contiguous BF16 rows of 128-element groups",
        ));
    }
    if *n > i32::MAX as usize / k {
        return Err(Error::IndexOverflow {
            name: "projection".into(),
        });
    }
    if w.buffer.length() < (n * k * DType::BF16.size()) as u64 {
        return Err(Error::BufferTooSmall {
            name: "projection".into(),
        });
    }
    if w.buffer.device().registry_id() != device.registry_id() {
        return Err(Error::InvalidProjection(
            "the weights and launcher must use the same device",
        ));
    }
    Ok(())
}

fn raw_ranks(device: &metal::Device, bases: &Tensor) -> Result<(Tensor, usize)> {
    let len = bases.elements();
    let ranks = Tensor::allocate(device, &[len], DType::U32)?;
    // SAFETY: These disjoint shared buffers were allocated here with len
    // u32 entries. Encoding completed before this scan. The rank buffer
    // stays private to this function until every entry has been written.
    let src = bases.buffer.contents().cast::<u32>();
    let dst = ranks.buffer.contents().cast::<u32>();
    if src.is_null() || dst.is_null() {
        return Err(Error::InvalidProjection("group descriptors must be shared"));
    }
    let src = unsafe { std::slice::from_raw_parts(src, len) };
    let dst = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    let mut rank = 0;
    for (&base, dest) in src.iter().zip(dst) {
        rank += u32::from(base == RAW);
        *dest = rank;
    }
    Ok((ranks, rank as usize))
}
