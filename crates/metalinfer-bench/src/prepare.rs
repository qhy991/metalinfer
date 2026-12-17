//! Raw BF16 preparation samples. tools/bench_native.py owns locking and publication.
use super::{read_i8, read_u16, read_u32, upload_bf16};
use metal::objc::rc::autoreleasepool;
use metalinfer::{Launcher, LosslessBf16, PreparedBf16, SharedBf16, Tensor};
use std::time::{Duration, Instant};

const K: usize = 1024;
const N: usize = 3584;
const PAIRS: usize = 4;
const REPEATS: usize = 3;
const BLOCKS: usize = 40;

fn weights(seed: usize) -> Vec<u16> {
    // Exponents normally fit in four bits. Stress uncompressed groups at
    // different positions for gate and up, including the first group.
    let mut state = seed as u32;
    (0..K * N)
        .map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if i % (128 * 97) == seed {
                0
            } else {
                (state as u16 & 0x807f) | ((114 + ((state >> 16) as u16 & 15)) << 7)
            }
        })
        .collect()
}

type Packed = Vec<[Tensor; 4]>;

fn compare(gpu: &Packed, cpu: &Packed) -> Result<usize, String> {
    if gpu.len() != PAIRS || cpu.len() != PAIRS {
        return Err("missing projection".into());
    }
    let mut bytes = 0;
    for (a, b) in gpu.iter().zip(cpu) {
        for (left, right) in a.iter().zip(b) {
            if left.dtype != right.dtype || left.shape != right.shape {
                return Err("packed shapes differ".into());
            }
            bytes += left.elements() * left.dtype.size();
        }
        let desc = read_u32(&a[2].buffer, a[2].elements());
        if desc != read_u32(&b[2].buffer, b[2].elements())
            || read_u16(&a[3].buffer, a[3].elements()) != read_u16(&b[3].buffer, b[3].elements())
        {
            return Err("raw group offsets or BF16 bits differ".into());
        }
        // A raw group's payload and exponent planes are unused.
        for (i, words) in [32, 16].into_iter().enumerate() {
            let left = read_u32(&a[i].buffer, a[i].elements());
            let right = read_u32(&b[i].buffer, b[i].elements());
            for (group, base) in desc.iter().enumerate() {
                let start = group * words;
                if *base < 256 && left[start..start + words] != right[start..start + words] {
                    return Err("compressed group differs".into());
                }
            }
        }
    }
    Ok(bytes)
}

fn check_shared(
    compact: &Packed,
    shared: &[SharedBf16],
    sources: &[(Tensor, Tensor)],
) -> Result<usize, String> {
    if shared.len() != PAIRS || compact.len() != PAIRS {
        return Err("missing shared projection".into());
    }
    for ((projection, b), (gate, up)) in shared.iter().zip(compact).zip(sources) {
        let a = projection.buffers();
        if a[3].buffer.contents() != gate.buffer.contents()
            || a[4].buffer.contents() != up.buffer.contents()
        {
            return Err("projection lost a source binding".into());
        }
        let indices = read_u32(&b[2].buffer, b[2].elements());
        let bases = read_i8(&a[2].buffer, a[2].elements());
        if bases.len() != indices.len()
            || indices
                .iter()
                .zip(bases)
                .any(|(&d, base)| d.min(255) != base as u8 as u32)
        {
            return Err("shared descriptors disagree with compact descriptors".into());
        }
        for i in 0..2 {
            if a[i].elements() != b[i].elements()
                || read_u32(&a[i].buffer, a[i].elements())
                    != read_u32(&b[i].buffer, b[i].elements())
            {
                return Err("packed bytes differ".into());
            }
        }
    }
    Ok(shared.iter().map(SharedBf16::nbytes).sum())
}

fn timed<T>(op: impl FnOnce() -> Result<T, String>) -> Result<f64, String> {
    autoreleasepool(|| {
        let start = Instant::now();
        let packed = op()?;
        let elapsed = start.elapsed();
        std::hint::black_box(&packed);
        Ok(elapsed.as_secs_f64() * 1e6)
    })
}

pub fn run(shared: bool) -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let host: Vec<_> = (0..PAIRS)
        .map(|i| (weights(i * 2), weights(i * 2 + 1)))
        .collect();
    let device: Vec<_> = host
        .iter()
        .map(|(a, b)| (upload_bf16(dev, a, &[N, K]), upload_bf16(dev, b, &[N, K])))
        .collect();
    let matrices: Vec<_> = device.iter().map(|(a, b)| (a, Some(b))).collect();
    let independent =
        || PreparedBf16::prepare_many(&launcher, &matrices).map_err(|e| e.to_string());
    let prepare = |gpu| -> Result<Packed, String> {
        if gpu {
            let projections = independent()?;
            Ok(projections
                .into_iter()
                .map(PreparedBf16::into_buffers)
                .collect())
        } else {
            host.iter()
                .map(|(a, b)| {
                    let pack = LosslessBf16::new(K, a, Some(b)).map_err(|e| e.to_string())?;
                    Ok(pack.upload(dev))
                })
                .collect()
        }
    };
    let from_sources = || SharedBf16::prepare_many(&launcher, &matrices).map_err(|e| e.to_string());
    let (bytes, reference_bytes) = autoreleasepool(|| {
        let compact = prepare(true)?;
        let bytes = compare(&compact, &prepare(false)?)?;
        let candidate = if shared {
            check_shared(&compact, &from_sources()?, &device)?
        } else {
            bytes
        };
        Ok::<_, String>((candidate, bytes))
    })?;
    let time = |candidate| match (shared, candidate) {
        (true, true) => timed(from_sources),
        (true, false) => timed(independent),
        (false, _) => timed(|| prepare(candidate)),
    };
    let warmup = Instant::now();
    let mut warmups = 0;
    while warmup.elapsed() < Duration::from_millis(500) || warmups < 3 {
        time(true)?;
        time(false)?;
        warmups += 1;
    }
    let mut arms = [Vec::with_capacity(BLOCKS), Vec::with_capacity(BLOCKS)];
    for block in 0..BLOCKS {
        for arm in [block % 2, 1 - block % 2] {
            let mut us = 0.0;
            for _ in 0..REPEATS {
                us += time(arm == 0)?;
            }
            arms[arm].push(serde_json::json!({"prepare": us / REPEATS as f64}));
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "device": dev.name(), "architecture": launcher.device().architecture().name,
            "shape": {"width": K, "outputs": N, "pairs": PAIRS, "dtype": "BF16",
                      "packed_nbytes": bytes, "reference_nbytes": reference_bytes, "raw_group_interval": 97},
            "inner_repeats": REPEATS, "warmups_per_arm": warmups, "blocks": BLOCKS, "arms": arms,
        })
    );
    Ok(())
}
