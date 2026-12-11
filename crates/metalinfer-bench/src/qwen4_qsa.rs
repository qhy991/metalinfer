//! Qwen4 sparse-attention gates.
//!
//! Each gate launches a kernel on real Qwen4 head geometry and compares the
//! output with a host reference that mirrors the kernel's own arithmetic.
//! Outputs the kernel computes without a reduction are compared bit-exactly;
//! reduced outputs are compared against a stated tolerance.
//!
//! The key, block and row counts are smaller than the engine's where the body
//! permits it; each constant below says why its shape is valid.

use metalinfer::shapes::qwen4;
use metalinfer::specs::qwen4_qsa as qsa;
use metalinfer::{DType, Launcher, Tensor};

use crate::GateRow;

/// `(gate name, run)` rows this family registers with `metalinfer-bench gate`.
pub const GATES: &[GateRow] = &[
    ("qsa_prep_qk", gate_prep_qk),
    ("qsa_prep_qk_yarn", gate_prep_qk_yarn),
    ("qsa_decode_index_score", gate_decode_index_score),
    ("qsa_decode_select_mask", gate_decode_select_mask),
    ("qsa_dense_sdpa_gate", gate_dense_sdpa_gate),
    ("qsa_masked_sdpa_gate", gate_masked_sdpa_gate),
    ("qsa_indexer_scores", gate_indexer_scores),
];

const D: usize = qwen4::HEAD_DIM;
const QH: usize = qwen4::ATTN_HEADS;
const KH: usize = qwen4::KV_HEADS;
const GQA: usize = qsa::GQA;
const ROT: usize = qsa::ROTARY_DIM;
const IDIM: usize = qwen4::INDEXER_HEAD_DIM;
const RATIO: usize = qwen4::INDEXER_COMPRESS_RATIO;
const EPS: f32 = 1e-6;

/// Rows of one `qsa_prep_qk` launch.
const PREP_ROWS: usize = 2;
/// Blocks of the index-score gate. Half the engine's prewarm bank, which still
/// fills every one of the 128 threadgroups the dispatch creates.
const SCORE_BLOCKS: usize = 512;
/// Blocks of the select-mask gate: one key per thread.
const SELECT_BLOCKS: usize = 1024;
const SELECT_TOPK: usize = 8;
const SELECT_TAIL: usize = 3;
/// Keys of the SDPA gates. The masked body computes
/// `count = (N - block + BLOCKS - 1) / BLOCKS` and walks `block + t * BLOCKS`,
/// which holds for any `N >= 1`; the engine's own 1024-key floor is a plan
/// choice of `attn_fused.row_plan`, not a property of the body.
const SDPA_KEYS: usize = 384;
const SDPA_SCALE: f32 = 0.0625;
/// Query rows and pooled keys of the indexer gate.
const INDEXER_ROWS: usize = 4;
const INDEXER_KEYS: usize = 40;

// ---- host arithmetic --------------------------------------------------------

/// Round-to-nearest-even narrowing to BF16, returned widened.
fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    let mut b = bits >> 16;
    let rem = bits & 0xFFFF;
    if rem > 0x8000 || (rem == 0x8000 && (b & 1) == 1) {
        b += 1;
    }
    f32::from_bits(b << 16)
}

/// Spacing of the BF16 grid at `x`.
fn bf16_ulp(x: f32) -> f32 {
    let low = x.to_bits() & 0xFFFF_0000;
    f32::from_bits(low + 0x0001_0000) - f32::from_bits(low)
}

/// Metal's `simd_sum` over 32 lanes: an xor butterfly, halves first.
fn simd_sum32(mut v: [f32; 32]) -> f32 {
    for stride in [16usize, 8, 4, 2, 1] {
        for i in 0..stride {
            v[i] += v[i + stride];
        }
    }
    v[0]
}

/// Worst error over one output tensor, in BF16 ULPs and in relative terms.
///
/// An f32 output carries no BF16 grid, so `observe_f32` tracks relative error
/// and leaves `worst_ulps` at zero.
struct Error {
    name: &'static str,
    worst_ulps: f32,
    worst_rel: f32,
    worst_index: usize,
    count: usize,
}

impl Error {
    fn new(name: &'static str, count: usize) -> Self {
        Self {
            name,
            worst_ulps: 0.0,
            worst_rel: 0.0,
            worst_index: 0,
            count,
        }
    }

    /// Record one BF16 output against an f32 reference. The grid step is taken
    /// at `max(|expected|, 1)` so a value that crosses zero cannot report an
    /// unbounded ULP count.
    fn observe_bf16(&mut self, index: usize, observed: f32, expected: f32) {
        let ulps = (observed - expected).abs() / bf16_ulp(expected.abs().max(1.0));
        if ulps > self.worst_ulps {
            self.worst_ulps = ulps;
            self.worst_index = index;
        }
        self.worst_rel = self
            .worst_rel
            .max((observed - expected).abs() / expected.abs().max(1.0));
    }

    /// Record one f32 output against an f32 reference.
    fn observe_f32(&mut self, index: usize, observed: f32, expected: f32) {
        let rel = (observed - expected).abs() / expected.abs().max(1.0);
        if rel > self.worst_rel {
            self.worst_rel = rel;
            self.worst_index = index;
        }
    }

    fn check(&self, max_ulps: f32, max_rel: f32, what: &str) -> Result<(), String> {
        if self.worst_ulps <= max_ulps && self.worst_rel <= max_rel {
            return Ok(());
        }
        Err(format!(
            "GATE FAIL {}, {what} over {} elements: worst {:.3} BF16 ULP (limit {max_ulps}) \
             at index {}, worst relative {:.3e} (limit {max_rel:.3e})",
            self.name, self.count, self.worst_ulps, self.worst_index, self.worst_rel
        ))
    }

    /// Check an f32 output, which has no BF16 ULP grid to check against.
    fn check_f32(&self, max_rel: f32, what: &str) -> Result<(), String> {
        self.check(0.0, max_rel, what)
    }

    fn report(&self) -> String {
        if self.worst_ulps > 0.0 {
            format!(
                "{} elements, worst {:.3} BF16 ULP at index {}, worst relative {:.3e}",
                self.count, self.worst_ulps, self.worst_index, self.worst_rel
            )
        } else {
            format!(
                "{} elements, worst relative {:.3e} at index {}",
                self.count, self.worst_rel, self.worst_index
            )
        }
    }
}

/// Deterministic fixture in `[-1, 1)`, so every run sees the same values.
fn ramp(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
            ((h >> 8) as f32 / 8_388_608.0) - 1.0
        })
        .collect()
}

fn from_bf16(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| crate::bf16_to_f32(b)).collect()
}

// ---- local uploads ----------------------------------------------------------

fn upload_bool(device: &metal::Device, data: &[u8], shape: &[usize]) -> Tensor {
    let buffer = device.new_buffer_with_data(
        data.as_ptr().cast(),
        data.len() as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    Tensor::new(buffer, shape, DType::Bool)
}

fn read_u8(buffer: &metal::Buffer, n: usize) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const u8, n) }.to_vec()
}

// ---- qsa_prep_qk ------------------------------------------------------------

/// One head of one row: the RMS norm then the half-split MRoPE the body applies.
///
/// `x` is the head's `head_dim` projected values, `w` the norm scale, and `pos`
/// the position each of the `rotary_dim / 2` frequencies selects for this row.
fn prep_head(x: &[f32], w: &[f32], pos: &[f32], inv_freq: &[f32], rope_scale: f32) -> Vec<f32> {
    // 64 threads of four squares each, then simd_sum per simdgroup and across.
    let mut per_thread = [0f32; 64];
    for (lid, slot) in per_thread.iter_mut().enumerate() {
        let x = &x[lid * 4..lid * 4 + 4];
        *slot = x.iter().map(|v| v * v).sum();
    }
    let mut per_group = [0f32; 32];
    for (group, slot) in per_group.iter_mut().enumerate().take(2) {
        let mut lanes = [0f32; 32];
        lanes.copy_from_slice(&per_thread[group * 32..(group + 1) * 32]);
        *slot = simd_sum32(lanes);
    }
    let acc = simd_sum32(per_group);
    let inv = 1.0 / (acc / D as f32 + EPS).sqrt();

    let mut normed = vec![0f32; D];
    for i in 0..D {
        normed[i] = round_bf16(w[i] * (x[i] * inv));
    }

    let half = ROT / 2;
    let mut out = normed.clone();
    for d in 0..half {
        let angle = pos[d] * inv_freq[d];
        let pair = d + half;
        if rope_scale != 1.0 {
            // T-rounded cos/sin times the attention scaling, then T arithmetic.
            // `contract(off)` keeps each product a separate rounded value, so
            // the sum rounds once more.
            let c = round_bf16(angle.cos() * rope_scale);
            let s = round_bf16(angle.sin() * rope_scale);
            let xv = normed[d];
            let xp = normed[pair];
            out[d] = round_bf16(round_bf16(xv * c) + round_bf16(-xp * s));
            out[pair] = round_bf16(round_bf16(xp * c) + round_bf16(xv * s));
        } else {
            let c = angle.cos();
            let s = angle.sin();
            out[d] = round_bf16(normed[d] * c - normed[pair] * s);
            out[pair] = round_bf16(normed[pair] * c + normed[d] * s);
        }
    }
    out
}

fn gate_prep_qk_inner(name: &'static str, rope_scale: f32) -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let q_data = crate::bf16_bytes(&ramp(PREP_ROWS * QH * 2 * D, 11));
    let k_data = crate::bf16_bytes(&ramp(PREP_ROWS * KH * D, 23));
    let q_scale: Vec<f32> = (0..D).map(|i| 1.0 + 0.01 * (i as f32)).collect();
    let k_scale: Vec<f32> = (0..D).map(|i| 0.9 + 0.02 * (i as f32)).collect();
    let inv_freq: Vec<f32> = (0..ROT / 2)
        .map(|i| 1.0 / 10_000_000f32.powf(2.0 * i as f32 / ROT as f32))
        .collect();
    let selector: Vec<i32> = (0..ROT / 2).map(|i| (i % 3) as i32).collect();
    let positions: Vec<i32> = vec![3, 4, 5, 6, 7, 8];

    for pos_ndim in [2usize, 3] {
        let (spec, grid, tg) = qsa::qsa_prep_qk(DType::BF16, PREP_ROWS, QH, KH, D, ROT, pos_ndim);
        let pos_shape = if pos_ndim == 3 {
            vec![3, PREP_ROWS]
        } else {
            vec![1, PREP_ROWS]
        };
        let inputs = [
            crate::upload_bf16(dev, &q_data, &[PREP_ROWS, QH * 2 * D]),
            crate::upload_bf16(dev, &k_data, &[PREP_ROWS, KH * D]),
            crate::upload_f32(dev, &q_scale, &[D]),
            crate::upload_f32(dev, &k_scale, &[D]),
            crate::upload_f32(dev, &[EPS], &[1]),
            crate::upload_i32(dev, &positions, &pos_shape),
            crate::upload_f32(dev, &inv_freq, &[ROT / 2]),
            crate::upload_i32(dev, &selector, &[ROT / 2]),
            crate::upload_f32(dev, &[rope_scale], &[1]),
        ];
        let queries = Tensor::allocate(dev, &[1, QH, PREP_ROWS, D], DType::BF16)
            .map_err(|e| e.to_string())?;
        let keys =
            Tensor::allocate(dev, &[1, KH, PREP_ROWS, D], DType::BF16).map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(
                &mut stream,
                &spec,
                &inputs,
                &[queries.clone(), keys.clone()],
                grid,
                tg,
            )
            .map_err(|e| e.to_string())?;
        stream.run();

        let got_q = from_bf16(&crate::read_u16(&queries.buffer, QH * PREP_ROWS * D));
        let got_k = from_bf16(&crate::read_u16(&keys.buffer, KH * PREP_ROWS * D));
        let qf = from_bf16(&q_data);
        let kf = from_bf16(&k_data);

        let mut err = Error::new(name, QH * PREP_ROWS * D + KH * PREP_ROWS * D);
        let mut mismatches = 0usize;
        for head in 0..QH + KH {
            for row in 0..PREP_ROWS {
                let is_q = head < QH;
                let x: Vec<f32> = if is_q {
                    let at = row * (QH * 2 * D) + head * 2 * D;
                    qf[at..at + D].to_vec()
                } else {
                    let at = row * (KH * D) + (head - QH) * D;
                    kf[at..at + D].to_vec()
                };
                let w = if is_q { &q_scale } else { &k_scale };
                let row_indices: Vec<f32> = (0..ROT / 2)
                    .map(|freq| {
                        let axis = if pos_ndim == 3 { selector[freq] as usize } else { 0 };
                        positions[axis * PREP_ROWS + row] as f32
                    })
                    .collect();
                let expected = prep_head(&x, w, &row_indices, &inv_freq, rope_scale);
                for (d, &want) in expected.iter().enumerate() {
                    let index = if is_q {
                        head * PREP_ROWS * D + row * D + d
                    } else {
                        (head - QH) * PREP_ROWS * D + row * D + d
                    };
                    let observed = if is_q { got_q[index] } else { got_k[index] };
                    err.observe_bf16(index, observed, want);
                    if observed != want {
                        mismatches += 1;
                    }
                }
            }
        }

        // The body rounds the norm output and the rotation to BF16; the only
        // slack is the GPU's fast cos/sin and its rsqrt, so one BF16 ULP.
        err.check(1.0, 0.03, "outputs")?;
        println!(
            "GATE PASS {name} pos_ndim={pos_ndim} rope_scale={rope_scale}, {} of {} elements \
             bit exact, {}",
            err.count - mismatches,
            err.count,
            err.report()
        );
    }
    Ok(())
}

fn gate_prep_qk() -> Result<(), String> {
    gate_prep_qk_inner("qsa_prep_qk", 1.0)
}

fn gate_prep_qk_yarn() -> Result<(), String> {
    gate_prep_qk_inner("qsa_prep_qk_yarn", 1.15)
}

// ---- qsa_decode_index_score -------------------------------------------------

fn gate_decode_index_score() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let qk = from_bf16(&crate::bf16_bytes(&ramp(4 * IDIM, 31)));
    let q_scale: Vec<f32> = (0..IDIM).map(|i| 1.0 + 0.005 * i as f32).collect();
    let inv_freq: Vec<f32> = (0..ROT / 2)
        .map(|i| 1.0 / 10_000_000f32.powf(2.0 * i as f32 / ROT as f32))
        .collect();
    let selector: Vec<i32> = (0..ROT / 2).map(|i| (i % 3) as i32).collect();
    let divisor = (IDIM as f32).sqrt();
    // Keys grow with the block index so the scores are well separated and the
    // order the gate checks cannot flip on a last-bit difference.
    let mut pooled = vec![0f32; SCORE_BLOCKS * IDIM];
    for b in 0..SCORE_BLOCKS {
        let gain = 0.25 + b as f32 * 0.02;
        for d in 0..IDIM {
            pooled[b * IDIM + d] = ramp(IDIM, 47)[d] * gain;
        }
    }
    let pooled_bits = crate::bf16_bytes(&pooled);
    let pooled_f = from_bf16(&pooled_bits);

    for pos_ndim in [2usize, 3] {
        let pos_id: Vec<i32> = if pos_ndim == 3 { vec![9, 10, 11] } else { vec![9] };
        let (spec, grid, tg) = qsa::qsa_decode_index_score(SCORE_BLOCKS, pos_ndim);
        let inputs = [
            crate::upload_bf16(dev, &crate::bf16_bytes(&qk), &[4 * IDIM]),
            crate::upload_f32(dev, &q_scale, &[IDIM]),
            crate::upload_f32(dev, &[EPS], &[1]),
            crate::upload_i32(dev, &pos_id, &[pos_ndim]),
            crate::upload_f32(dev, &inv_freq, &[ROT / 2]),
            crate::upload_i32(dev, &selector, &[ROT / 2]),
            crate::upload_f32(dev, &[1.0], &[1]),
            crate::upload_bf16(dev, &pooled_bits, &[SCORE_BLOCKS, IDIM]),
            crate::upload_f32(dev, &[divisor], &[1]),
        ];
        let order = Tensor::allocate(dev, &[SCORE_BLOCKS], DType::U32).map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, std::slice::from_ref(&order), grid, tg)
            .map_err(|e| e.to_string())?;
        stream.run();
        let got = crate::read_u32(&order.buffer, SCORE_BLOCKS);

        // Host reference: one simdgroup per query head, four reads per lane.
        let mut q_rot = vec![vec![0f32; IDIM]; 4];
        for h in 0..4 {
            let x = &qk[h * IDIM..(h + 1) * IDIM];
            let mut lanes = [0f32; 32];
            for lane in 0..32 {
                let mut acc = 0f32;
                for i in 0..4 {
                    let v = x[lane * 4 + i];
                    acc += v * v;
                }
                lanes[lane] = acc;
            }
            let inv = 1.0 / (simd_sum32(lanes) / IDIM as f32 + EPS).sqrt();
            let mut normed = vec![0f32; IDIM];
            for i in 0..IDIM {
                normed[i] = round_bf16(q_scale[i] * (x[i] * inv));
            }
            for lane in 0..32 {
                let axis = if pos_ndim == 3 { selector[lane] as usize } else { 0 };
                let angle = pos_id[axis] as f32 * inv_freq[lane];
                let c = angle.cos();
                let s = angle.sin();
                let xv = normed[lane];
                let xp = normed[lane + 32];
                q_rot[h][lane] = round_bf16(xv * c - xp * s);
                q_rot[h][lane + 32] = round_bf16(xp * c + xv * s);
            }
            q_rot[h][64..IDIM].copy_from_slice(&normed[64..IDIM]);
        }

        let mut err = Error::new("qsa_decode_index_score", SCORE_BLOCKS);
        let mut order_mismatch = 0usize;
        let mut host_scores = vec![0f32; SCORE_BLOCKS];
        for b in 0..SCORE_BLOCKS {
            let mut total = 0f32;
            for rotated in &q_rot {
                let mut lanes = [0f32; 32];
                for (lane, slot) in lanes.iter_mut().enumerate() {
                    let k0 = lane * 4;
                    let kv = &pooled_f[b * IDIM + k0..b * IDIM + k0 + 4];
                    *slot = rotated[k0] * kv[0]
                        + rotated[k0 + 1] * kv[1]
                        + rotated[k0 + 2] * kv[2]
                        + rotated[k0 + 3] * kv[3];
                }
                total += simd_sum32(lanes).max(0.0);
            }
            let expected = total / divisor;
            host_scores[b] = expected;
            let observed = f32::from_bits(got[b]);
            err.observe_f32(b, observed, expected);
            if got[b] != expected.to_bits() {
                order_mismatch += 1;
            }
        }
        // FP32 accumulation over 128 products in a different order, plus the
        // GPU's fast cos/sin: the score can move, so the check is on the value.
        err.check_f32(1e-4, "order keys")?;

        // The keys must rank the blocks the way the host scores do, because the
        // select mask reads only the order.
        let mut by_kernel: Vec<usize> = (0..SCORE_BLOCKS).collect();
        by_kernel.sort_by(|&a, &b| got[b].cmp(&got[a]).then(a.cmp(&b)));
        let mut by_host: Vec<usize> = (0..SCORE_BLOCKS).collect();
        by_host.sort_by(|&a, &b| host_scores[b].total_cmp(&host_scores[a]));
        let rank_mismatch = by_kernel
            .iter()
            .zip(&by_host)
            .filter(|(a, b)| a != b)
            .count();
        if rank_mismatch != 0 {
            return Err(format!(
                "GATE FAIL qsa_decode_index_score pos_ndim={pos_ndim}, {rank_mismatch} of \
                 {SCORE_BLOCKS} blocks rank differently from the host scores"
            ));
        }
        println!(
            "GATE PASS qsa_decode_index_score pos_ndim={pos_ndim}, {order_mismatch} of \
             {SCORE_BLOCKS} order keys bit exact, ranking matches the host, {}",
            err.report()
        );
    }
    Ok(())
}

// ---- qsa_decode_select_mask -------------------------------------------------

fn gate_decode_select_mask() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    // Three banks. "distinct" has no repeated key. "ties" repeats its largest
    // key exactly as often as the top-K takes, so the kernel still takes its
    // no-tie path. "straddle" has three keys above a value with eleven
    // copies, so five of the eleven are selected and the kernel ranks the
    // ties.
    let mut banks: Vec<(&str, Vec<u32>)> = Vec::new();
    banks.push((
        "distinct",
        (0..SELECT_BLOCKS)
            .map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 9) ^ (i as u32))
            .collect(),
    ));
    let mut ties: Vec<u32> = (0..SELECT_BLOCKS).map(|i| (i % 97) as u32 * 4099).collect();
    for i in (0..SELECT_BLOCKS).step_by(5) {
        ties[i] = 4099 * 40;
    }
    banks.push(("ties", ties.clone()));

    let mut straddle = ties;
    for i in (0..SELECT_BLOCKS).filter(|&i| i % 97 == 96) {
        straddle[i] = 4099 * 40;
    }
    for i in [195, 680, 775] {
        straddle[i] = 4099 * 95;
    }
    for i in [7, 300, 1001] {
        straddle[i] = 4099 * 97;
    }
    banks.push(("straddle", straddle));

    for (label, keys) in banks {
        let spec = qsa::qsa_decode_select_mask(SELECT_BLOCKS, SELECT_TOPK, RATIO, SELECT_TAIL);
        let inputs = [
            crate::upload_u32(dev, &keys, &[SELECT_BLOCKS]),
            crate::upload_i32(dev, &[SELECT_TAIL as i32], &[1]),
        ];
        let mask_len = SELECT_BLOCKS * RATIO + SELECT_TAIL;
        let mask = Tensor::allocate(dev, &[1, 1, 1, mask_len], DType::Bool)
            .map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(
                &mut stream,
                &spec,
                &inputs,
                std::slice::from_ref(&mask),
                [qsa::SELECT_THREADS, 1, 1],
                [qsa::SELECT_THREADS, 1, 1],
            )
            .map_err(|e| e.to_string())?;
        stream.run();
        let got = read_u8(&mask.buffer, mask_len);

        // Host reference: the last K of a stable ascending sort by key.
        let mut order: Vec<usize> = (0..SELECT_BLOCKS).collect();
        order.sort_by(|&a, &b| keys[a].cmp(&keys[b]).then(a.cmp(&b)));
        let mut expected = vec![0u8; mask_len];
        for &b in &order[SELECT_BLOCKS - SELECT_TOPK..] {
            for r in 0..RATIO {
                expected[b * RATIO + r] = 1;
            }
        }
        for t in 0..SELECT_TAIL {
            expected[SELECT_BLOCKS * RATIO + t] = 1;
        }

        let mismatches = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
        if mismatches != 0 {
            let at = got
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!(
                "GATE FAIL qsa_decode_select_mask ({label}), {mismatches} of {mask_len} mask bytes \
                 differ, first at {at}: got {} expected {}",
                got[at], expected[at]
            ));
        }
        println!(
            "GATE PASS qsa_decode_select_mask ({label}), {mask_len} mask bytes bit exact, \
             {SELECT_TOPK} of {SELECT_BLOCKS} blocks selected, tail {SELECT_TAIL}"
        );
    }
    Ok(())
}

// ---- two-pass SDPA ----------------------------------------------------------

/// The exact BF16 sigmoid `qwen4_qsa_sdpa_gate.h` computes.
fn exact_sigmoid_bf16(x: f32) -> f32 {
    let ax = x.abs();
    let e = round_bf16(ax.exp());
    let y = round_bf16(1.0 / (1.0 + e));
    if x < 0.0 {
        y
    } else {
        round_bf16(1.0 - y)
    }
}

/// Pass 1 of one head: `blocks` partitions, key `i` in partition `i % blocks`.
fn sdpa_pass1_head(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    kv: usize,
    selected: Option<&[bool]>,
    blocks: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let pt = D / 32;
    let mut q_scaled = vec![0f32; D];
    for e in 0..D {
        q_scaled[e] = SDPA_SCALE * q[e];
    }
    let mut partials = vec![0f32; blocks * D];
    let mut sums = vec![0f32; blocks];
    let mut maxs = vec![0f32; blocks];
    for block in 0..blocks {
        let mut max_score = f32::MIN;
        let mut sum_exp = 0f32;
        let mut o = vec![0f32; D];
        let mut key = block;
        while key < SDPA_KEYS {
            if selected.is_none_or(|m| m[key]) {
                let mut lanes = [0f32; 32];
                for lane in 0..32 {
                    let at = kv * SDPA_KEYS * D + key * D + lane * pt;
                    let mut acc = 0f32;
                    for e in 0..pt {
                        acc += q_scaled[lane * pt + e] * keys[at + e];
                    }
                    lanes[lane] = acc;
                }
                let score = simd_sum32(lanes);
                let new_max = max_score.max(score);
                let factor = (max_score - new_max).exp();
                let exp_score = (score - new_max).exp();
                max_score = new_max;
                sum_exp = sum_exp * factor + exp_score;
                let vat = kv * SDPA_KEYS * D + key * D;
                for e in 0..D {
                    o[e] = o[e] * factor + exp_score * values[vat + e];
                }
            }
            key += blocks;
        }
        for e in 0..D {
            partials[block * D + e] = round_bf16(o[e]);
        }
        sums[block] = sum_exp;
        maxs[block] = max_score;
    }
    (partials, sums, maxs)
}

/// Pass 2 of one head: merge the partitions, divide, multiply by the gate.
fn sdpa_pass2_head(
    partials: &[f32],
    sums: &[f32],
    maxs: &[f32],
    gate: &[f32],
    blocks: usize,
) -> Vec<f32> {
    let mut max_score = f32::MIN;
    for &m in maxs {
        max_score = max_score.max(m);
    }
    let mut sum_exp = 0f32;
    for b in 0..blocks {
        sum_exp += (maxs[b] - max_score).exp() * sums[b];
    }
    let mut out = vec![0f32; D];
    for c in 0..D {
        let mut acc = 0f32;
        for b in 0..blocks {
            acc += (maxs[b] - max_score).exp() * partials[b * D + c];
        }
        let merged = if sum_exp == 0.0 { acc } else { acc / sum_exp };
        out[c] = round_bf16(round_bf16(merged) * exact_sigmoid_bf16(gate[c]));
    }
    out
}

fn gate_sdpa(
    name: &'static str,
    masked: bool,
    blocks: usize,
    gate: &[f32],
    gate_bits: &[u16],
) -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let keys = SDPA_KEYS;

    let q = from_bf16(&crate::bf16_bytes(&ramp(QH * D, 61)));
    let k = from_bf16(&crate::bf16_bytes(&ramp(KH * keys * D, 71)));
    let v = from_bf16(&crate::bf16_bytes(&ramp(KH * keys * D, 83)));
    let mask_bytes: Vec<u8> = (0..keys).map(|i| u8::from((i * 7) % 3 != 0)).collect();

    // Both pass-1 bodies write `head * BLOCKS * D + block * D + channel` at one
    // row, so one reader serves both.
    let partials_len = QH * blocks * D;
    let (p1, grid, tg, inputs) = if masked {
        let (spec, grid, tg) = qsa::qsa_masked_sdpa_pass1(DType::BF16, D, D, QH, KH, blocks);
        let inputs = vec![
            crate::upload_bf16(dev, &crate::bf16_bytes(&q), &[1, QH, 1, D]),
            crate::upload_bf16(dev, &crate::bf16_bytes(&k), &[1, KH, keys, D]),
            crate::upload_bf16(dev, &crate::bf16_bytes(&v), &[1, KH, keys, D]),
            upload_bool(dev, &mask_bytes, &[1, 1, 1, keys]),
            crate::upload_f32(dev, &[SDPA_SCALE], &[1]),
        ];
        (spec, grid, tg, inputs)
    } else {
        let (spec, grid, tg) = qsa::qsa_dense_sdpa_pass1(DType::BF16, 1, D, QH, KH, blocks);
        let inputs = vec![
            crate::upload_bf16(dev, &crate::bf16_bytes(&q), &[1, QH, 1, D]),
            crate::upload_bf16(dev, &crate::bf16_bytes(&k), &[1, KH, keys, D]),
            crate::upload_bf16(dev, &crate::bf16_bytes(&v), &[1, KH, keys, D]),
            crate::upload_i32(dev, &[keys as i32], &[1]),
            crate::upload_f32(dev, &[SDPA_SCALE], &[1]),
        ];
        (spec, grid, tg, inputs)
    };

    let partials = Tensor::allocate(dev, &[partials_len], DType::BF16).map_err(|e| e.to_string())?;
    let sums = Tensor::allocate(dev, &[QH * blocks], DType::F32).map_err(|e| e.to_string())?;
    let maxs = Tensor::allocate(dev, &[QH * blocks], DType::F32).map_err(|e| e.to_string())?;
    let out = Tensor::allocate(dev, &[1, 1, QH * D], DType::BF16).map_err(|e| e.to_string())?;

    let (p2, g2, t2) = qsa::qsa_sdpa_pass2_gate(DType::BF16, D, QH, blocks);
    let gate_in = [
        partials.clone(),
        sums.clone(),
        maxs.clone(),
        crate::upload_bf16(dev, gate_bits, &[QH * 2 * D]),
    ];
    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &p1,
            &inputs,
            &[partials.clone(), sums.clone(), maxs.clone()],
            grid,
            tg,
        )
        .map_err(|e| e.to_string())?;
    launcher
        .launch(&mut stream, &p2, &gate_in, std::slice::from_ref(&out), g2, t2)
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_out = from_bf16(&crate::read_u16(&out.buffer, QH * D));
    let got_partials = from_bf16(&crate::read_u16(&partials.buffer, partials_len));
    let got_sums = crate::read_f32(&sums.buffer, QH * blocks);
    let got_maxs = crate::read_f32(&maxs.buffer, QH * blocks);

    let selected: Option<Vec<bool>> = masked.then(|| mask_bytes.iter().map(|&b| b != 0).collect());

    let mut out_err = Error::new(name, QH * D);
    let mut partial_err = Error::new(name, partials_len);
    let mut sum_err = Error::new(name, QH * blocks);
    let mut max_err = Error::new(name, QH * blocks);
    for head in 0..QH {
        let (p, s, m) = sdpa_pass1_head(
            &q[head * D..(head + 1) * D],
            &k,
            &v,
            head / GQA,
            selected.as_deref(),
            blocks,
        );
        let expected = sdpa_pass2_head(&p, &s, &m, &gate[head * D..(head + 1) * D], blocks);
        for c in 0..D {
            out_err.observe_bf16(head * D + c, got_out[head * D + c], expected[c]);
        }
        for b in 0..blocks {
            for c in 0..D {
                let at = head * blocks * D + b * D + c;
                partial_err.observe_bf16(at, got_partials[at], p[b * D + c]);
            }
            sum_err.observe_f32(head * blocks + b, got_sums[head * blocks + b], s[b]);
            max_err.observe_f32(head * blocks + b, got_maxs[head * blocks + b], m[b]);
        }
    }

    // A pass-1 partial is an FP32 accumulator rounded once to BF16, so it can
    // differ from the host's own order by one BF16 ULP. The gate output then
    // rounds the merged quotient, the sigmoid and their product on top of that.
    partial_err.check(1.0, 0.01, "pass-1 partials")?;
    out_err.check(2.0, 0.02, "gate outputs")?;
    sum_err.check_f32(1e-3, "pass-1 sums")?;
    max_err.check_f32(1e-3, "pass-1 maxs")?;
    println!(
        "GATE PASS {name}, {keys} keys over {blocks} partitions, out: {}, partials: {}, \
         sums: {}, maxs: {}",
        out_err.report(),
        partial_err.report(),
        sum_err.report(),
        max_err.report()
    );
    Ok(())
}

/// The kernel reads the gate half at offset `D` of each head's `2 * D` block.
fn packed_gate() -> (Vec<f32>, Vec<u16>) {
    let gate = from_bf16(&crate::bf16_bytes(&ramp(QH * D, 97)));
    let mut packed = vec![0f32; QH * 2 * D];
    for head in 0..QH {
        packed[head * 2 * D + D..head * 2 * D + 2 * D]
            .copy_from_slice(&gate[head * D..(head + 1) * D]);
    }
    (gate, crate::bf16_bytes(&packed))
}

fn gate_dense_sdpa_gate() -> Result<(), String> {
    let (gate, bits) = packed_gate();
    gate_sdpa("qsa_dense_sdpa_gate", false, qsa::DENSE_BLOCKS, &gate, &bits)
}

fn gate_masked_sdpa_gate() -> Result<(), String> {
    let (gate, bits) = packed_gate();
    gate_sdpa("qsa_masked_sdpa_gate", true, qsa::MASKED_BLOCKS[0], &gate, &bits)
}

// ---- qsa_indexer_scores -----------------------------------------------------

fn gate_indexer_scores() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let q = from_bf16(&crate::bf16_bytes(&ramp(4 * INDEXER_ROWS * IDIM, 101)));
    let k = from_bf16(&crate::bf16_bytes(&ramp(INDEXER_KEYS * IDIM, 113)));
    let q_bits = crate::bf16_bytes(&q);
    let k_bits = crate::bf16_bytes(&k);

    // One run where every column is causally valid, one where only the first
    // columns of each row are, so the `-FLT_MAX` branch is exercised.
    for (label, q_offset) in [("all valid", 400usize), ("causal", 20usize)] {
        let (spec, grid, tg) = qsa::qsa_indexer_scores(INDEXER_ROWS, INDEXER_KEYS);
        let params = [
            INDEXER_ROWS as i32,
            INDEXER_KEYS as i32,
            RATIO as i32,
            q_offset as i32,
        ];
        let inputs = [
            crate::upload_bf16(dev, &q_bits, &[1, 4, INDEXER_ROWS, IDIM]),
            crate::upload_bf16(dev, &k_bits, &[1, INDEXER_KEYS, IDIM]),
            crate::upload_i32(dev, &params, &[4]),
        ];
        let out = Tensor::allocate(dev, &[1, INDEXER_ROWS, INDEXER_KEYS], DType::F32)
            .map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, std::slice::from_ref(&out), grid, tg)
            .map_err(|e| e.to_string())?;
        stream.run();
        let got = crate::read_f32(&out.buffer, INDEXER_ROWS * INDEXER_KEYS);

        let mut err = Error::new("qsa_indexer_scores", INDEXER_ROWS * INDEXER_KEYS);
        let mut masked = 0usize;
        for r in 0..INDEXER_ROWS {
            let valid = (q_offset + r + 1) / RATIO;
            for c in 0..INDEXER_KEYS {
                let index = r * INDEXER_KEYS + c;
                if c >= valid {
                    if got[index] != f32::MIN {
                        return Err(format!(
                            "GATE FAIL qsa_indexer_scores ({label}), row {r} column {c} should be \
                             -FLT_MAX, got {}",
                            got[index]
                        ));
                    }
                    masked += 1;
                    continue;
                }
                let mut s = 0f32;
                for h in 0..4 {
                    let mut dot = 0f32;
                    for d in 0..IDIM {
                        dot += q[(h * INDEXER_ROWS + r) * IDIM + d] * k[c * IDIM + d];
                    }
                    s += dot.max(0.0);
                }
                err.observe_f32(index, got[index], s / (IDIM as f32).sqrt());
            }
        }
        // FP32 accumulation of 128 products through a different MMA order.
        err.check_f32(1e-5, "scores")?;
        println!(
            "GATE PASS qsa_indexer_scores ({label}), {masked} of {} entries -FLT_MAX, {}",
            INDEXER_ROWS * INDEXER_KEYS,
            err.report()
        );
    }
    Ok(())
}
