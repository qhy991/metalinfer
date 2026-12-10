//! Numeric gates for the Qwen4 hyper-connection megakernels.
//!
//! Every gate launches real Qwen4-shaped buffers and compares against a host
//! reference that mirrors the kernel's own arithmetic, including its reduction
//! order and every BF16 rounding boundary.
//!
//! Outputs the kernels compute without a reduction are compared bit-exactly.
//! Outputs that come out of a reduction are compared in f32 with a stated
//! tolerance and the observed worst error is reported.

use crate::{bf16_bytes, bf16_to_f32, read_u16, upload_bf16, upload_f32, upload_u32};
use metalinfer::shapes::qwen4 as q;
use metalinfer::specs::qwen4_hc_mega as hc;
use metalinfer::{DType, Launcher, Tensor};

/// `(gate name, run)` rows this family registers with `metalinfer-bench gate`.
pub const GATES: &[(&str, fn() -> Result<(), String>)] = &[
    ("qwen4_hc_mega_norm_write", gate_norm_write),
    ("qwen4_hc_mega_norm_nowrite", gate_norm_nowrite),
    ("qwen4_hc_mega_down_inj", gate_down_inj),
    ("qwen4_hc_mega_down_noinj", gate_down_noinj),
    ("qwen4_hc_mega_up_mix", gate_up_mix),
    ("qwen4_hc_mega_down_q_inj", gate_down_q_inj),
    ("qwen4_hc_mega_down_q_noinj", gate_down_q_noinj),
    ("qwen4_hc_mega_up_q_mix", gate_up_q_mix),
];

const HIDDEN: usize = q::HIDDEN;
const HC: usize = q::HC_COUNT;
const WIDTH: usize = HC * HIDDEN;
const LOWRANK: usize = q::HC_LOWRANK;
const OUT_N: usize = LOWRANK + HC;
/// `TM` of the down pair, pinned at 4 by the engine.
const DOWN_TM: usize = 4;
/// The checkpoint's `text_config.rms_norm_eps`, which `hc_norm` uses.
const EPSILON: f32 = 1e-6;

/// Worst allowed f32 deviation on a reduced output.
///
/// BF16 has 8 mantissa bits, so one ULP of a value in `[1, 2)` is `2^-8`
/// = 0.0078125. A reduced output is rounded to BF16 once at the end, and the
/// accumulation before it may regroup, so the reference can land one ULP away
/// at the magnitude of the terms that were summed. The up kernels sum four
/// streams whose magnitudes reach 1, so their result can be off by one ULP at
/// magnitude 1 even when the four products are individually exact; where those
/// products cancel, the same absolute error reads as many ULPs of a small
/// result, which is why the bar is stated in absolute terms.
///
/// Two ULPs at magnitude 1 admits that regrouping and rejects a wrong
/// reduction: a one percent error in the norm scale lands four ULPs out.
const REDUCTION_TOLERANCE: f32 = 0.0078125 * 2.0;

fn bf16(value: f32) -> f32 {
    bf16_to_f32(bf16_bytes(&[value])[0])
}

fn bf16_bits(value: f32) -> u16 {
    bf16_bytes(&[value])[0]
}

/// Sign-magnitude aware ULP distance between two BF16 bit patterns.
///
/// Values below BF16's smallest normal magnitude are not representable, so the
/// GPU flushes them to zero. Counting that as thousands of ULPs would report a
/// difference the arithmetic does not have; both patterns are treated as zero
/// when either is below `BF16_MIN_NORMAL`.
fn bf16_ulp(a: u16, b: u16) -> i64 {
    const BF16_MIN_NORMAL: u16 = 0x0080;
    if a & 0x7FFF < BF16_MIN_NORMAL || b & 0x7FFF < BF16_MIN_NORMAL {
        return if a & 0x7FFF < BF16_MIN_NORMAL && b & 0x7FFF < BF16_MIN_NORMAL {
            0
        } else {
            1
        };
    }
    let ordered = |x: u16| -> i64 {
        let magnitude = (x & 0x7FFF) as i64;
        if x & 0x8000 != 0 {
            -magnitude
        } else {
            magnitude
        }
    };
    (ordered(a) - ordered(b)).abs()
}

/// `simd_sum` over a power-of-two float vector: Metal reduces it as a butterfly
/// tree, so the host reference must pair lanes the same way.
fn simd_sum(values: &[f32]) -> f32 {
    let mut current = values.to_vec();
    let mut width = current.len();
    while width > 1 {
        let half = width / 2;
        for i in 0..half {
            current[i] += current[i + half];
        }
        width = half;
    }
    current[0]
}

/// `hc_exact_sigmoid_bf16` with MLX's `bfloat` math overloads in place, so
/// `metal::precise::exp` returns `bfloat` and every step rounds to BF16.
fn exact_sigmoid(x: u16) -> u16 {
    let xf = bf16_to_f32(x);
    let exp = bf16(xf.abs().exp());
    let y = bf16_bits(1.0 / (1.0 + exp));
    if xf < 0.0 {
        y
    } else {
        bf16_bits(1.0 - bf16_to_f32(y))
    }
}

fn exact_silu_div4(v: f32) -> u16 {
    let quotient = bf16(bf16(v) / 4.0);
    bf16_bits(bf16_to_f32(bf16_bits(quotient)) * bf16_to_f32(exact_sigmoid(bf16_bits(quotient))))
}

fn exact_inj_div4(v: f32) -> u16 {
    let quotient = bf16(bf16(v) / 4.0);
    bf16_bits(2.0 * bf16_to_f32(exact_sigmoid(bf16_bits(quotient))))
}

/// `hc_exact_stream_mean_bf16`: the four `sigmoid(up) * normed` products
/// rounded to BF16, summed in stream order, scaled by 0.25.
fn exact_stream_mean(up: [u16; 4], normed: [u16; 4]) -> u16 {
    let product = |i: usize| bf16(bf16_to_f32(exact_sigmoid(up[i])) * bf16_to_f32(normed[i]));
    let mut sum = bf16(product(0) + product(1));
    sum = bf16(sum + product(2));
    sum = bf16(sum + product(3));
    bf16_bits(sum * 0.25)
}

/// Deterministic, non-degenerate fill over `len` elements.
fn ramp(len: usize, mul: usize, add: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * mul + add) % modulus) as f32 * scale + offset)
        .collect()
}

/// The RMSNorm the norm pair computes over one `HIDDEN`-wide stream row, in
/// the body's order: 512 threads of 4 reads, a 32-lane `simd_sum` per simdgroup,
/// then a `simd_sum` over the 16 partials.
fn stream_inv_rms(row: &[f32]) -> f32 {
    let threads = HIDDEN / 4;
    let simdgroups = threads / 32;
    let mut partials = Vec::with_capacity(simdgroups);
    for group in 0..simdgroups {
        let mut lanes = [0.0f32; 32];
        for (lane, value) in lanes.iter_mut().enumerate() {
            let lid = group * 32 + lane;
            let mut acc = 0.0f32;
            for i in 0..4 {
                let x = row[lid * 4 + i];
                acc += x * x;
            }
            *value = acc;
        }
        partials.push(simd_sum(&lanes));
    }
    (simd_sum(&partials) / HIDDEN as f32 + EPSILON).sqrt().recip()
}

/// One row of the down GEMV: 8 simdgroups x 32 lanes x 4 reads, iterated over
/// `IN_K` in 1024-element steps, a 32-lane shuffle tree per simdgroup, then a
/// serial sum of the 8 partials.
fn down_dot(row: &[f32], activation: &[f32]) -> f32 {
    let mut partials = [0.0f32; 8];
    for (sg, partial) in partials.iter_mut().enumerate() {
        let mut lanes = [0.0f32; 32];
        for (lane, value) in lanes.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            let mut base = (sg * 32 + lane) * 4;
            for _ in 0..(activation.len() / 1024) {
                for tn in 0..4 {
                    acc += row[base + tn] * activation[base + tn];
                }
                base += 1024;
            }
            *value = acc;
        }
        *partial = simd_sum(&lanes);
    }
    let mut total = partials[0];
    for partial in &partials[1..] {
        total += partial;
    }
    total
}

/// The `TM` up-projection rows one lane accumulates: the `bn0` half over every
/// `tm`, then the `bn1` half over every `tm`, then a 32-lane shuffle tree.
fn up_dot_block(block: &[f32], activation: &[f32], tm: usize) -> Vec<f32> {
    let mut results = vec![vec![0.0f32; 32]; tm];
    for lane in 0..32 {
        for (m, result) in results.iter_mut().enumerate() {
            for tn in 0..4 {
                result[lane] += block[m * LOWRANK + lane * 4 + tn] * activation[lane * 4 + tn];
            }
        }
        for (m, result) in results.iter_mut().enumerate() {
            for tn in 0..4 {
                result[lane] += block[m * LOWRANK + 128 + lane * 4 + tn]
                    * activation[128 + lane * 4 + tn];
            }
        }
    }
    results.iter().map(|lanes| simd_sum(lanes)).collect()
}

/// Worst absolute and ULP deviation of a reduced output against its reference.
struct Reduced {
    mismatches: usize,
    worst_abs: f32,
    worst_ulp: i64,
}

impl Reduced {
    fn new() -> Self {
        Self {
            mismatches: 0,
            worst_abs: 0.0,
            worst_ulp: 0,
        }
    }

    fn observe(&mut self, got: u16, expected: u16) {
        if got == expected {
            return;
        }
        self.mismatches += 1;
        self.worst_abs = self
            .worst_abs
            .max((bf16_to_f32(got) - bf16_to_f32(expected)).abs());
        self.worst_ulp = self.worst_ulp.max(bf16_ulp(got, expected));
    }

    fn check(&self, name: &str, detail: &str, total: usize) -> Result<(), String> {
        if self.worst_abs <= REDUCTION_TOLERANCE {
            println!(
                "GATE PASS {name}, {detail}, {} of {total} elements differ, \
                 worst_abs={:.7} worst_ulp={} (tolerance {REDUCTION_TOLERANCE:.7})",
                self.mismatches, self.worst_abs, self.worst_ulp,
            );
            Ok(())
        } else {
            Err(format!(
                "GATE FAIL {name}, {detail}, {} of {total} elements differ, \
                 worst_abs={:.7} worst_ulp={} exceeds tolerance {REDUCTION_TOLERANCE:.7}",
                self.mismatches, self.worst_abs, self.worst_ulp,
            ))
        }
    }
}

/// Shared inputs for the norm gates: `hin`, `scl` and `eps`, plus the write
/// arm's `brn` and `gte`.
struct NormInputs {
    hin: Tensor,
    brn: Tensor,
    gte: Tensor,
    scl: Tensor,
    eps: Tensor,
    scl_values: Vec<f32>,
    hin_bits: Vec<u16>,
    brn_bits: Vec<u16>,
    gte_bits: Vec<u16>,
}

fn norm_inputs(launcher: &Launcher) -> NormInputs {
    let device = launcher.device().device();
    let hin = ramp(WIDTH, 37, 11, 997, 0.004, -2.0);
    let brn = ramp(HIDDEN, 53, 7, 991, 0.003, -1.5);
    let gte = vec![0.75f32, -0.5, 1.25, -1.0];
    let scl = ramp(WIDTH, 29, 3, 983, 0.001, 0.5);
    let hin_bits = bf16_bytes(&hin);
    let brn_bits = bf16_bytes(&brn);
    let gte_bits = bf16_bytes(&gte);
    NormInputs {
        hin: upload_bf16(device, &hin_bits, &[1, 1, WIDTH]),
        brn: upload_bf16(device, &brn_bits, &[1, 1, HIDDEN]),
        gte: upload_bf16(device, &gte_bits, &[1, 1, HC]),
        scl: upload_f32(device, &scl, &[1, 1, HC, HIDDEN]),
        eps: upload_f32(device, &[EPSILON], &[1]),
        hin_bits,
        brn_bits,
        gte_bits,
        scl_values: scl,
    }
}

fn gate_norm_write() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let inputs = norm_inputs(&launcher);
    let won = Tensor::allocate(device, &[1, 1, WIDTH], DType::BF16).map_err(|e| e.to_string())?;
    let normed = Tensor::allocate(device, &[1, 1, WIDTH], DType::BF16).map_err(|e| e.to_string())?;
    let (spec, grid, threadgroup) = hc::hc_mega_norm_write(HIDDEN, HC);
    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &spec,
            &[
                inputs.hin.clone(),
                inputs.brn.clone(),
                inputs.gte.clone(),
                inputs.scl.clone(),
                inputs.eps.clone(),
            ],
            &[won.clone(), normed.clone()],
            grid,
            threadgroup,
        )
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_won = read_u16(&won.buffer, WIDTH);
    let got_normed = read_u16(&normed.buffer, WIDTH);

    // `won` has no reduction, so it is bit exact.
    let mut won_mismatches = 0usize;
    // `normed` is reduced, so it carries the tolerance.
    let mut reduced = Reduced::new();
    for stream_index in 0..HC {
        let gate = bf16_to_f32(inputs.gte_bits[stream_index]);
        let base = stream_index * HIDDEN;
        let mut written = Vec::with_capacity(HIDDEN);
        for k in 0..HIDDEN {
            let product = bf16_bits(bf16_to_f32(inputs.brn_bits[k]) * gate);
            let value = bf16_bits(bf16_to_f32(inputs.hin_bits[base + k]) + bf16_to_f32(product));
            if value != got_won[base + k] {
                won_mismatches += 1;
            }
            written.push(bf16_to_f32(value));
        }
        let inverse = stream_inv_rms(&written);
        for k in 0..HIDDEN {
            let expected = bf16_bits(written[k] * inverse * inputs.scl_values[base + k]);
            reduced.observe(got_normed[base + k], expected);
        }
    }

    if won_mismatches != 0 {
        return Err(format!(
            "GATE FAIL qwen4_hc_mega_norm_write, won has {won_mismatches} bit mismatches"
        ));
    }
    reduced.check(
        "qwen4_hc_mega_norm_write",
        "won bit exact over 8192, normed vs ordered RMSNorm",
        WIDTH,
    )
}

fn gate_norm_nowrite() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let inputs = norm_inputs(&launcher);
    let normed = Tensor::allocate(device, &[1, 1, WIDTH], DType::BF16).map_err(|e| e.to_string())?;
    let (spec, grid, threadgroup) = hc::hc_mega_norm_nowrite(HIDDEN, HC);
    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &spec,
            &[inputs.hin.clone(), inputs.scl.clone(), inputs.eps.clone()],
            std::slice::from_ref(&normed),
            grid,
            threadgroup,
        )
        .map_err(|e| e.to_string())?;
    stream.run();

    let got = read_u16(&normed.buffer, WIDTH);
    let mut reduced = Reduced::new();
    for stream_index in 0..HC {
        let base = stream_index * HIDDEN;
        let row: Vec<f32> = (0..HIDDEN)
            .map(|k| bf16_to_f32(inputs.hin_bits[base + k]))
            .collect();
        let inverse = stream_inv_rms(&row);
        for k in 0..HIDDEN {
            let expected = bf16_bits(row[k] * inverse * inputs.scl_values[base + k]);
            reduced.observe(got[base + k], expected);
        }
    }
    reduced.check(
        "qwen4_hc_mega_norm_nowrite",
        "normed vs ordered RMSNorm",
        WIDTH,
    )
}

/// Compare a down-kernel launch against the host reference. `quantized` picks
/// the affine-weight arm, which is the only arm that reads `bits` and
/// `group_size`; the BF16 arm passes 0 for both.
fn run_down(
    name: &str,
    rows: usize,
    quantized: bool,
    bits: usize,
    group_size: usize,
) -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let normed = ramp(WIDTH, 37, 11, 997, 0.004, -2.0);
    let normed_bits = bf16_bytes(&normed);
    let activation: Vec<f32> = normed_bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let t_normed = upload_bf16(device, &normed_bits, &[1, 1, WIDTH]);

    let mix_act = Tensor::allocate(device, &[LOWRANK], DType::BF16).map_err(|e| e.to_string())?;
    let inj = Tensor::allocate(device, &[1, 1, HC], DType::BF16).map_err(|e| e.to_string())?;

    let got_mix;
    let got_inj;
    let row_values: Vec<Vec<f32>>;
    let mut stream = launcher.device().stream();

    if !quantized {
        let weights = ramp(rows * WIDTH, 61, 13, 1009, 0.002, -1.0);
        let weight_bits = bf16_bytes(&weights);
        let t_weights = upload_bf16(device, &weight_bits, &[rows, WIDTH]);
        let (spec, grid, threadgroup) = if rows == OUT_N {
            hc::hc_mega_down_inj(WIDTH, LOWRANK, HC, DOWN_TM)
        } else {
            hc::hc_mega_down_noinj(WIDTH, LOWRANK, DOWN_TM)
        };
        let outputs: &[Tensor] = if rows == OUT_N {
            &[mix_act.clone(), inj.clone()]
        } else {
            std::slice::from_ref(&mix_act)
        };
        launcher
            .launch(&mut stream, &spec, &[t_normed.clone(), t_weights.clone()], outputs, grid, threadgroup)
            .map_err(|e| e.to_string())?;
        stream.run();
        row_values = (0..rows)
            .map(|r| (0..WIDTH).map(|k| bf16_to_f32(weight_bits[r * WIDTH + k])).collect())
            .collect();
    } else {
        // Affine packing as MLX `mx.quantize` produces it: `32 / bits` elements
        // per word, element `j` in the low bits first, one scale and bias per
        // `group_size` run.
        let per_word = 32 / bits;
        let groups = WIDTH / group_size;
        let mask = if bits == 8 { 0xFFu32 } else { 0xFu32 };
        let mut words = vec![0u32; rows * (WIDTH / per_word)];
        let mut scales = vec![0u16; rows * groups];
        let mut biases = vec![0u16; rows * groups];
        let mut row_values_local = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = vec![0f32; WIDTH];
            for g in 0..groups {
                let scale = bf16(((r * 13 + g * 7) % 61) as f32 * 0.002 + 0.02);
                let bias = bf16(((r * 17 + g * 5) % 53) as f32 * 0.002 - 0.05);
                scales[r * groups + g] = bf16_bits(scale);
                biases[r * groups + g] = bf16_bits(bias);
                for j in 0..group_size {
                    let k = g * group_size + j;
                    let q = ((r * 31 + k * 7 + g * 3) % (1 << bits)) as u32;
                    let word = r * (WIDTH / per_word) + k / per_word;
                    let shift = ((k % per_word) as u32) * bits as u32;
                    words[word] |= (q & mask) << shift;
                    row[k] = scale * q as f32 + bias;
                }
            }
            row_values_local.push(row);
        }
        let t_words = upload_u32(device, &words, &[rows, WIDTH / per_word]);
        let t_scales = upload_bf16(device, &scales, &[rows, groups]);
        let t_biases = upload_bf16(device, &biases, &[rows, groups]);
        let (spec, grid, threadgroup) = if rows == OUT_N {
            hc::hc_mega_down_q_inj(WIDTH, LOWRANK, HC, DOWN_TM, bits, group_size)
        } else {
            hc::hc_mega_down_q_noinj(WIDTH, LOWRANK, DOWN_TM, bits, group_size)
        };
        let outputs: &[Tensor] = if rows == OUT_N {
            &[mix_act.clone(), inj.clone()]
        } else {
            std::slice::from_ref(&mix_act)
        };
        launcher
            .launch(
                &mut stream,
                &spec,
                &[t_normed.clone(), t_words, t_scales, t_biases],
                outputs,
                grid,
                threadgroup,
            )
            .map_err(|e| e.to_string())?;
        stream.run();
        row_values = row_values_local;
    }

    got_mix = read_u16(&mix_act.buffer, LOWRANK);
    got_inj = read_u16(&inj.buffer, HC);

    let mut reduced = Reduced::new();
    for (r, row) in row_values.iter().enumerate() {
        let dot = bf16_bits(down_dot(row, &activation));
        if r < LOWRANK {
            reduced.observe(got_mix[r], exact_silu_div4(bf16_to_f32(dot)));
        } else {
            reduced.observe(got_inj[r - LOWRANK], exact_inj_div4(bf16_to_f32(dot)));
        }
    }
    reduced.check(
        name,
        &format!("{rows}x{WIDTH} GEMV with the exact BF16 epilogue"),
        rows,
    )
}

fn gate_down_inj() -> Result<(), String> {
    run_down("qwen4_hc_mega_down_inj", OUT_N, false, 0, 0)
}

fn gate_down_noinj() -> Result<(), String> {
    run_down("qwen4_hc_mega_down_noinj", LOWRANK, false, 0, 0)
}

fn gate_down_q_inj() -> Result<(), String> {
    run_down("qwen4_hc_mega_down_q_inj", OUT_N, true, 4, 64)
}

fn gate_down_q_noinj() -> Result<(), String> {
    run_down("qwen4_hc_mega_down_q_noinj", LOWRANK, true, 8, 128)
}

/// Run an up kernel over both `BM`/`TM` variants and compare with the host
/// reference. `quantized` picks the affine-weight arm.
fn run_up(name: &str, quantized: bool, bits: usize, group_size: usize) -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let mix = ramp(LOWRANK, 41, 5, 983, 0.003, -1.5);
    let normed = ramp(WIDTH, 37, 11, 997, 0.004, -2.0);
    let mix_bits = bf16_bytes(&mix);
    let normed_bits = bf16_bytes(&normed);
    let activation: Vec<f32> = mix_bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let t_mix = upload_bf16(device, &mix_bits, &[LOWRANK]);
    let t_normed = upload_bf16(device, &normed_bits, &[1, 1, WIDTH]);

    let mut worst = Reduced::new();
    for (bm, tm) in [(8usize, 2usize), (4, 4)] {
        let mixed = Tensor::allocate(device, &[1, 1, HIDDEN], DType::BF16).map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        let weights: Vec<Vec<f32>>;
        if !quantized {
            let values = ramp(WIDTH * LOWRANK, 59, 17, 1009, 0.002, -1.0);
            let value_bits = bf16_bytes(&values);
            let t_weights = upload_bf16(device, &value_bits, &[WIDTH, LOWRANK]);
            let (spec, grid, threadgroup) = hc::hc_mega_up_mix(HIDDEN, LOWRANK, bm, tm);
            launcher
                .launch(
                    &mut stream,
                    &spec,
                    &[t_mix.clone(), t_weights, t_normed.clone()],
                    std::slice::from_ref(&mixed),
                    grid,
                    threadgroup,
                )
                .map_err(|e| e.to_string())?;
            stream.run();
            weights = (0..WIDTH)
                .map(|r| (0..LOWRANK).map(|k| bf16_to_f32(value_bits[r * LOWRANK + k])).collect())
                .collect();
        } else {
            let per_word = 32 / bits;
            let groups = LOWRANK / group_size;
            let mask = if bits == 8 { 0xFFu32 } else { 0xFu32 };
            let mut words = vec![0u32; WIDTH * (LOWRANK / per_word)];
            let mut scales = vec![0u16; WIDTH * groups];
            let mut biases = vec![0u16; WIDTH * groups];
            let mut rows = Vec::with_capacity(WIDTH);
            for r in 0..WIDTH {
                let mut row = vec![0f32; LOWRANK];
                for g in 0..groups {
                    let scale = bf16(((r * 11 + g * 7) % 61) as f32 * 0.002 + 0.02);
                    let bias = bf16(((r * 19 + g * 5) % 53) as f32 * 0.002 - 0.05);
                    scales[r * groups + g] = bf16_bits(scale);
                    biases[r * groups + g] = bf16_bits(bias);
                    for j in 0..group_size {
                        let k = g * group_size + j;
                        let quantized_value = ((r * 29 + k * 7 + g * 3) % (1 << bits)) as u32;
                        let word = r * (LOWRANK / per_word) + k / per_word;
                        let shift = ((k % per_word) as u32) * bits as u32;
                        words[word] |= (quantized_value & mask) << shift;
                        row[k] = scale * quantized_value as f32 + bias;
                    }
                }
                rows.push(row);
            }
            let t_words = upload_u32(device, &words, &[WIDTH, LOWRANK / per_word]);
            let t_scales = upload_bf16(device, &scales, &[WIDTH, groups]);
            let t_biases = upload_bf16(device, &biases, &[WIDTH, groups]);
            let (spec, grid, threadgroup) =
                hc::hc_mega_up_q_mix(HIDDEN, LOWRANK, bm, tm, bits, group_size);
            launcher
                .launch(
                    &mut stream,
                    &spec,
                    &[t_mix.clone(), t_words, t_scales, t_biases, t_normed.clone()],
                    std::slice::from_ref(&mixed),
                    grid,
                    threadgroup,
                )
                .map_err(|e| e.to_string())?;
            stream.run();
            weights = rows;
        }

        let got = read_u16(&mixed.buffer, HIDDEN);
        for h in 0..HIDDEN {
            let h_base = (h / tm) * tm;
            let mut up = [0u16; 4];
            for (s, slot) in up.iter_mut().enumerate() {
                let block: Vec<f32> = (0..tm)
                    .flat_map(|m| weights[s * HIDDEN + h_base + m].iter().copied())
                    .collect();
                let dots = up_dot_block(&block, &activation, tm);
                *slot = bf16_bits(dots[h - h_base]);
            }
            let streams = [
                normed_bits[h],
                normed_bits[HIDDEN + h],
                normed_bits[2 * HIDDEN + h],
                normed_bits[3 * HIDDEN + h],
            ];
            worst.observe(got[h], exact_stream_mean(up, streams));
        }
    }
    worst.check(
        name,
        "both BM/TM variants, up GEMV then the BF16 stream mean",
        2 * HIDDEN,
    )
}

fn gate_up_mix() -> Result<(), String> {
    run_up("qwen4_hc_mega_up_mix", false, 0, 0)
}

fn gate_up_q_mix() -> Result<(), String> {
    run_up("qwen4_hc_mega_up_q_mix", true, 4, 64)
}
