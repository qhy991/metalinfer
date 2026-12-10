//! Qwen4 Mixture-of-Experts gates.
//!
//! Each gate launches the real Qwen4 geometry on the GPU and compares the
//! output buffer against a host reference that mirrors the kernel's own
//! arithmetic. The E4M3/E8M0 dequantizers and the BF16 epilogues are
//! transcribed from `kernels/include/qwen4_mxfp8_moe.h`, and every reduction
//! is summed in the lane order the body reduces in.
//!
//! A host reference cannot reproduce the FP32 rounding of a GPU reduction
//! exactly, so the comparison is stated in BF16 ULP. A row partial is a
//! 32-lane butterfly over a few hundred FP32 products, so the two sums differ
//! by a few FP32 ULP; when that difference straddles a BF16 rounding boundary
//! the partial moves by one BF16 ULP, and the weighted combine of eight
//! partials moves the row by up to four. See [`ULPS`].

use metalinfer::shapes::qwen4;
use metalinfer::specs::qwen4_moe;
use metalinfer::{DType, Launcher, Tensor};

use crate::{bf16_bytes, bf16_to_f32, read_u16, read_u32};

/// `(gate name, run)` rows this family registers with `metalinfer-bench gate`.
pub const GATES: &[(&str, fn() -> Result<(), String>)] = &[
    ("moe_router_softmax_topk", gate_router),
    ("mxfp8_gather_gate_up_swiglu", gate_gate_up),
    ("mxfp8_down_shared_combine", gate_down_shared_combine),
    ("mxfp8_down_shared_w8_combine", gate_down_shared_w8_combine),
];

/// Gate/up input width, and the combine kernels' output width.
const K: usize = qwen4::HIDDEN;
/// Gate/up output width, which is the down projection's input width.
const NI: usize = qwen4::MOE_INTERMEDIATE;
const N: usize = qwen4::HIDDEN;
const KS: usize = qwen4::SHARED_EXPERT_INTERMEDIATE;
const TOP_K: usize = qwen4::TOP_K;
/// The engine's default gate/up variant, `nsg2_rps1`.
const NSG: usize = 2;
const GATE_UP_RPS: usize = 1;
/// The engine's default down variant, `down_shared_combine_rps2`.
const DOWN_RPS: usize = 2;
/// The affine group size the engine pins the shared expert to.
const GS: usize = 128;

/// Stacked expert count. The checkpoint has 256, but the bodies only read
/// `rhs[slot]` and offset into the stacked weights by it, so any
/// `E > max(rhs)` is a valid shape. At 256 the gate/up weights alone would be
/// 537 MB per gate.
const EXPERTS: usize = 4;

/// Expert ids the gate routes to: every expert in [`EXPERTS`], with duplicates
/// so the combine's repeated-expert path is exercised.
const RHS: [u32; TOP_K] = [0, 1, 2, 3, 3, 1, 0, 2];

/// BF16 ULP budget. One ULP is the most a partial can move when the two
/// reduction orders straddle a BF16 rounding boundary, and the weighted combine
/// of eight partials moves the row by up to four. The observed worst is 4.
const ULPS: f32 = 4.0;

// ---- reference arithmetic ----------------------------------------------------

fn round_bf16(v: f32) -> f32 {
    bf16_to_f32(bf16_bytes(&[v])[0])
}

/// `dequantize_e4m3` from `qwen4_mxfp8_moe.h`, with the intermediate half
/// written out. The header builds a half from `bits & 127` and multiplies by
/// 256, which is the E4M3 value exactly; `0x7f` and `0xff` decode to NaN there
/// and the fixtures never emit them.
fn e4m3_to_f32(byte: u8) -> f32 {
    let magnitude = if byte & 0x78 == 0 {
        (byte & 0x07) as f32 * 2f32.powi(-9)
    } else {
        2f32.powi(((byte >> 3) & 0x0f) as i32 - 7) * (1.0 + (byte & 0x07) as f32 / 8.0)
    };
    if byte & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// `dequantize_e8m0`: a biased exponent, with `0` remapped to `2.0`.
fn e8m0_to_f32(byte: u8) -> f32 {
    let bits = if byte == 0 { 0x0040_0000 } else { (byte as u32) << 23 };
    f32::from_bits(bits)
}

/// `mxfp8_exact_sigmoid_bf16`, every step rounded to BF16.
fn sigmoid_bf16(x: f32) -> f32 {
    let exponent = round_bf16(round_bf16(x.abs()).exp());
    let y = round_bf16(round_bf16(1.0) / round_bf16(round_bf16(1.0) + exponent));
    if x < 0.0 {
        y
    } else {
        round_bf16(1.0 - y)
    }
}

/// `mxfp8_exact_swiglu_bf16`.
fn swiglu_bf16(gate: f32, up: f32) -> f32 {
    round_bf16(round_bf16(gate * sigmoid_bf16(gate)) * up)
}

/// `moe_exact_combine_gate_bf16`.
fn combine_gate_bf16(gate: f32) -> f32 {
    let e = round_bf16(1.0 + round_bf16(gate.abs().exp()));
    let y = round_bf16(1.0 / e);
    if gate < 0.0 {
        y
    } else {
        round_bf16(1.0 - y)
    }
}

/// `moe_exact_combine_row_bf16` for one output row.
fn combine_row(routed: &[f32], shared: f32, scores: &[f32], gate: f32) -> f32 {
    let mut lane = [0f32; 8];
    for (j, &part) in routed.iter().enumerate() {
        let weighted = round_bf16(part * scores[j]);
        lane[j % 8] = round_bf16(weighted + lane[j % 8]);
    }
    let mut acc = lane[0];
    for value in lane.iter().skip(1) {
        acc = round_bf16(value + acc);
    }
    round_bf16(acc + round_bf16(combine_gate_bf16(gate) * shared))
}

/// Lane 0 of a 32-lane butterfly, the reduction `simd_sum` and the combine
/// kernel's explicit `simd_shuffle_down` loop both produce.
fn butterfly(lanes: &[f32; 32]) -> f32 {
    let mut v = *lanes;
    for shift in [16usize, 8, 4, 2, 1] {
        for lane in 0..(32 - shift) {
            v[lane] += v[lane + shift];
        }
    }
    v[0]
}

/// One 32-lane block of a row dot product: `res += scale * dot8` per lane,
/// accumulated over the `k / 256` blocks in the order the body walks them.
fn row_dot(
    x: &[u16],
    x_offset: usize,
    w: &[u8],
    w_offset: usize,
    scales: &[u8],
    scale_offset: usize,
    k: usize,
) -> f32 {
    let mut lanes = [0f32; 32];
    for (lane, slot) in lanes.iter_mut().enumerate() {
        let mut res = 0f32;
        for block in 0..(k / 256) {
            let k0 = block * 256 + lane * 8;
            let mut dot = 0f32;
            for i in 0..8 {
                dot += bf16_to_f32(x[x_offset + k0 + i]) * e4m3_to_f32(w[w_offset + k0 + i]);
            }
            res += e8m0_to_f32(scales[scale_offset + k0 / 32]) * dot;
        }
        *slot = res;
    }
    butterfly(&lanes)
}

/// `y[slot, row] = swiglu(gate . x, up . x)` for the stacked gate-then-up
/// expert block, in BF16.
fn host_gate_up(x: &[u16], w: &[u8], scales: &[u8], rhs: &[u32]) -> Vec<f32> {
    let mut y = vec![0f32; TOP_K * NI];
    for (slot, &expert) in rhs.iter().enumerate() {
        let expert = expert as usize;
        for row in 0..NI {
            let gate_w = expert * 2 * NI * K + row * K;
            let up_w = gate_w + NI * K;
            let gate_s = expert * 2 * NI * (K / 32) + row * (K / 32);
            let up_s = gate_s + NI * (K / 32);
            let gate = round_bf16(row_dot(x, 0, w, gate_w, scales, gate_s, K));
            let up = round_bf16(row_dot(x, 0, w, up_w, scales, up_s, K));
            y[slot * NI + row] = swiglu_bf16(gate, up);
        }
    }
    y
}

/// The routed half of either combine kernel: one BF16 partial per selected
/// expert and output row.
fn host_routed(x_act: &[u16], w: &[u8], scales: &[u8], rhs: &[u32]) -> Vec<f32> {
    let mut parts = vec![0f32; TOP_K * N];
    for (slot, &expert) in rhs.iter().enumerate() {
        let expert = expert as usize;
        for row in 0..N {
            let w_offset = expert * N * NI + row * NI;
            let s_offset = expert * N * (NI / 32) + row * (NI / 32);
            parts[slot * N + row] = round_bf16(row_dot(x_act, slot * NI, w, w_offset, scales, s_offset, NI));
        }
    }
    parts
}

/// The shared half of `mxfp8_down_shared_combine`: BF16 `w_sdown` against the
/// shared expert's SwiGLU, reduced with the kernel's explicit butterfly.
fn host_shared_bf16(proj: &[u16], s1: usize, s2: usize, w_sdown: &[u16]) -> Vec<f32> {
    (0..N)
        .map(|row| {
            let mut lanes = [0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut result = 0f32;
                for iter in 0..(KS / 128) {
                    let base = lane * 4 + iter * 128;
                    let mut coeff = [0f32; 4];
                    for tn in 0..4 {
                        coeff[tn] = swiglu_bf16(
                            bf16_to_f32(proj[s1 + base + tn]),
                            bf16_to_f32(proj[s2 + base + tn]),
                        );
                    }
                    for (tn, c) in coeff.iter().enumerate() {
                        result += bf16_to_f32(w_sdown[row * KS + base + tn]) * c;
                    }
                }
                *slot = result;
            }
            round_bf16(butterfly(&lanes))
        })
        .collect()
}

/// The shared half of `mxfp8_down_shared_w8_combine`: the same reduction with
/// `w = scale * q + bias` applied per group of [`GS`] columns.
#[allow(clippy::too_many_arguments)]
fn host_shared_w8(
    sgu: &[u16],
    sg_off: usize,
    su_off: usize,
    w_sq: &[u8],
    w_ss: &[u16],
    w_sb: &[u16],
    gs: usize,
) -> Vec<f32> {
    let groups = KS / gs;
    (0..N)
        .map(|row| {
            let mut lanes = [0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut result = 0f32;
                for iter in 0..(KS / 128) {
                    let base = lane * 4 + iter * 128;
                    let group = base / gs;
                    let mut coeff = [0f32; 4];
                    for tn in 0..4 {
                        coeff[tn] = swiglu_bf16(
                            bf16_to_f32(sgu[sg_off + base + tn]),
                            bf16_to_f32(sgu[su_off + base + tn]),
                        );
                    }
                    let scale = bf16_to_f32(w_ss[row * groups + group]);
                    let bias = bf16_to_f32(w_sb[row * groups + group]);
                    let mut dot_q = 0f32;
                    let mut sum_x = 0f32;
                    for (tn, c) in coeff.iter().enumerate() {
                        dot_q += w_sq[row * KS + base + tn] as f32 * c;
                        sum_x += c;
                    }
                    result += scale * dot_q + bias * sum_x;
                }
                *slot = result;
            }
            round_bf16(butterfly(&lanes))
        })
        .collect()
}

/// The combine epilogue over the routed partials and the shared partial.
fn host_combine(routed: &[f32], shared: &[f32], scores: &[f32], gate: f32) -> Vec<f32> {
    (0..N)
        .map(|row| {
            let parts: Vec<f32> = (0..TOP_K).map(|slot| routed[slot * N + row]).collect();
            combine_row(&parts, shared[row], scores, gate)
        })
        .collect()
}

/// `apxinf_router_topk<bfloat16_t, NE>::write`: FP32 softmax, descending top-k
/// keyed on the BF16-rounded probability, FP32 renormalization.
fn host_router(logits: &[u16], k: usize) -> (Vec<u32>, Vec<f32>) {
    let vals: Vec<f32> = logits.iter().map(|&b| bf16_to_f32(b)).collect();
    let maxval = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = vals.iter().map(|&v| (v - maxval).exp()).collect();
    let normalizer = 1.0 / exps.iter().sum::<f32>();
    // The kernel keys on the BF16-rounded probability, so equal BF16 values
    // tie and the higher expert id wins.
    let mut keys: Vec<u32> = exps
        .iter()
        .enumerate()
        .map(|(i, &e)| {
            let probability = round_bf16(e * normalizer);
            (((probability.to_bits() >> 16) + 1) << 16) | i as u32
        })
        .collect();
    keys.sort_unstable_by(|a, b| b.cmp(a));
    let selected = &keys[..k];
    let selected_p: Vec<f32> = selected
        .iter()
        .map(|&key| f32::from_bits(((key >> 16) - 1) << 16))
        .collect();
    let total: f32 = selected_p.iter().sum();
    let scores = selected_p.iter().map(|&p| round_bf16(p / total)).collect();
    let indices = selected.iter().map(|&key| key & 0xffff).collect();
    (indices, scores)
}

// ---- comparison --------------------------------------------------------------

/// Spacing of the BF16 lattice at `v`'s magnitude.
fn bf16_ulp(v: f32) -> f32 {
    let exponent = ((v.abs().to_bits() >> 23) & 0xff) as i32 - 127;
    2f32.powi(exponent.clamp(-126, 127) - 7)
}

/// Worst observed gap between a BF16 buffer and its reference, in BF16 ULP of
/// the wider of the two values.
struct Worst {
    ulps: f32,
    index: usize,
    got: f32,
    want: f32,
}

fn worst_gap(got: &[u16], want: &[f32]) -> Worst {
    let mut worst = Worst { ulps: 0.0, index: 0, got: 0.0, want: 0.0 };
    for (index, (&bits, &reference)) in got.iter().zip(want).enumerate() {
        let value = bf16_to_f32(bits);
        let gap = (value - reference).abs() / bf16_ulp(value.abs().max(reference.abs()));
        if gap > worst.ulps {
            worst = Worst { ulps: gap, index, got: value, want: reference };
        }
    }
    worst
}

fn check(name: &str, stage: &str, got: &[u16], want: &[f32]) -> Result<Worst, String> {
    let worst = worst_gap(got, want);
    if worst.ulps > ULPS {
        return Err(format!(
            "GATE FAIL {name}, {stage}[{}] is {} but the reference is {}: {:.2} BF16 ULP, budget {ULPS}",
            worst.index, worst.got, worst.want, worst.ulps
        ));
    }
    Ok(worst)
}

// ---- fixtures ----------------------------------------------------------------

/// SplitMix64, so every gate runs the same bytes on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 16_777_216.0
    }

    fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

fn upload_bytes(device: &metal::Device, bytes: &[u8], shape: &[usize], dtype: DType) -> Tensor {
    let expected: usize = shape.iter().product::<usize>() * dtype.size();
    assert_eq!(bytes.len(), expected, "buffer does not match its declared shape");
    let buffer = device.new_buffer_with_data(
        bytes.as_ptr().cast(),
        bytes.len() as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    Tensor::new(buffer, shape, dtype)
}

fn upload_bf16(device: &metal::Device, bits: &[u16], shape: &[usize]) -> Tensor {
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    upload_bytes(device, &bytes, shape, DType::BF16)
}

/// E4M3 bytes small enough to keep a [`K`]-wide dot product at `O(1)`, so the
/// SwiGLU epilogue stays in its sensitive range. Never emits a NaN encoding.
fn e4m3_bytes(rng: &mut Rng, len: usize) -> Vec<u8> {
    (0..len)
        .map(|_| {
            let sign = (rng.next() & 1) as u8;
            let exponent = (rng.next() % 4) as u8;
            let mantissa = (rng.next() % 8) as u8;
            (sign << 7) | (exponent << 3) | mantissa
        })
        .collect()
}

/// E8M0 exponents within a factor of four of unity.
fn e8m0_bytes(rng: &mut Rng, len: usize) -> Vec<u8> {
    (0..len).map(|_| 125 + (rng.next() % 5) as u8).collect()
}

fn bf16_values(rng: &mut Rng, len: usize, magnitude: f32) -> Vec<f32> {
    (0..len).map(|_| rng.signed() * magnitude).collect()
}

/// The stacked routed-expert weights of one projection, gate/up or down.
struct Experts {
    w: Vec<u8>,
    scales: Vec<u8>,
}

impl Experts {
    fn new(rng: &mut Rng, rows: usize, width: usize) -> Self {
        Self {
            w: e4m3_bytes(rng, EXPERTS * rows * width),
            scales: e8m0_bytes(rng, EXPERTS * rows * (width / 32)),
        }
    }

    fn upload(&self, device: &metal::Device, rows: usize, width: usize) -> (Tensor, Tensor) {
        (
            upload_bytes(device, &self.w, &[EXPERTS, rows, width / 4], DType::U32),
            upload_bytes(device, &self.scales, &[EXPERTS, rows, width / 32], DType::U8),
        )
    }
}

fn expert_tensors(
    launcher: &Launcher,
    experts: &Experts,
    rows: usize,
    width: usize,
) -> (Tensor, Tensor, Tensor) {
    let (w, scales) = experts.upload(launcher.device().device(), rows, width);
    let rhs = upload_bytes(
        launcher.device().device(),
        &RHS.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        &[1, 1, TOP_K],
        DType::U32,
    );
    (w, scales, rhs)
}

fn launch(
    launcher: &Launcher,
    spec: &metalinfer::KernelSpec,
    inputs: &[Tensor],
    outputs: &[Tensor],
    grid: [usize; 3],
    threadgroup: [usize; 3],
    name: &str,
) -> Result<(), String> {
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, spec, inputs, outputs, grid, threadgroup)
        .map_err(|e| format!("GATE FAIL {name}, launch failed: {e}"))?;
    stream.run();
    Ok(())
}

// ---- gates -------------------------------------------------------------------

fn gate_router() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let ne = qwen4::NUM_EXPERTS;
    let k = TOP_K;

    let mut rng = Rng(0x51ED_270B);
    let mut logits = bf16_values(&mut rng, ne, 0.5);
    // Eight spikes well above the noise, with 99 and 128 tied so the tie-break
    // towards the higher expert id is exercised.
    let spikes = [(3usize, 3.0f32), (17, 2.9), (42, 2.8), (99, 2.7), (128, 2.6), (200, 2.6), (250, 2.5), (255, 2.4)];
    for (expert, value) in spikes {
        logits[expert] = value;
    }
    let logits_bits = bf16_bytes(&logits);
    let input = upload_bf16(device, &logits_bits, &[1, 1, ne]);
    let indices = Tensor::allocate(device, &[1, 1, k], DType::U32).map_err(|e| e.to_string())?;
    let scores = Tensor::allocate(device, &[1, 1, k], DType::BF16).map_err(|e| e.to_string())?;

    let (spec, grid, threadgroup) = qwen4_moe::moe_router_softmax_topk(ne, k);
    launch(&launcher, &spec, &[input], &[indices.clone(), scores.clone()], grid, threadgroup, "moe_router_softmax_topk")?;

    let (want_indices, want_scores) = host_router(&logits_bits, k);
    let got_indices = read_u32(&indices.buffer, k);
    let got_scores = read_u16(&scores.buffer, k);
    if got_indices != want_indices {
        return Err(format!(
            "GATE FAIL moe_router_softmax_topk, indices {got_indices:?} but the reference is {want_indices:?}"
        ));
    }
    let worst = check("moe_router_softmax_topk", "scores", &got_scores, &want_scores)?;
    println!(
        "GATE PASS moe_router_softmax_topk, NE={ne} K={k}, {k} indices exact, \
         {k} scores within {ULPS} BF16 ULP, worst {:.2} ULP",
        worst.ulps
    );
    Ok(())
}

fn gate_gate_up() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();

    let mut rng = Rng(0x6A7E_0F11);
    let x = bf16_bytes(&bf16_values(&mut rng, K, 0.5));
    let experts = Experts::new(&mut rng, 2 * NI, K);
    let (w, scales, rhs) = expert_tensors(&launcher, &experts, 2 * NI, K);
    let input = upload_bf16(device, &x, &[1, 1, K]);
    let y = Tensor::allocate(device, &[1, 1, TOP_K, 1, NI], DType::BF16).map_err(|e| e.to_string())?;

    let (spec, grid, threadgroup) = qwen4_moe::mxfp8_gather_gate_up_swiglu(K, NI, TOP_K, NSG, GATE_UP_RPS);
    launch(
        &launcher,
        &spec,
        &[input, w, scales, rhs],
        std::slice::from_ref(&y),
        grid,
        threadgroup,
        "mxfp8_gather_gate_up_swiglu",
    )?;

    let want = host_gate_up(&x, &experts.w, &experts.scales, &RHS);
    let got = read_u16(&y.buffer, TOP_K * NI);
    let worst = check("mxfp8_gather_gate_up_swiglu", "y", &got, &want)?;
    println!(
        "GATE PASS mxfp8_gather_gate_up_swiglu, K={K} NI={NI} TOP_K={TOP_K} NSG={NSG} RPS={GATE_UP_RPS}, \
         {} values within {ULPS} BF16 ULP, worst {:.2} ULP",
        TOP_K * NI,
        worst.ulps
    );
    Ok(())
}

/// What both combine gates need from the routed half and the upstream gate/up.
struct Decode {
    x_act: Tensor,
    x_act_bits: Vec<u16>,
    down: Experts,
    w: Tensor,
    scales: Tensor,
    rhs: Tensor,
    scores: Tensor,
    scores_f32: Vec<f32>,
}

/// Run gate/up on the GPU so the combine gate consumes the real upstream
/// layout, then stage the routed down-projection weights.
fn decode_fixture(launcher: &Launcher, seed: u64) -> Result<Decode, String> {
    let device = launcher.device().device();
    let mut rng = Rng(seed);

    let x = bf16_bytes(&bf16_values(&mut rng, K, 0.5));
    let gate_up = Experts::new(&mut rng, 2 * NI, K);
    let (gw, gscales, grhs) = expert_tensors(launcher, &gate_up, 2 * NI, K);
    let input = upload_bf16(device, &x, &[1, 1, K]);
    let x_act = Tensor::allocate(device, &[1, 1, TOP_K, 1, NI], DType::BF16).map_err(|e| e.to_string())?;
    let (spec, grid, threadgroup) = qwen4_moe::mxfp8_gather_gate_up_swiglu(K, NI, TOP_K, NSG, GATE_UP_RPS);
    launch(launcher, &spec, &[input, gw, gscales, grhs], std::slice::from_ref(&x_act), grid, threadgroup, "gate/up")?;
    let x_act_bits = read_u16(&x_act.buffer, TOP_K * NI);

    let down = Experts::new(&mut rng, N, NI);
    let (w, scales, rhs) = expert_tensors(launcher, &down, N, NI);

    // Renormalized router probabilities, which is what the engine feeds in.
    let raw = bf16_values(&mut rng, TOP_K, 0.5);
    let shifted: Vec<f32> = raw.iter().map(|&v| v + 0.75).collect();
    let total: f32 = shifted.iter().sum();
    let scores_f32: Vec<f32> = shifted.iter().map(|&v| round_bf16(v / total)).collect();
    let scores = upload_bf16(device, &bf16_bytes(&scores_f32), &[1, 1, TOP_K]);

    Ok(Decode { x_act, x_act_bits, down, w, scales, rhs, scores, scores_f32 })
}

fn gate_down_shared_combine() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let decode = decode_fixture(&launcher, 0xD0B1_5A2E)?;

    // `proj` is the engine's concatenated `[router gate, shared gate, shared
    // up, combine gate]`, so the shared slices start after the router width.
    let s1 = qwen4::NUM_EXPERTS;
    let s2 = s1 + KS;
    let s3 = s2 + KS;
    let mut rng = Rng(0x9A2F_51C3);
    let mut proj = bf16_values(&mut rng, s3 + 1, 0.5);
    proj[s3] = 0.25;
    let proj_bits = bf16_bytes(&proj);
    let w_sdown = bf16_bytes(&bf16_values(&mut rng, N * KS, 0.045));

    let proj_tensor = upload_bf16(device, &proj_bits, &[1, 1, s3 + 1]);
    let w_sdown_tensor = upload_bf16(device, &w_sdown, &[N, KS]);
    let out = Tensor::allocate(device, &[1, 1, N], DType::BF16).map_err(|e| e.to_string())?;

    let (spec, grid, threadgroup) =
        qwen4_moe::mxfp8_down_shared_combine(NI, KS, N, TOP_K, DOWN_RPS, s1, s2, s3);
    launch(
        &launcher,
        &spec,
        &[
            decode.x_act.clone(),
            decode.w.clone(),
            decode.scales.clone(),
            decode.rhs.clone(),
            decode.scores.clone(),
            proj_tensor,
            w_sdown_tensor,
        ],
        std::slice::from_ref(&out),
        grid,
        threadgroup,
        "mxfp8_down_shared_combine",
    )?;

    let routed = host_routed(&decode.x_act_bits, &decode.down.w, &decode.down.scales, &RHS);
    let shared = host_shared_bf16(&proj_bits, s1, s2, &w_sdown);
    let want = host_combine(&routed, &shared, &decode.scores_f32, bf16_to_f32(proj_bits[s3]));
    let got = read_u16(&out.buffer, N);
    let worst = check("mxfp8_down_shared_combine", "out", &got, &want)?;
    println!(
        "GATE PASS mxfp8_down_shared_combine, K={NI} KS={KS} N={N} TOP_K={TOP_K} RPS={DOWN_RPS}, \
         {N} values within {ULPS} BF16 ULP, worst {:.2} ULP",
        worst.ulps
    );
    Ok(())
}

fn gate_down_shared_w8_combine() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let decode = decode_fixture(&launcher, 0x77C1_40A9)?;

    // The engine's `split_router_bf16` layout: one buffer holds the shared gate
    // then the shared up, and the combine gate sits past both.
    let sg_off = 0;
    let su_off = KS;
    let gate_off = 2 * KS;
    let mut rng = Rng(0x3E08_B774);
    let mut sgu = bf16_values(&mut rng, gate_off + 1, 0.5);
    sgu[gate_off] = -0.25;
    let sgu_bits = bf16_bytes(&sgu);

    // Affine W8 with `w = scale * q + bias` centred near zero, so the shared
    // partial lands at the same magnitude as the BF16 arm.
    let w_sq: Vec<u8> = (0..N * KS).map(|_| rng.next() as u8).collect();
    let w_ss = bf16_bytes(&vec![0.0004f32; N * (KS / GS)]);
    let w_sb = bf16_bytes(&vec![-0.045f32; N * (KS / GS)]);

    let sgu_tensor = upload_bf16(device, &sgu_bits, &[1, 1, gate_off + 1]);
    let w_sq_tensor = upload_bytes(device, &w_sq, &[N, KS / 4], DType::U32);
    let w_ss_tensor = upload_bf16(device, &w_ss, &[N, KS / GS]);
    let w_sb_tensor = upload_bf16(device, &w_sb, &[N, KS / GS]);
    let out = Tensor::allocate(device, &[1, 1, N], DType::BF16).map_err(|e| e.to_string())?;

    let (spec, grid, threadgroup) = qwen4_moe::mxfp8_down_shared_w8_combine(
        NI, KS, GS, N, TOP_K, DOWN_RPS, sg_off, su_off, gate_off,
    );
    launch(
        &launcher,
        &spec,
        &[
            decode.x_act.clone(),
            decode.w.clone(),
            decode.scales.clone(),
            decode.rhs.clone(),
            decode.scores.clone(),
            sgu_tensor.clone(),
            sgu_tensor,
            w_sq_tensor,
            w_ss_tensor,
            w_sb_tensor,
        ],
        std::slice::from_ref(&out),
        grid,
        threadgroup,
        "mxfp8_down_shared_w8_combine",
    )?;

    let routed = host_routed(&decode.x_act_bits, &decode.down.w, &decode.down.scales, &RHS);
    let shared = host_shared_w8(&sgu_bits, sg_off, su_off, &w_sq, &w_ss, &w_sb, GS);
    let want = host_combine(&routed, &shared, &decode.scores_f32, bf16_to_f32(sgu_bits[gate_off]));
    let got = read_u16(&out.buffer, N);
    let worst = check("mxfp8_down_shared_w8_combine", "out", &got, &want)?;
    println!(
        "GATE PASS mxfp8_down_shared_w8_combine, K={NI} KS={KS} GS={GS} N={N} TOP_K={TOP_K} RPS={DOWN_RPS}, \
         {N} values within {ULPS} BF16 ULP, worst {:.2} ULP",
        worst.ulps
    );
    Ok(())
}
