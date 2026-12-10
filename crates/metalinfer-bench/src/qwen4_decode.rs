//! Qwen4 Gated-DeltaNet decode gates.

use super::{bf16_bytes, bf16_to_f32, read_f32, read_u16, upload_bf16, upload_f32, upload_i32};
use metalinfer::specs::qwen4_decode;
use metalinfer::{DType, Launcher, Tensor};

/// `(gate name, run)` rows this family registers with `metalinfer-bench gate`.
pub const GATES: &[(&str, fn() -> Result<(), String>)] = &[
    ("qwen4_gated_delta_pipelined_16", gate_gated_delta_pipelined_16),
    (
        "qwen4_gated_delta_pipelined_16_small",
        gate_gated_delta_pipelined_16_small,
    ),
];

/// One BF16 ULP as a relative bound: a BF16 value carries 8 significand bits,
/// so its worst relative rounding error is half an ULP, `2^-9`, and one full
/// ULP is `2^-8`.
const BF16_ULP: f64 = 1.0 / 256.0;

/// Deterministic operand in `[-scale, scale)` for one `(stream, index)` pair.
fn operand(stream: u64, index: usize, scale: f32) -> f32 {
    let mut x = stream
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((index as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let unit = (x >> 40) as f32 * (1.0 / 16_777_216.0);
    (unit * 2.0 - 1.0) * scale
}

fn operands(stream: u64, count: usize, scale: f32) -> Vec<f32> {
    (0..count).map(|i| operand(stream, i, scale)).collect()
}

fn within(got: f64, reference: f64, relative: f64, absolute: f64) -> bool {
    (got - reference).abs() <= absolute + relative * reference.abs()
}

// ---- gated_delta_pipelined_16 ------------------------------------------------

struct Pipelined {
    dk: usize,
    dv: usize,
    hk: usize,
    hv: usize,
    length: usize,
}

fn gate_gated_delta_pipelined_16() -> Result<(), String> {
    // Qwen4's own head geometry over a five-token prompt.
    run_pipelined(
        &Pipelined {
            dk: 128,
            dv: 128,
            hk: 16,
            hv: 32,
            length: 5,
        },
        "qwen4_gated_delta_pipelined_16",
    )
}

fn gate_gated_delta_pipelined_16_small() -> Result<(), String> {
    // A smaller shape the contract accepts: `Dk == 128`, `Dv % 16 == 0`, `Hk`
    // dividing `Hv`, `L > 0`. `Dv = 16` is one threadgroup of value rows, and
    // `L = 13` crosses the body's 12-step block boundary, so the second block's
    // look-ahead fetch and its one-step tail run as well.
    run_pipelined(
        &Pipelined {
            dk: 128,
            dv: 16,
            hk: 1,
            hv: 2,
            length: 13,
        },
        "qwen4_gated_delta_pipelined_16_small",
    )
}

/// Host reference of the recurrence, per value head `h` with key head
/// `h / (Hv / Hk)` and per step `t`: `S = g_t S`, `p = S k_t`,
/// `delta = beta_t (v_t - p)`, `S += k_t delta^T`, `y_t = S q_t`. The body
/// decays the state before it forms `p`, so this does too. It sums over `Dk`
/// in f64 in index order, while the body reduces eight lanes at a time in
/// FP32, so the two differ only by reduction-order rounding.
///
/// The key heads are scaled to unit L2 norm, as the model's L2-normalized `q`
/// and `k` are, so the state update `g (1 - beta |k|^2)` contracts and that
/// rounding stays bounded. With unnormalized heads the recurrence amplifies
/// rounding geometrically and no tolerance tells a right kernel from a wrong
/// one.
fn run_pipelined(case: &Pipelined, name: &str) -> Result<(), String> {
    let Pipelined {
        dk,
        dv,
        hk,
        hv,
        length,
    } = *case;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let (spec, grid, threadgroup) =
        qwen4_decode::gated_delta_pipelined_16(dk, dv, hk, hv, length);

    let head_scale = (3.0 / dk as f32).sqrt();
    let q_bits = bf16_bytes(&operands(1, length * hk * dk, head_scale));
    let k_bits = bf16_bytes(&operands(2, length * hk * dk, head_scale));
    let v_bits = bf16_bytes(&operands(3, length * hv * dv, 0.5));
    let g: Vec<f32> = operands(4, length * hv, 0.25)
        .iter()
        .map(|v| 0.75 + v)
        .collect();
    let beta_bits = bf16_bytes(
        &operands(5, length * hv, 0.45)
            .iter()
            .map(|v| 0.5 + v)
            .collect::<Vec<_>>(),
    );
    let state = operands(6, hv * dv * dk, 0.25);

    let inputs = vec![
        upload_bf16(device, &q_bits, &[1, length, hk, dk]),
        upload_bf16(device, &k_bits, &[1, length, hk, dk]),
        upload_bf16(device, &v_bits, &[1, length, hv, dv]),
        upload_f32(device, &g, &[1, length, hv]),
        upload_bf16(device, &beta_bits, &[1, length, hv]),
        upload_f32(device, &state, &[1, hv, dv, dk]),
        upload_i32(device, &[length as i32], &[]),
    ];
    let outputs = vec![
        Tensor::allocate(device, &[1, length, hv, dv], DType::BF16).map_err(|e| e.to_string())?,
        Tensor::allocate(device, &[1, hv, dv, dk], DType::F32).map_err(|e| e.to_string())?,
    ];
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &inputs, &outputs, grid, threadgroup)
        .map_err(|e| e.to_string())?;
    stream.run();

    let y = read_u16(&outputs[0].buffer, length * hv * dv);
    let next_state = read_f32(&outputs[1].buffer, hv * dv * dk);

    let q = |t: usize, h: usize, d: usize| bf16_to_f32(q_bits[(t * hk + h) * dk + d]) as f64;
    let k = |t: usize, h: usize, d: usize| bf16_to_f32(k_bits[(t * hk + h) * dk + d]) as f64;
    let v = |t: usize, h: usize, d: usize| bf16_to_f32(v_bits[(t * hv + h) * dv + d]) as f64;

    // `y` is BF16, so one BF16 ULP is allowed on top of the slack; `next_state`
    // is F32 and gets the slack alone. The slack is the FP32 rounding of the
    // body's 128-term dot products, whose terms are at most `0.25 * 0.15`: a
    // few times `2^-24` relative, which is under `1e-6` at these magnitudes.
    const Y_RELATIVE: f64 = BF16_ULP;
    const STATE_RELATIVE: f64 = 1e-6;
    const SLACK: f64 = 1e-6;

    let mut failures = 0usize;
    let mut worst_y = 0f64;
    let mut peak_y = 0f64;
    let mut worst_state = 0f64;
    let mut peak_state = 0f64;
    for h in 0..hv {
        let kh = h / (hv / hk);
        let mut s: Vec<f64> = state[h * dv * dk..(h + 1) * dv * dk]
            .iter()
            .map(|&x| x as f64)
            .collect();
        for t in 0..length {
            let decay = g[t * hv + h] as f64;
            let beta = bf16_to_f32(beta_bits[t * hv + h]) as f64;
            for d in 0..dv {
                let mut p = 0f64;
                for i in 0..dk {
                    s[d * dk + i] *= decay;
                    p += s[d * dk + i] * k(t, kh, i);
                }
                let delta = (v(t, h, d) - p) * beta;
                let mut reference = 0f64;
                for i in 0..dk {
                    s[d * dk + i] += k(t, kh, i) * delta;
                    reference += s[d * dk + i] * q(t, kh, i);
                }
                let got = bf16_to_f32(y[(t * hv + h) * dv + d]) as f64;
                let error = (got - reference).abs();
                worst_y = worst_y.max(error);
                peak_y = peak_y.max(reference.abs());
                if !within(got, reference, Y_RELATIVE, SLACK) {
                    failures += 1;
                }
            }
        }
        for (i, &reference) in s.iter().enumerate() {
            let got = next_state[h * dv * dk + i] as f64;
            let error = (got - reference).abs();
            worst_state = worst_state.max(error);
            peak_state = peak_state.max(reference.abs());
            if !within(got, reference, STATE_RELATIVE, SLACK) {
                failures += 1;
            }
        }
    }

    let summary = format!(
        "HK={hk} HV={hv} DK={dk} DV={dv} L={length}, y worst abs err {worst_y:.3e} of \
         {peak_y:.3}, next_state worst abs err {worst_state:.3e} of {peak_state:.3}"
    );
    if failures == 0 {
        println!("GATE PASS {name}, {summary}");
        Ok(())
    } else {
        Err(format!(
            "GATE FAIL {name}, {failures} elements outside tolerance, {summary}"
        ))
    }
}
