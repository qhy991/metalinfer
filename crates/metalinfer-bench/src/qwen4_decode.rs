//! Qwen4 Gated-DeltaNet decode gates.

use super::{
    bf16_bytes, bf16_to_f32, read_f32, read_u16, upload_bf16, upload_f32, upload_i32, GateRow,
};
use metalinfer::specs::qwen4_decode;
use metalinfer::{DType, Launcher, Tensor};

/// `(gate name, run)` rows this family registers with `metalinfer-bench gate`.
pub const GATES: &[GateRow] = &[
    ("qwen4_gdn_decode_step", gate_gdn_decode_step),
    (
        "qwen4_gdn_decode_step_shared_keys",
        gate_gdn_decode_step_shared_keys,
    ),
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

// ---- gdn_decode_step --------------------------------------------------------

/// Head widths `gdn_decode_step` is compiled at, fixed by the body's tiling.
const GDN_DK: usize = 128;
const GDN_DV: usize = 128;
/// Depth of the causal conv, taps plus the new `qkv` row.
const GDN_TAPS: usize = 4;

/// Round to BF16, round-half-to-even, as the body's `T(...)` conversions do.
fn bf16(v: f32) -> f32 {
    bf16_to_f32(bf16_bytes(&[v])[0])
}

/// Ascending xor butterfly over 32 lanes.
///
/// This is what `simd_sum` reduces with. It was measured, not assumed: over
/// 2000 random 32-lane vectors with a wide dynamic range, the ascending order
/// `1, 2, 4, 8, 16` reproduced the device bit for bit 2000 times out of 2000,
/// and every other ordering of the same five masks matched at most 1205 times.
fn simd_sum(lanes: &[f32; 32]) -> f32 {
    let mut t = *lanes;
    for step in [1usize, 2, 4, 8, 16] {
        let current = t;
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = current[i] + current[i ^ step];
        }
    }
    t[0]
}

/// Descending xor butterfly over 32 lanes: what `apxinf_gdn_l2_row_sum` spells
/// out for the `bfloat` instantiation, which the `T` template is.
fn l2_row_sum(lanes: &[f32; 32]) -> f32 {
    let mut t = *lanes;
    for step in [16usize, 8, 4, 2, 1] {
        let current = t;
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = current[i] + current[i ^ step];
        }
    }
    t[0]
}

/// `metal::precise::exp`. The device's implementation differs from the host's
/// by up to one ULP, which is the whole reason this reference needs a
/// tolerance at all; see the `gdn_decode_step` builder's doc.
fn precise_exp(x: f32) -> f32 {
    (x as f64).exp() as f32
}

fn precise_rsqrt(x: f32) -> f32 {
    (1.0 / (x as f64).sqrt()) as f32
}

fn precise_log(x: f32) -> f32 {
    (x as f64).ln() as f32
}

/// `apxinf_gdn_log1p`.
fn gdn_log1p(x: f32) -> f32 {
    let xp1 = 1.0f32 + x;
    if xp1 == f32::MAX {
        return f32::MAX;
    }
    if xp1 == 1.0f32 {
        return x;
    }
    let log = precise_log(xp1);
    let ratio = log / (xp1 - 1.0f32);
    x * ratio
}

/// The BF16 sigmoid half `sy = 1 / (1 + exp(|x|))` and the sign-split gate.
/// Every step rounds to BF16 because the body's operands are `bfloat`.
fn gdn_bf16_sigmoid(x: f32) -> f32 {
    let e = bf16(precise_exp(x.abs()));
    let sy = bf16(1.0f32 / bf16(1.0f32 + e));
    if x < 0.0f32 {
        sy
    } else {
        bf16(1.0f32 - sy)
    }
}

/// Everything the decode step reads, already rounded to the dtype it binds as.
struct DecodeOperands {
    hk: usize,
    hv: usize,
    channels: usize,
    qkv: Vec<f32>,
    z: Vec<f32>,
    b_in: Vec<f32>,
    a_in: Vec<f32>,
    conv_state: Vec<f32>,
    conv_w: Vec<f32>,
    q_scale: f32,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    state_in: Vec<f32>,
    norm_w: Vec<f32>,
    eps: f32,
}

/// What the reference computes for the kernel's three outputs.
struct DecodeReference {
    conv_out: Vec<f32>,
    state_out: Vec<f32>,
    out: Vec<f32>,
}

/// Host reference of one `gdn_decode_step`, written from the MSL body stage by
/// stage. Each rounding the body performs is reproduced.
///
/// Stage 1, per value head `hv` and key head `hk = hv / (HV / HK)`, one
/// simdgroup each for Q, K and V:
///
/// * causal depthwise conv, `acc = 0` then `acc += conv_state[tap] *
///   conv_w[channel, tap]` for the three state rows, then `acc += qkv *
///   conv_w[channel, 3]`. Each of those four accumulations is an FP32 multiply
///   and add, and the compiler contracts them to an FMA. That was measured:
///   a four-term chain matched an all-FMA host model on 4096 of 4096 random
///   inputs and a plain multiply-then-add model on 2451, so the reference uses
///   `mul_add`.
/// * `conv = T(acc)` rounds to BF16, then SiLU as `conv * T(conv < 0 ? sy :
///   1 - sy)` with `sy = 1 / (1 + exp(|conv|))`, every step in BF16.
/// * `l2acc` sums `act * act` over the 128 channels of one head, rounding the
///   running total to BF16 on every iteration, then `apxinf_gdn_l2_row_sum`
///   reduces the 32 lanes with a descending xor butterfly, and `inv =
///   T(rsqrt(T(tv_sum) + T(1e-6)))`.
///
///   The body declares `const T sqv = T(float(act) * float(act))`, so a
///   literal reading says the square rounds to BF16 too. It does not: the
///   device keeps that product in FP32 and rounds only the running total.
///   This was measured against the kernel's own per-lane accumulator, dumped
///   by a store placed after the loop so the loop's codegen was untouched:
///   rounding the square as well disagreed with the device on 709 of 3072
///   lanes, and leaving it in FP32 agreed on all 3072. The two hypotheses
///   differ by a relative `2^-9` on each term, so the reference has to pick
///   the one the device implements.
/// * Q is `T(T(act * inv) * q_scale)` and K is `T(act * inv)`; V is `act`.
/// * the beta gate is the same BF16 sigmoid of `b_in[hv]`; the g gate is
///   `exp(-(exp(A_log) * softplus(T(a_in + dt_bias))))`, with `softplus` in
///   BF16 and `g` left in FP32.
/// * `conv_out` takes `conv_state[1]`, `conv_state[2]` and `qkv` in place, and
///   only the Q and K simdgroups of the first value head sharing a key head
///   write it, which is what `write_conv` selects.
///
/// Stage 2, the FP32 delta recurrence, per value head and per group of four
/// value rows `dv..dv+4` across the 128 key channels in 4-wide chunks per lane:
/// `s = s * g`, `kv = simd_sum(s * k)`, `delta = (v - kv) * beta`,
/// `s = fma(k, delta, s)`, `out_v = simd_sum(s * q)`, then `ty = T(out_v)`.
///
/// Stage 3, RMSNorm over `ty` with an ascending `simd_sum` of `xs * xs`,
/// `inv = rsqrt(sumsq / DV + eps)` in FP32, `normed = norm_w * T(xs * inv)`,
/// and `out = T(normed * sigmoid(z))` with the sigmoid in FP32.
///
/// The transcendentals cannot be reproduced bit for bit. `simd_sum` and the L2
/// row sum are fixed trees, so the reference reproduces them exactly.
/// `metal::precise::exp`, `rsqrt` and `log` are device implementations:
/// measured against the host's over 20000 points they differ by up to 1 ULP
/// for `exp` and `rsqrt` and 3 ULP for `log`. Every other operation in the
/// body is an IEEE operation the host performs identically. So the reference
/// is exact wherever the body is reproducible, and the tolerance covers only
/// what is not.
///
/// Known limit: a wrong `kv` reduction tree passes. Swapping it for the
/// descending one moves 24217 of 524288 state elements by at most 1.5e-8,
/// which is the size of the transcendental slack, so no tolerance that admits
/// the slack rejects it. The two probes that pinned each tree's order are what
/// cover this, not the gate.
fn decode_reference(o: &DecodeOperands) -> DecodeReference {
    let DecodeOperands {
        hk,
        hv,
        channels,
        ..
    } = *o;
    let dk = GDN_DK;
    let dv = GDN_DV;

    let mut conv_out = vec![0f32; 3 * channels];
    let mut tq = vec![0f32; hk * dk];
    let mut tk = vec![0f32; hk * dk];
    let mut tv = vec![0f32; hv * dv];
    let mut beta = vec![0f32; hv];
    let mut g = vec![0f32; hv];

    for h in 0..hv {
        let kh = h / (hv / hk);
        for kind in 0..3usize {
            let is_q = kind == 0;
            let is_k = kind == 1;
            let head = if is_q || is_k { kh } else { h };
            let channel_base = if is_q {
                head * dk
            } else if is_k {
                hk * dk + head * dk
            } else {
                2 * hk * dk + head * dv
            };
            let write_conv = !(is_q || is_k) || h % (hv / hk) == 0;

            let mut activated = [0f32; 32 * 4];
            let mut l2acc_lanes = [0f32; 32];
            for lane in 0..32usize {
                let mut l2acc = 0f32;
                for i in 0..4usize {
                    let channel = channel_base + lane * 4 + i;
                    let mut acc = 0f32;
                    for tap in 0..3usize {
                        acc = o.conv_state[tap * channels + channel]
                            .mul_add(o.conv_w[channel * GDN_TAPS + tap], acc);
                    }
                    acc = o.qkv[channel].mul_add(o.conv_w[channel * GDN_TAPS + 3], acc);
                    let conv = bf16(acc);
                    let act = bf16(conv * gdn_bf16_sigmoid(conv));
                    activated[lane * 4 + i] = act;
                    l2acc = bf16(l2acc + act * act);

                    if write_conv {
                        conv_out[channel] = o.conv_state[channels + channel];
                        conv_out[channels + channel] = o.conv_state[2 * channels + channel];
                        conv_out[2 * channels + channel] = o.qkv[channel];
                    }
                }
                l2acc_lanes[lane] = l2acc;
            }

            if is_q || is_k {
                let row_sum = bf16(l2_row_sum(&l2acc_lanes));
                let inv = bf16(precise_rsqrt(bf16(row_sum + bf16(1e-6f32))));
                for lane in 0..32usize {
                    for i in 0..4usize {
                        let l2 = bf16(activated[lane * 4 + i] * inv);
                        if is_q {
                            tq[kh * dk + lane * 4 + i] = bf16(l2 * o.q_scale);
                        } else {
                            tk[kh * dk + lane * 4 + i] = l2;
                        }
                    }
                }
            } else {
                for lane in 0..32usize {
                    for i in 0..4usize {
                        tv[h * dv + lane * 4 + i] = activated[lane * 4 + i];
                    }
                }
            }
        }

        beta[h] = gdn_bf16_sigmoid(o.b_in[h]);

        let apd = bf16(o.a_in[h] + o.dt_bias[h]);
        let exp_term = bf16(precise_exp(-apd.abs()));
        let log_term = bf16(gdn_log1p(exp_term));
        let positive = if apd > 0.0f32 { apd } else { 0.0f32 };
        let softplus = bf16(positive + log_term);
        let ea = precise_exp(o.a_log[h]);
        g[h] = precise_exp(-(ea * softplus));
    }

    let mut state_out = vec![0f32; hv * dv * dk];
    let mut ty = vec![0f32; hv * dv];
    for h in 0..hv {
        let kh = h / (hv / hk);
        let decay = g[h];
        let beta_v = beta[h];
        for dv0 in (0..dv).step_by(4) {
            let mut s = vec![0f32; 4 * dk];
            for (j, row) in s.chunks_exact_mut(dk).enumerate() {
                row.copy_from_slice(
                    &o.state_in[(h * dv + dv0 + j) * dk..(h * dv + dv0 + j + 1) * dk],
                );
            }
            let mut kv_lanes = [[0f32; 32]; 4];
            for lane in 0..32usize {
                for (j, lanes) in kv_lanes.iter_mut().enumerate() {
                    let mut kv = 0f32;
                    for i in 0..4usize {
                        let k = 4 * lane + i;
                        s[j * dk + k] *= decay;
                        kv = s[j * dk + k].mul_add(tk[kh * dk + k], kv);
                    }
                    lanes[lane] = kv;
                }
            }
            let mut delta = [0f32; 4];
            for j in 0..4usize {
                let kv = simd_sum(&kv_lanes[j]);
                delta[j] = (tv[h * dv + dv0 + j] - kv) * beta_v;
            }
            let mut out_lanes = [[0f32; 32]; 4];
            for lane in 0..32usize {
                for (j, lanes) in out_lanes.iter_mut().enumerate() {
                    let mut value = 0f32;
                    for i in 0..4usize {
                        let k = 4 * lane + i;
                        s[j * dk + k] = tk[kh * dk + k].mul_add(delta[j], s[j * dk + k]);
                        value = s[j * dk + k].mul_add(tq[kh * dk + k], value);
                    }
                    lanes[lane] = value;
                }
            }
            for j in 0..4usize {
                ty[h * dv + dv0 + j] = bf16(simd_sum(&out_lanes[j]));
            }
            for (j, row) in s.chunks_exact(dk).enumerate() {
                state_out[(h * dv + dv0 + j) * dk..(h * dv + dv0 + j + 1) * dk]
                    .copy_from_slice(row);
            }
        }
    }

    let mut out = vec![0f32; hv * dv];
    for h in 0..hv {
        let mut sumsq_lanes = [0f32; 32];
        for lane in 0..32usize {
            let mut sumsq = 0f32;
            for i in 0..4usize {
                let x = ty[h * dv + lane * 4 + i];
                sumsq = x.mul_add(x, sumsq);
            }
            sumsq_lanes[lane] = sumsq;
        }
        let inv = precise_rsqrt(simd_sum(&sumsq_lanes) / dv as f32 + o.eps);
        for j in 0..dv {
            let normed = bf16(o.norm_w[j] * bf16(ty[h * dv + j] * inv));
            let z = o.z[h * dv + j];
            let sy = 1.0f32 / (1.0f32 + precise_exp(z.abs()));
            let sigmoid = if z < 0.0f32 { sy } else { 1.0f32 - sy };
            out[h * dv + j] = bf16(normed * sigmoid);
        }
    }

    DecodeReference {
        conv_out,
        state_out,
        out,
    }
}

/// A shape-`[]` tensor, which the wrapper binds as a reference.
fn scalar_tensor(device: &metal::Device, data: &[f32], dtype: DType) -> Tensor {
    match dtype {
        DType::F32 => upload_f32(device, data, &[]),
        _ => upload_bf16(device, &bf16_bytes(data), &[]),
    }
}

struct DecodeCase {
    hk: usize,
    hv: usize,
    q_scale: f32,
    eps: f32,
    seed: u64,
}

fn gate_gdn_decode_step() -> Result<(), String> {
    // Qwen4's own head geometry: 16 key heads over 32 value heads, so two
    // value heads share each key head and `write_conv` is true for one of each
    // pair. `C = 2*HK*DK + HV*DV = 8192`.
    run_decode(
        &DecodeCase {
            hk: 16,
            hv: 32,
            q_scale: 0.088_388,
            eps: 1e-6,
            seed: 0,
        },
        "qwen4_gdn_decode_step",
    )
}

fn gate_gdn_decode_step_shared_keys() -> Result<(), String> {
    // `HK = 2` over `HV = 8` is the contract's other branch worth covering: four
    // value heads share one key head, so the Q and K simdgroups run four times
    // over the same `tq`/`tk` slots and `write_conv` is true only for
    // `hv % 4 == 0`. The first gate has `HV / HK = 2`, so it never exercises a
    // key head reused by more than two value heads, and it runs at `C = 8192`
    // where this runs at `C = 1536`.
    run_decode(
        &DecodeCase {
            hk: 2,
            hv: 8,
            q_scale: 0.088_388,
            eps: 1e-6,
            seed: 0,
        },
        "qwen4_gdn_decode_step_shared_keys",
    )
}

fn run_decode(case: &DecodeCase, name: &str) -> Result<(), String> {
    let DecodeCase {
        hk,
        hv,
        q_scale,
        eps,
        seed,
    } = *case;
    let dk = GDN_DK;
    let dv = GDN_DV;
    let channels = 2 * hk * dk + hv * dv;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let (spec, grid, threadgroup) = qwen4_decode::gdn_decode_step(hk, hv);

    let bf = |stream: u64, count: usize, scale: f32| -> Vec<f32> {
        operands(stream + 100 * seed, count, scale)
            .iter()
            .map(|&v| bf16(v))
            .collect()
    };
    let o = DecodeOperands {
        hk,
        hv,
        channels,
        qkv: bf(1, channels, 1.0),
        z: bf(2, hv * dv, 2.0),
        b_in: bf(3, hv, 1.5),
        a_in: bf(4, hv, 1.0),
        conv_state: bf(5, 3 * channels, 1.0),
        conv_w: bf(6, channels * GDN_TAPS, 0.6),
        q_scale: bf16(q_scale),
        // `A_log` in the checkpoint is the log of a positive rate, so the
        // reference draws it around zero and the gate's `exp(A_log)` lands in
        // (0.45, 2.2). Anything wider would let `g` underflow to zero and hide
        // a wrong decay behind a dead gate.
        a_log: bf(7, hv, 0.8),
        dt_bias: bf(8, hv, 0.5),
        state_in: (0..hv * dv * dk)
            .map(|i| operand(9 + 100 * seed, i, 0.25))
            .collect(),
        norm_w: operands(10 + 100 * seed, dv, 0.5)
            .iter()
            .map(|&v| bf16(1.0 + v))
            .collect(),
        eps,
    };

    let inputs = vec![
        upload_bf16(device, &bf16_bytes(&o.qkv), &[1, 1, channels]),
        upload_bf16(device, &bf16_bytes(&o.z), &[1, 1, hv * dv]),
        upload_bf16(device, &bf16_bytes(&o.b_in), &[1, 1, hv]),
        upload_bf16(device, &bf16_bytes(&o.a_in), &[1, 1, hv]),
        upload_bf16(device, &bf16_bytes(&o.conv_state), &[1, 3, channels]),
        upload_bf16(device, &bf16_bytes(&o.conv_w), &[channels, GDN_TAPS, 1]),
        scalar_tensor(device, &[o.q_scale], DType::BF16),
        upload_bf16(device, &bf16_bytes(&o.a_log), &[hv]),
        upload_bf16(device, &bf16_bytes(&o.dt_bias), &[hv]),
        upload_f32(device, &o.state_in, &[1, hv, dv, dk]),
        upload_bf16(device, &bf16_bytes(&o.norm_w), &[dv]),
        scalar_tensor(device, &[o.eps], DType::F32),
    ];
    let outputs = vec![
        Tensor::allocate(device, &[1, 3, channels], DType::BF16).map_err(|e| e.to_string())?,
        Tensor::allocate(device, &[1, hv, dv, dk], DType::F32).map_err(|e| e.to_string())?,
        Tensor::allocate(device, &[1, 1, hv * dv], DType::BF16).map_err(|e| e.to_string())?,
    ];
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &inputs, &outputs, grid, threadgroup)
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_conv: Vec<f32> = read_u16(&outputs[0].buffer, 3 * channels)
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect();
    let got_state = read_f32(&outputs[1].buffer, hv * dv * dk);
    let got_out: Vec<f32> = read_u16(&outputs[2].buffer, hv * dv)
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect();

    let want = decode_reference(&o);

    // `conv_out` is a pure shift of BF16 inputs, so it must match bit for bit.
    // Nothing in its path calls a transcendental.
    let mut conv_failures = 0usize;
    for (got, reference) in got_conv.iter().zip(&want.conv_out) {
        if got.to_bits() != reference.to_bits() {
            conv_failures += 1;
        }
    }

    // `state_out` is FP32 and carries `g`, whose `exp` differs from the host's
    // by up to one ULP. That is the only slack the state needs: measured over
    // 40 operand seeds at both geometries the worst gap was 6.0e-8 absolute,
    // which is 0.27 of this budget, and the smallest real break of the
    // recurrence moved it by 1.5e-5. `1e-6` relative plus `1e-7` absolute
    // separates the two by more than two orders of magnitude.
    const STATE_RELATIVE: f64 = 1e-6;
    const STATE_ABSOLUTE: f64 = 1e-7;
    let mut state_failures = 0usize;
    let mut worst_state = 0f64;
    let mut peak_state = 0f64;
    for (got, reference) in got_state.iter().zip(&want.state_out) {
        let got = *got as f64;
        let reference = *reference as f64;
        let error = (got - reference).abs();
        worst_state = worst_state.max(error);
        peak_state = peak_state.max(reference.abs());
        if !within(got, reference, STATE_RELATIVE, STATE_ABSOLUTE) {
            state_failures += 1;
        }
    }

    // `out` is BF16 and its path rounds to BF16 twice, at `ty` and again at
    // `normed`, so the one-ULP `g` slack can move it by two BF16 ULPs. Its
    // worst measured gap over 40 seeds at both geometries was 4.9e-4 absolute
    // at a peak of 4.4, and that element consumed 0.88 of a one-ULP budget, so
    // two BF16 ULPs relative (`2^-7`) plus `1e-4` absolute is the smallest
    // budget that holds: it leaves the baseline at 0.48 of budget. The smallest
    // real break, `v` scaled by 1.0001, moves `out` by 7.8e-3, which is 78
    // times the absolute slack, so the budget still separates the two.
    const OUT_RELATIVE: f64 = 2.0 * BF16_ULP;
    const OUT_ABSOLUTE: f64 = 1e-4;
    let mut out_failures = 0usize;
    let mut worst_out = 0f64;
    let mut peak_out = 0f64;
    for (got, reference) in got_out.iter().zip(&want.out) {
        let got = *got as f64;
        let reference = *reference as f64;
        let error = (got - reference).abs();
        worst_out = worst_out.max(error);
        peak_out = peak_out.max(reference.abs());
        if !within(got, reference, OUT_RELATIVE, OUT_ABSOLUTE) {
            out_failures += 1;
        }
    }

    let failures = conv_failures + state_failures + out_failures;
    let summary = format!(
        "HK={hk} HV={hv} DK={dk} DV={dv} C={channels}, conv_out {conv_failures} differing \
         (bit-exact required), state_out worst abs err {worst_state:.3e} of {peak_state:.3}, \
         out worst abs err {worst_out:.3e} of {peak_out:.3}"
    );
    if failures == 0 {
        println!("GATE PASS {name}, {summary}");
        Ok(())
    } else {
        Err(format!(
            "GATE FAIL {name}, {conv_failures} conv_out + {state_failures} state_out + \
             {out_failures} out elements outside tolerance, {summary}"
        ))
    }
}
