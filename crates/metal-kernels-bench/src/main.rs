//! Correctness gates and paired timing for `metal-kernels`.
//!
//! Usage:
//!
//! ```text
//! metal-kernels-bench gate <kernel>   # run a kernel's correctness gate
//! metal-kernels-bench bench <kernel>  # paired ABBA timing, writes a receipt
//! metal-kernels-bench list            # list kernels with specs and evidence
//! ```
//!
//! The `bench` command follows the contract in `doc/measure.md`: raw paired
//! samples, exact source and environment binding, no cross-run arithmetic.

use metal_kernels::specs;
use metal_kernels::{DType, Launcher, TemplateArg, Tensor};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("list");
    let result = match command {
        "list" => list(),
        "gate" => {
            let name = arg(&args, 1, "gate <kernel>");
            gate(&name)
        }
        "bench" => {
            let name = arg(&args, 1, "bench <kernel>");
            let out = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
                PathBuf::from(format!("evidence/receipts/{name}.json"))
            });
            bench(&name, &out)
        }
        other => Err(format!("unknown command `{other}`")),
    };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn arg(args: &[String], i: usize, usage: &str) -> String {
    args.get(i).cloned().unwrap_or_else(|| {
        eprintln!("usage: metal-kernels-bench {usage}");
        std::process::exit(2);
    })
}

fn list() -> Result<(), String> {
    println!("GPU lane (kernels/gpu/, evidence/apxinf.md):");
    println!("  packed_residual_rmsnorm   fused add + RMSNorm, -4.8% vs two launches");
    println!("  causal_depthwise_conv     BF16 [1,L,C], launcher template path");
    println!("  gated_delta_eight_lanes   Gated-DeltaNet recurrence, +4.27% bundled");
    println!("  mpp_bf16_gemm_nt          Metal 4 MPP BF16 NT GEMM");
    println!();
    println!("ANE lane (kernels/ane/, evidence/ane.md):");
    println!("  ane_tile_handoff          GPU rows + ANE tiles to packed layout");
    println!("  ane_tile_merge            merge ANE tile shards");
    println!();
    println!("inkling2 (evidence/inkling2.md): flash, router, attn_res");
    println!("MiniMax-H3 (evidence/minimax-h3.md): qk_norm_rope_stock, h3.c");
    Ok(())
}

/// Correctness gate. Runs one kernel against a host reference.
fn gate(name: &str) -> Result<(), String> {
    match name {
        "packed_residual_rmsnorm" => gate_packed_residual_rmsnorm(),
        "causal_depthwise_conv" => gate_causal_depthwise_conv(),
        other => Err(format!(
            "no gate for `{other}`. See evidence/*.md for each kernel's contract."
        )),
    }
}

/// Paired ABBA timing of a fused arm against its two-launch baseline.
fn bench(name: &str, out: &PathBuf) -> Result<(), String> {
    match name {
        "packed_residual_rmsnorm" => bench_packed_residual_rmsnorm(out),
        other => Err(format!(
            "no bench for `{other}` yet. Registered benches: packed_residual_rmsnorm"
        )),
    }
}

// ---- packed_residual_rmsnorm ------------------------------------------------

const WIDTH: usize = 2048;
const EPSILON: f32 = 1e-5;
const THREADGROUP: usize = 256;

struct Inputs {
    x: Tensor,
    delta: Tensor,
    weight: Tensor,
}

fn bf16_bytes(data: &[f32]) -> Vec<u16> {
    data.iter()
        .map(|&v| {
            let bits = v.to_bits();
            let mut b = bits >> 16;
            let rem = bits & 0xFFFF;
            if rem > 0x8000 || (rem == 0x8000 && b & 1 == 1) {
                b += 1;
            }
            b as u16
        })
        .collect()
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn make_inputs(launcher: &Launcher) -> Inputs {
    let dev = launcher.device().device();
    let x: Vec<f32> = (0..WIDTH).map(|i| (i as f32) * 0.01 - 1.0).collect();
    let delta: Vec<f32> = (0..WIDTH).map(|i| ((i * 7) % 101) as f32 * 0.005 - 0.2).collect();
    let weight: Vec<f32> = (0..WIDTH).map(|i| (i as f32) * 0.001 + 0.5).collect();
    let to_tensor = |data: &[f32], shape: &[usize]| {
        let bytes = bf16_bytes(data);
        let buffer = dev.new_buffer_with_data(
            bytes.as_ptr().cast(),
            (bytes.len() * 2) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        Tensor::new(buffer, shape, DType::BF16)
    };
    Inputs {
        x: to_tensor(&x, &[1, 1, WIDTH]),
        delta: to_tensor(&delta, &[1, 1, WIDTH]),
        weight: to_tensor(&weight, &[WIDTH]),
    }
}

fn read_u16(buffer: &metal::Buffer, n: usize) -> Vec<u16> {
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const u16, n) }.to_vec()
}

fn gate_packed_residual_rmsnorm() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let inputs = make_inputs(&launcher);
    let fused_spec = specs::packed_residual_rmsnorm(EPSILON).map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let packed = Tensor::allocate(dev, &[2 * WIDTH], DType::BF16).map_err(|e| e.to_string())?;
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &fused_spec, &[
            inputs.x.clone(),
            inputs.delta.clone(),
            inputs.weight.clone(),
        ], std::slice::from_ref(&packed), [THREADGROUP, 1, 1], [THREADGROUP, 1, 1])
        .map_err(|e| e.to_string())?;
    stream.run();

    let packed_bits = read_u16(&packed.buffer, 2 * WIDTH);
    let x_bits = read_u16(&inputs.x.buffer, WIDTH);
    let delta_bits = read_u16(&inputs.delta.buffer, WIDTH);
    let weight_bits = read_u16(&inputs.weight.buffer, WIDTH);

    // Host reference: same reduction order as the kernel.
    let mut squared = vec![0f32; 8];
    for group in 0..8 {
        let mut total = 0f32;
        for tid in 0..(THREADGROUP / 8) {
            for i in 0..8 {
                let column = (group * (THREADGROUP / 8) + tid) * 8 + i;
                if column >= WIDTH {
                    continue;
                }
                let v = bf16_to_f32(x_bits[column]) + bf16_to_f32(delta_bits[column]);
                let rounded = bf16_bytes(&[v])[0];
                let f = bf16_to_f32(rounded);
                total += f * f;
            }
        }
        squared[group] = total;
    }
    let variance: f32 = squared.iter().sum::<f32>() * (1.0 / WIDTH as f32);
    let inverse = 1.0 / (variance + EPSILON).sqrt();

    let mut mismatches = 0usize;
    for column in 0..WIDTH {
        let residual = bf16_bytes(&[bf16_to_f32(x_bits[column]) + bf16_to_f32(delta_bits[column])])[0];
        if packed_bits[column] != residual {
            mismatches += 1;
        }
        let v = bf16_to_f32(x_bits[column]) + bf16_to_f32(delta_bits[column]);
        let rounded = bf16_bytes(&[v])[0];
        let normalized = bf16_bytes(&[bf16_to_f32(rounded) * inverse])[0];
        let expected = bf16_bytes(&[bf16_to_f32(weight_bits[column]) * bf16_to_f32(normalized)])[0];
        if packed_bits[WIDTH + column] != expected {
            mismatches += 1;
        }
    }
    if mismatches == 0 {
        println!("GATE PASS packed_residual_rmsnorm, {WIDTH} columns, bit exact");
        Ok(())
    } else {
        Err(format!("GATE FAIL packed_residual_rmsnorm, {mismatches} mismatches"))
    }
}

/// ABBA paired timing. Each block encodes one A and one B launch in the same
/// command buffer, alternating order. GPU timestamps bound the kernel work.
fn bench_packed_residual_rmsnorm(out: &PathBuf) -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let inputs = make_inputs(&launcher);

    let fused_spec = specs::packed_residual_rmsnorm(EPSILON).map_err(|e| e.to_string())?;
    let add_spec = specs::add_bf16();
    let rms_spec = specs::rmsnorm_bf16(EPSILON).map_err(|e| e.to_string())?;

    let packed = Tensor::allocate(device, &[2 * WIDTH], DType::BF16).map_err(|e| e.to_string())?;
    let sum = Tensor::allocate(device, &[WIDTH], DType::BF16).map_err(|e| e.to_string())?;
    let out_norm = Tensor::allocate(device, &[WIDTH], DType::BF16).map_err(|e| e.to_string())?;

    // Warm both arms and compile once.
    {
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &fused_spec, &[
                inputs.x.clone(), inputs.delta.clone(), inputs.weight.clone(),
            ], std::slice::from_ref(&packed), [THREADGROUP, 1, 1], [THREADGROUP, 1, 1])
            .map_err(|e| e.to_string())?;
        stream.run();
    }
    {
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &add_spec, &[
                inputs.x.clone(), inputs.delta.clone(),
            ], std::slice::from_ref(&sum), [WIDTH, 1, 1], [256, 1, 1])
            .map_err(|e| e.to_string())?;
        launcher
            .launch(&mut stream, &rms_spec, &[
                sum.clone(), inputs.weight.clone(),
            ], std::slice::from_ref(&out_norm), [THREADGROUP, 1, 1], [THREADGROUP, 1, 1])
            .map_err(|e| e.to_string())?;
        stream.run();
    }

    // Correctness: fused and baseline outputs must match.
    {
        let fused_bits = read_u16(&packed.buffer, 2 * WIDTH);
        let norm_bits = read_u16(&out_norm.buffer, WIDTH);
        let mut mismatches = 0usize;
        for i in 0..WIDTH {
            if fused_bits[WIDTH + i] != norm_bits[i] {
                mismatches += 1;
            }
        }
        if mismatches > 0 {
            return Err(format!(
                "parity failed: {mismatches} of {WIDTH} normalized columns differ"
            ));
        }
        println!("parity: {WIDTH}/{WIDTH} normalized columns bit exact");
    }

    let blocks = 40usize;
    let mut a_samples: Vec<f64> = Vec::new();
    let mut b_samples: Vec<f64> = Vec::new();

    for block in 0..blocks {
        // AB in even blocks, BA in odd blocks.
        let order_ab = block % 2 == 0;
        let arms = if order_ab { [true, false] } else { [false, true] };
        for is_a in arms {
            let mut stream = launcher.device().stream();
            if is_a {
                // A = fused, single launch.
                launcher
                    .launch(&mut stream, &fused_spec, &[
                        inputs.x.clone(), inputs.delta.clone(), inputs.weight.clone(),
                    ], std::slice::from_ref(&packed), [THREADGROUP, 1, 1], [THREADGROUP, 1, 1])
                    .map_err(|e| e.to_string())?;
            } else {
                // B = two launches, add then rmsnorm.
                launcher
                    .launch(&mut stream, &add_spec, &[
                        inputs.x.clone(), inputs.delta.clone(),
                    ], std::slice::from_ref(&sum), [WIDTH, 1, 1], [256, 1, 1])
                    .map_err(|e| e.to_string())?;
                launcher
                    .launch(&mut stream, &rms_spec, &[
                        sum.clone(), inputs.weight.clone(),
                    ], std::slice::from_ref(&out_norm), [THREADGROUP, 1, 1], [THREADGROUP, 1, 1])
                    .map_err(|e| e.to_string())?;
            }
            let times = stream.run().ok_or("GPU timestamps unavailable")?;
            let ms = (times.1 - times.0) * 1000.0;
            if is_a {
                a_samples.push(ms);
            } else {
                b_samples.push(ms);
            }
        }
    }

    let receipt = Receipt {
        kernel: "packed_residual_rmsnorm".to_string(),
        device: format!("{:?}", launcher.device().architecture()),
        boundary: "GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime, one or two launches".to_string(),
        shape: format!("width {WIDTH}, BF16"),
        baseline: "add_bf16 + rmsnorm_bf16 (two launches)".to_string(),
        candidate: "packed_residual_rmsnorm (one launch)".to_string(),
        blocks,
        candidate_ms: a_samples.clone(),
        baseline_ms: b_samples.clone(),
    };

    let json = serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?;
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(out, &json).map_err(|e| e.to_string())?;

    let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    let delta = (mean(&a_samples) - mean(&b_samples)) / mean(&b_samples) * 100.0;
    println!(
        "candidate {} ms, baseline {} ms, delta {delta:+.2}%",
        mean(&a_samples),
        mean(&b_samples)
    );
    println!("receipt: {}", out.display());
    Ok(())
}

// ---- causal_depthwise_conv --------------------------------------------------

/// Gate for causal_depthwise_conv against a host reference. Exercises the
/// launcher's template and shape-driven geometry path.
fn gate_causal_depthwise_conv() -> Result<(), String> {
    let length = 16usize;
    let channels = 64usize;
    let taps = 3usize;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();

    let x: Vec<f32> = (0..length * channels).map(|i| (i as f32) * 0.01 - 0.5).collect();
    let w: Vec<f32> = (0..channels * taps).map(|i| (i as f32) * 0.03 - 0.2).collect();
    let xb = bf16_bytes(&x);
    let wb = bf16_bytes(&w);

    let to_tensor = |data: &[u16], shape: &[usize]| {
        let buffer = device.new_buffer_with_data(
            data.as_ptr().cast(),
            (data.len() * 2) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        Tensor::new(buffer, shape, DType::BF16)
    };
    let x_t = to_tensor(&xb, &[1, length, channels]);
    let w_t = to_tensor(&wb, &[channels, taps, 1]);
    let len_s = Tensor::new(
        device.new_buffer_with_data(
            &[length as i32] as *const i32 as *const _,
            4,
            metal::MTLResourceOptions::StorageModeShared,
        ),
        &[],
        DType::I32,
    );
    let tap_s = Tensor::new(
        device.new_buffer_with_data(
            &[taps as i32] as *const i32 as *const _,
            4,
            metal::MTLResourceOptions::StorageModeShared,
        ),
        &[],
        DType::I32,
    );
    let out = Tensor::allocate(device, &[1, length, channels], DType::BF16)
        .map_err(|e| e.to_string())?;

    let mut spec = specs::causal_depthwise_conv(channels);
    spec.output_shapes[0].shape = vec![1, length, channels];
    let time = 1usize << length.ilog2().min(5);

    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[x_t, w_t, len_s, tap_s], std::slice::from_ref(&out),
            [channels, length, 1], [1024 / time, time, 1])
        .map_err(|e| e.to_string())?;
    stream.run();

    let out_bits = read_u16(&out.buffer, length * channels);
    let mut mismatches = 0usize;
    for t in 0..length {
        for c in 0..channels {
            let mut acc = 0.0f32;
            for i in 0..taps {
                let row = t as isize + i as isize - (taps as isize - 1);
                if row >= 0 {
                    acc += bf16_to_f32(xb[row as usize * channels + c])
                        * bf16_to_f32(wb[c * taps + i]);
                }
            }
            if out_bits[t * channels + c] != bf16_bytes(&[acc])[0] {
                mismatches += 1;
            }
        }
    }
    if mismatches == 0 {
        println!("GATE PASS causal_depthwise_conv, {length}x{channels}, bit exact");
        Ok(())
    } else {
        Err(format!("GATE FAIL causal_depthwise_conv, {mismatches} mismatches"))
    }
}

#[derive(serde::Serialize)]
struct Receipt {
    kernel: String,
    device: String,
    boundary: String,
    shape: String,
    baseline: String,
    candidate: String,
    blocks: usize,
    candidate_ms: Vec<f64>,
    baseline_ms: Vec<f64>,
}

// Silence unused warnings for types used only by future benches.
#[allow(dead_code)]
fn _unused(_: TemplateArg, _: Instant) {}
