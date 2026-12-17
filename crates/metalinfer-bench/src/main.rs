//! Correctness gates and paired timing for `metalinfer`.
//!
//! Usage:
//!
//! ```text
//! metalinfer-bench gate <kernel|all>        # run one or all correctness gates
//! metalinfer-bench bench <kernel>           # paired ABBA timing, writes a receipt
//! metalinfer-bench power-loop <k> <seconds> # steady load for a power sampler
//! metalinfer-bench list                     # list kernels with specs and evidence
//! ```
//!
//! The `bench` command follows the contract in `doc/measure.md`: raw paired
//! samples, exact source and environment binding, no cross-run arithmetic.
//! The `power-loop` command is the load generator that `tools/power_bench.py`
//! brackets with `tools/power.py`; see the "Power receipts" section of that
//! doc.

mod batch;
mod fp8;
mod gdn;
mod greedy;
mod hybrid;
mod moe;
mod nucleus;
mod prepare;
mod rope;

use metalinfer::shapes::{self, inkling2 as ik};
use metalinfer::specs;
use metalinfer::{DType, KernelSpec, Launcher, TemplateArg, Tensor};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("list");
    let result = match command {
        "list" => list(),
        "batch-samples" => batch::run(),
        "bindings-samples" => batch::bindings(),
        "prepare-samples" => prepare::run(false),
        "shared-samples" => prepare::run(true),
        "gate" => {
            let name = arg(&args, 1, "gate <kernel|all>");
            gate(&name)
        }
        "bench" => {
            let name = arg(&args, 1, "bench <kernel>");
            let out = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
                PathBuf::from(format!("evidence/receipts/{name}.json"))
            });
            bench(&name, &out)
        }
        "power-loop" => {
            let name = arg(&args, 1, "power-loop <kernel> <seconds>");
            match arg(&args, 2, "power-loop <kernel> <seconds>").parse::<f64>() {
                Ok(seconds) => power_loop(&name, seconds),
                Err(_) => Err("seconds must be a number".to_string()),
            }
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
        eprintln!("usage: metalinfer-bench {usage}");
        std::process::exit(2);
    })
}

fn list() -> Result<(), String> {
    println!("MetalInfer Kernel & Bench Catalog (GPU, ANE, NAX header-only)");
    println!();
    println!("Lanes:");
    println!("  apxinf / general GPU (evidence/apxinf.md):  packed_residual_rmsnorm, causal_depthwise_conv,");
    println!("    gdn_fused_prep, gated_delta_eight_lanes, interleaved_qk_norm_rope, mpp_bf16_gemm_nt,");
    println!("    layer_norm_modulate_4096, gated_residual_layer_norm_modulate_4096, f16/q4 decode & Steel GEMM");
    println!("  inkling2 (evidence/inkling2.md):            moe_slot_plan_m4 / moe_slot_m4_qmv[_swiglu],");
    println!("    multirow_gemv_bf16 / qkv3 / router16, q8_screen_*, xattn_pass1_rows / pass2[_gate],");
    println!("    sample_gumbel_p1 / argmax_p2, sample_topkp_*, markov_*, accept_len, loopmix_*,");
    println!("    prefill_residual_rms, moe_swiglu_scaled, l2_clip_fused, attn_res, nax_full_attention");
    println!("  minimax-h3 (evidence/minimax-h3.md):        h3_qkv_rope_bf16_coop, h3_gate_adaln_bf16_exact_simd,");
    println!("    h3_gate_adaln_quantize_int8, h3_quantize_bf16_int8_rows,");
    println!("  local weights (evidence/checkpoints.md):   bf16_moe / block_fp8_moe, moe_affine_q4,");
    println!("    hyper_read, moe_router_softmax_topk, moe_router_sigmoid_topk,");
    println!("    moe_combine_shared, qsa_indexer_scores,");
    println!("    gdn_decode_step, swiglu_gemv, sample_radix_*, sample_nucleus_*");
    println!("  paged attention (evidence/pytorch-mps.md):  paged_kv_write (in-place), paged_attention_decode");
    println!("  ANE boundary (evidence/ane.md):             ane_tile_handoff, ane_tile_merge");
    println!();
    println!("Rust correctness gates ({} total, run `metalinfer-bench gate <name|all>`):", GATES.len());
    for (name, _) in GATES {
        println!("  {name}");
    }
    println!();
    println!("Registered Rust paired ABBA benches (`metalinfer-bench bench <name>`):");
    println!("  packed_residual_rmsnorm, multirow_gemv_qkv3");
    println!();
    println!("Registered power-loop targets (`metalinfer-bench power-loop <name> <seconds>`):");
    println!("  packed_residual_rmsnorm, multirow_gemv_qkv3, moe_slot_plan_m4,");
    println!("  xattn_verify, sample_gumbel_gpu");
    Ok(())
}

type Gate = fn() -> Result<(), String>;

const GATES: &[(&str, Gate)] = &[
    ("packed_residual_rmsnorm", gate_packed_residual_rmsnorm),
    ("causal_depthwise_conv", gate_causal_depthwise_conv),
    ("split_qk_norm_rope", rope::gate),
    ("gdn_input_gemv", gdn::gate_projections),
    ("gdn_decode_step", gdn::gate),
    ("swiglu_gemv", gate_swiglu_gemv),
    ("gated_delta_prefill", gdn::gate_prefill),
    ("gdn_prefill_inputs", gdn::gate_inputs),
    ("gdn_output", gdn::gate_output),
    ("moe_slot_plan_m4", gate_moe_slot_plan_m4),
    ("moe_slot_m4_qmv", moe::gate),
    ("moe_affine_q4", moe::gate_affine),
    ("block_fp8_moe", fp8::gate),
    ("bf16_moe", fp8::gate_bf16),
    ("hyper_read", hybrid::hyper),
    ("moe_router_softmax_topk", hybrid::router),
    ("moe_router_sigmoid_topk", hybrid::sigmoid_router),
    ("moe_combine_shared", hybrid::combine_shared),
    ("qsa_indexer_scores", hybrid::indexer),
    ("qsa_block_mask", hybrid::block_mask),
    ("qsa_prep_qk", hybrid::prep_qk),
    ("qsa_decode_scores", hybrid::decode_scores),
    ("qsa_gated_attention", hybrid::attention),
    ("greedy_head", greedy::gate),
    ("multirow_gemv_bf16", gate_multirow_gemv_bf16),
    ("multirow_gemv_qkv3", gate_multirow_gemv_qkv3),
    ("sample_nucleus", nucleus::gate_sample_nucleus),
    ("sample_radix", nucleus::gate_sample_radix),
    ("sample_gumbel_gpu", gate_sample_gumbel_gpu),
    ("sample_topkp_collect", gate_sample_topkp_collect),
    ("sample_topk_blocks", gate_sample_topk_blocks),
    ("sample_topkp_select", gate_sample_topkp_select),
    ("sample_topkp_merge", gate_sample_topkp_merge),
    ("xattn_verify", gate_xattn_verify),
    ("accept_len", gate_accept_len),
    ("l2_clip_fused", gate_l2_clip_fused),
    ("moe_swiglu_scaled", gate_moe_swiglu_scaled),
    ("attn_res", gate_attn_res),
    ("h3_gate_adaln_bf16", gate_h3_gate_adaln_bf16),
    ("h3_qkv_rope_bf16", gate_h3_qkv_rope_bf16),
    ("h3_gate_adaln_quantize_int8", gate_h3_gate_adaln_quantize_int8),
    ("h3_quantize_bf16_int8_rows", gate_h3_quantize_bf16_int8_rows),
    ("paged_kv_write", gate_paged_kv_write),
    ("paged_attention_decode", gate_paged_attention_decode),
];

fn gate(name: &str) -> Result<(), String> {
    if name == "all" {
        for (kernel, run) in GATES {
            run().map_err(|e| format!("{kernel}: {e}"))?;
        }
        println!("All {} correctness gates passed.", GATES.len());
        return Ok(());
    }
    let (_, run) = GATES.iter().find(|(kernel, _)| *kernel == name)
        .ok_or_else(|| format!("no gate for `{name}`. Run `metalinfer-bench list` to see available gates."))?;
    run()
}

/// Paired ABBA timing of a candidate arm against its baseline.
fn bench(name: &str, out: &PathBuf) -> Result<(), String> {
    match name {
        "packed_residual_rmsnorm" => bench_packed_residual_rmsnorm(out),
        "multirow_gemv_qkv3" => bench_multirow_gemv_qkv3(out),
        other => Err(format!(
            "no bench for `{other}` yet. Registered benches: packed_residual_rmsnorm, multirow_gemv_qkv3"
        )),
    }
}

// ---- packed_residual_rmsnorm ------------------------------------------------

const WIDTH: usize = shapes::PACKED_RMS_WIDTH;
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

fn launch_gate(
    launcher: &Launcher,
    (spec, grid, group): (KernelSpec, [usize; 3], [usize; 3]),
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, String> {
    let outputs = spec
        .output_shapes
        .iter()
        .map(|out| Tensor::allocate(launcher.device().device(), &out.shape, out.dtype))
        .collect::<metalinfer::Result<Vec<_>>>()
        .map_err(|e| e.to_string())?;
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, inputs, &outputs, grid, group)
        .map_err(|e| e.to_string())?;
    stream
        .run()
        .ok_or_else(|| format!("{} launch failed", spec.name))?;
    Ok(outputs)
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

// ---- Inkling-2 Tier-1 gates & paired bench ----------------------------------

fn read_u32(buffer: &metal::Buffer, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const u32, n) }.to_vec()
}

fn read_i32(buffer: &metal::Buffer, n: usize) -> Vec<i32> {
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const i32, n) }.to_vec()
}

fn read_f32(buffer: &metal::Buffer, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const f32, n) }.to_vec()
}

fn upload_u32(device: &metal::Device, data: &[u32], shape: &[usize]) -> Tensor {
    let buffer = device.new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    Tensor::new(buffer, shape, DType::U32)
}

fn upload_i32(device: &metal::Device, data: &[i32], shape: &[usize]) -> Tensor {
    let buffer = device.new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    Tensor::new(buffer, shape, DType::I32)
}

fn upload_f32(device: &metal::Device, data: &[f32], shape: &[usize]) -> Tensor {
    let buffer = device.new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    Tensor::new(buffer, shape, DType::F32)
}

fn upload_bf16(device: &metal::Device, bits: &[u16], shape: &[usize]) -> Tensor {
    let buffer = device.new_buffer_with_data(
        bits.as_ptr().cast(),
        std::mem::size_of_val(bits) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    Tensor::new(buffer, shape, DType::BF16)
}

fn gate_moe_swiglu_scaled() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|err| err.to_string())?;
    let device = launcher.device().device();
    let indices = [2_u32, 0, 2, 1, 0, 1, 1, 2];
    let scales = [0.5_f32, 2.0, 3.0];
    let width = 1152;
    let pairs = indices.len();
    let values: Vec<f32> = (0..pairs * width * 2)
        .map(|index| ((index * 17 % 131) as f32 - 65.0) / 16.0)
        .collect();
    let inputs = [
        upload_f32(device, &values, &[pairs, width * 2]),
        upload_u32(device, &indices, &[pairs]),
        upload_f32(device, &scales, &[scales.len()]),
        upload_f32(device, &[0.5], &[1]),
        upload_f32(device, &[4.0], &[1]),
        upload_f32(device, &[25.0], &[1]),
    ];
    let mut max_error = 0.0_f64;
    for scaled in [false, true] {
        let (spec, grid, group) = specs::moe_swiglu_scaled(DType::F32, pairs, width, scaled);
        let output = Tensor::allocate(device, &[pairs, width], DType::F32)
            .map_err(|err| err.to_string())?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, std::slice::from_ref(&output), grid, group)
            .map_err(|err| err.to_string())?;
        stream.run();
        let actual = read_f32(&output.buffer, pairs * width);
        for (index, &got) in actual.iter().enumerate() {
            let expert = indices[index / width] as usize;
            let factor = if scaled { f64::from(scales[expert]) * 0.5 } else { 1.0 };
            let gate = f64::from(values[2 * index]) * factor;
            let up = f64::from(values[2 * index + 1]) * factor;
            let expected = (gate / 4.0).tanh() * 4.0 / (1.0 + (-gate).exp())
                * (up / 25.0).tanh() * 25.0;
            let error = (f64::from(got) - expected).abs();
            if !got.is_finite() || error > 1e-5 {
                return Err(format!("moe_swiglu_scaled scaled={scaled} index={index}: {got} != {expected}"));
            }
            max_error = max_error.max(error);
        }
    }
    let tiled = [
        upload_bf16(device, &bf16_bytes(&values.repeat(8)), &[pairs * 8, width * 2]),
        upload_u32(device, &indices.repeat(8), &[pairs * 8]),
        upload_f32(device, &scales, &[scales.len()]),
        upload_f32(device, &[0.5], &[1]),
        upload_f32(device, &[4.0], &[1]),
        upload_f32(device, &[25.0], &[1]),
    ];
    for scaled in [false, true] {
        let run = |rows| -> Result<Vec<u16>, String> {
            let (spec, grid, group) = specs::moe_swiglu_scaled(DType::BF16, rows, width, scaled);
            let output = Tensor::allocate(device, &[rows, width], DType::BF16)
                .map_err(|err| err.to_string())?;
            let mut stream = launcher.device().stream();
            launcher
                .launch(&mut stream, &spec, &tiled, std::slice::from_ref(&output), grid, group)
                .map_err(|err| err.to_string())?;
            stream.run();
            Ok(read_u16(&output.buffer, rows * width))
        };
        if run(pairs * 8)? != run(pairs)?.repeat(8) {
            return Err(format!("moe_swiglu_scaled BF16 prefill differs from scalar, scaled={scaled}"));
        }
    }
    println!("PASS moe_swiglu_scaled: BF16 prefill matches scalar, F32 max absolute error {max_error:.3e}");
    Ok(())
}

fn gate_attn_res() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|err| err.to_string())?;
    let device = launcher.device().device();
    let (rows, width, group) = (3_usize, 2304_usize, 256_usize);
    let scale = 1.0 / (width as f32).sqrt();
    let mut max_error = 0.0_f64;
    for (blocks, queries) in [(1, 4), (2, 3), (3, 1), (4, 3)] {
        let sources: Vec<Vec<f32>> = (0..=blocks)
            .map(|source| (0..rows * width)
                .map(|index| (((source + 3) * index + 11 * source) % 79) as f32 / 64.0 - 0.6)
                .collect())
            .collect();
        let query: Vec<f32> = (0..queries * width)
            .map(|index| ((index * 29 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let mut inputs: Vec<_> = sources.iter()
            .map(|source| upload_f32(device, source, &[rows, width]))
            .collect();
        inputs.push(upload_f32(device, &query, &[queries, width]));
        inputs.push(upload_f32(device, &[scale], &[1]));
        let spec = specs::attn_res(blocks, queries, width, rows, group, true);
        let output = Tensor::allocate(device, &[1, rows, queries, width], DType::F32)
            .map_err(|err| err.to_string())?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(
                &mut stream, &spec, &inputs, std::slice::from_ref(&output),
                [rows * group, 1, 1], [group, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        stream.run();
        let actual = read_f32(&output.buffer, rows * queries * width);
        for row in 0..rows {
            for (query_id, vector) in query.chunks_exact(width).enumerate() {
                let weights: Vec<f64> = sources.iter().map(|source| {
                    let dot = source[row * width..].iter().zip(vector)
                        .map(|(&input, &coefficient)| f64::from(input) * f64::from(coefficient))
                        .sum::<f64>();
                    (dot * f64::from(scale)).exp()
                }).collect();
                let total: f64 = weights.iter().sum();
                for column in 0..width {
                    let expected = sources.iter().zip(&weights)
                        .map(|(source, weight)| f64::from(source[row * width + column]) * weight)
                        .sum::<f64>() / total;
                    let got = actual[(row * queries + query_id) * width + column];
                    let error = (f64::from(got) - expected).abs();
                    if !got.is_finite() || !expected.is_finite() || error > 1e-5 {
                        return Err(format!("attn_res blocks={blocks} row={row} query={query_id} column={column}: {got} != {expected}"));
                    }
                    max_error = max_error.max(error);
                }
            }
        }
    }
    println!("PASS attn_res: 2 to 5 streams, max absolute error {max_error:.3e}");
    Ok(())
}

fn gate_l2_clip_fused() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|err| err.to_string())?;
    let device = launcher.device().device();
    let tau = [0.75_f32, 1.0, 1.25];
    let batch = 2;
    let length = tau.len();
    let threshold = 2.0_f32;
    let mut max_error = 0.0_f32;
    for (width, heads, full) in [(16, 24, true), (128, 24, true), (128, 8, false)] {
        let rows = batch * length * heads;
        let pitch = width + 8;
        let values: Vec<f32> = (0..rows * pitch)
            .map(|index| {
                let amplitude = if index / pitch % 2 == 0 { 0.01 } else { 1.0 };
                ((index * 17 % 29) as f32 - 14.0) * amplitude
            })
            .collect();
        let scales: Vec<f32> = (0..if full { heads * width } else { 1 })
            .map(|index| 0.5 + (index % 19) as f32 / 16.0)
            .collect();
        let shape = [batch, length, heads, width];
        let mut input = upload_f32(device, &values, &[batch, length, heads, pitch]);
        input.shape[3] = width;
        let inputs = [
            input,
            upload_f32(device, &scales, &[scales.len()]),
            upload_f32(device, &[threshold], &[1]),
            upload_f32(device, &tau, &[length]),
        ];
        let spec = specs::l2_clip_fused(width, heads, length, batch, width == 128, full);
        let output = Tensor::allocate(device, &shape, DType::F32).map_err(|err| err.to_string())?;
        let threads = rows * if width == 128 { 32 } else { 1 };
        let mut stream = launcher.device().stream();
        launcher
            .launch(
                &mut stream, &spec, &inputs, std::slice::from_ref(&output),
                [threads, 1, 1], [threads.min(256), 1, 1],
            )
            .map_err(|err| err.to_string())?;
        stream.run();
        let actual = read_f32(&output.buffer, rows * width);
        for row in 0..rows {
            let scaled = |column: usize| {
                let scale = if full { (row % heads) * width + column } else { 0 };
                f64::from(values[row * pitch + column]) * f64::from(scales[scale])
            };
            let norm = (0..width).map(|column| scaled(column).powi(2)).sum::<f64>().sqrt();
            let factor = (f64::from(threshold) / (norm + 1e-6)).min(1.0)
                * f64::from(tau[(row / heads) % length]);
            for column in 0..width {
                let expected = (scaled(column) * factor) as f32;
                let got = actual[row * width + column];
                let error = (got - expected).abs();
                if !got.is_finite() || error > 1e-5 {
                    return Err(format!(
                        "l2_clip_fused D={width} full={full} row={row} column={column}: {got} != {expected}"
                    ));
                }
                max_error = max_error.max(error);
            }
        }
    }
    println!("PASS l2_clip_fused: 3 strided F32 cases, max absolute error {max_error:.3e}");
    Ok(())
}

fn gate_swiglu_gemv() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let mut sample: Vec<u16> = (0..384u16)
        .map(|i| ((i & 1) << 15) | ((112 + (i % 16)) << 7) | (i % 128))
        .collect();
    sample[383] = 0;
    let planes = launch_gate(
        &launcher,
        specs::lossless_bf16_pack(3),
        &[upload_bf16(dev, &sample, &[3, 128])],
    )?;
    if read_u32(&planes[0].buffer, 1)[0] != 0x83028100
        || read_u32(&planes[1].buffer, 1)[0] != 0x76543210
        || read_u32(&planes[2].buffer, 3) != [112, 112, 256] {
        return Err("BF16 pack layout or raw group marker".into());
    }
    let mut gate = vec![112u16 << 7; 512];
    let mut up = vec![117u16 << 7; 512];
    gate[134] = 1;
    up[0] = 0x8000;
    up[511] = 0x7fc1;
    let inputs = [upload_bf16(dev, &gate, &[2, 256]), upload_bf16(dev, &up, &[2, 256])];
    let mut planes = launch_gate(&launcher, specs::lossless_bf16_pack_pair(256, 2), &inputs)?;
    let bases = planes.pop().unwrap();
    if read_u32(&bases.buffer, 8) != [112, 256, 256, 117, 112, 112, 117, 256] {
        return Err("BF16 packed rows must alternate gate and up".into());
    }
    let ranks = upload_u32(dev, &[0, 1, 2, 2, 2, 2, 2, 3], &[8]);
    let [gate_tensor, up_tensor] = inputs;
    let raw = launch_gate(
        &launcher, specs::lossless_bf16_compact(256, 2, true, 3),
        &[gate_tensor, up_tensor, bases, ranks],
    )?;
    if read_u32(&raw[0].buffer, 8) != [112, 256, 257, 117, 112, 112, 117, 258]
        || read_u16(&raw[1].buffer, 384) != [&gate[128..256], &up[..128], &up[384..]].concat() {
        return Err("BF16 raw descriptors or uncompressed bits mismatch".into());
    }
    for (paired, k, n) in [(false, 256, 37), (true, 256, 37), (true, 2048, 512)] {
        let mut w = vec![0.125; n * k];
        let mut x = vec![0.0; k];
        x[k - 1] = 1.;
        let mut expected = vec![];
        for (i, row) in w.chunks_mut(k).enumerate() {
            if i % 3 == 0 {
                row[k - 2] = 0.; // Uncompressed group, including the final element.
                row[k - 1] = 2.;
            } else {
                row[k - 1] = -1.5;
            }
            expected.push(row[k - 1] * if paired { 16. } else { 1. });
        }
        let gate = bf16_bytes(&vec![16.; n * k]);
        let up = bf16_bytes(&w);
        let packed = metalinfer::LosslessBf16::new(
            k, if paired { &gate } else { &up }, paired.then_some(up.as_slice()),
        ).map_err(|e| e.to_string())?;
        let mut inputs = Vec::from(packed.upload(dev));
        inputs.push(upload_bf16(dev, &bf16_bytes(&x), &[1, k]));
        let out = launch_gate(&launcher, packed.spec(1), &inputs)?;
        if read_u16(&out[0].buffer, n) != bf16_bytes(&expected) {
            return Err(format!("lossless projection mismatch, paired={paired}"));
        }
        let w = upload_bf16(dev, &up, &[n, k]);
        let g = upload_bf16(dev, &gate, &[n, k]);
        let projections = metalinfer::PreparedBf16::prepare_many(
            &launcher, &[(&g, None), if paired { (&g, Some(&w)) } else { (&w, None) }],
        ).map_err(|e| e.to_string())?;
        let mut bound = Vec::from(projections[1].buffers().clone());
        bound.push(upload_bf16(dev, &bf16_bytes(&x), &[1, k]));
        let out = launch_gate(&launcher, projections[1].spec(1), &bound)?;
        if read_u16(&out[0].buffer, n) != bf16_bytes(&expected)
            || projections[1].nbytes() != packed.nbytes()
            || read_u32(&projections[0].buffers()[2].buffer, n * k / 128) != vec![131; n * k / 128] {
            return Err(format!("resident BF16 preparation mismatch, paired={paired}"));
        }
        let shared = metalinfer::SharedBf16::prepare_many(
            &launcher, &[if paired { (&g, Some(&w)) } else { (&w, None) }],
        ).map_err(|e| e.to_string())?;
        let mut inputs = Vec::from(shared[0].buffers().clone());
        inputs.push(upload_bf16(dev, &bf16_bytes(&x), &[1, k]));
        let out = launch_gate(&launcher, shared[0].spec(1), &inputs)?;
        let groups = n * k / 128 * if paired { 2 } else { 1 };
        if read_u16(&out[0].buffer, n) != bf16_bytes(&expected)
            || shared[0].nbytes() != groups * 193 {
            return Err(format!("shared BF16 preparation mismatch, paired={paired}"));
        }
    }
    let mpp = dev.supports_family(metal::MTLGPUFamily::Metal4);
    let mut cases = vec![(1, 1024, 3584), (3, 128, 37)];
    if mpp {
        cases.push((128, 1024, 256));
    }
    for (rows, k, n) in cases {
        let (spec, grid, group) = if rows == 128 {
            specs::mpp_swiglu_gemm(rows, k, n)
        } else {
            specs::swiglu_gemv(rows, k, n)
        };
        let mut gate = vec![0.0; n * k];
        let mut up = gate.clone();
        let mut x = vec![0.0; rows * k];
        for row in 0..rows {
            x[row * k] = 1.0;
            x[(row + 1) * k - 1] = (row % 8) as f32 + 1.0;
        }
        for i in 0..n {
            gate[i * k] = if i % 2 == 0 { 1.0 } else { -1.0 };
            up[(i + 1) * k - 1] = ((i % 3) + 1) as f32;
        }
        let inputs = [
            upload_bf16(dev, &bf16_bytes(&gate), &[n, k]),
            upload_bf16(dev, &bf16_bytes(&up), &[n, k]),
            upload_bf16(dev, &bf16_bytes(&x), &[rows, k]),
        ];
        let out = Tensor::allocate(dev, &[rows, n], DType::BF16).map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        launcher.launch(&mut stream, &spec, &inputs, std::slice::from_ref(&out), grid, group)
            .map_err(|e| e.to_string())?;
        stream.run().ok_or("SwiGLU projection failed")?;
        for (i, bits) in read_u16(&out.buffer, rows * n).into_iter().enumerate() {
            let g = gate[(i % n) * k];
            let u = up[(i % n + 1) * k - 1] * (i / n % 8 + 1) as f32;
            let expected = g / (1.0 + (-g).exp()) * u;
            let got = bf16_to_f32(bits);
            if !got.is_finite() || (got - expected).abs() > 0.006 * expected.abs() {
                return Err(format!("{} {i}: {got} vs {expected}", spec.name));
            }
        }
    }
    println!("GATE PASS swiglu_gemv, single and multiple rows, tested MPP prefill={mpp}");
    Ok(())
}

fn gate_moe_slot_plan_m4() -> Result<(), String> {
    check_moe_plan(ik::EXPERTS, ik::MOE_PAIRS, ik::MOE_PLAN_CAP)?;
    check_moe_plan(384, 48, 48)?;
    check_moe_plan(1024, 256, 256)
}

fn check_moe_plan(experts: usize, n_pairs: usize, slot_cap: usize) -> Result<(), String> {
    // Construct routing indices with 1, 2, 4, and 5 duplicates on selected experts.
    let idx: Vec<u32> = (0..n_pairs)
        .map(|p| match p {
            0..=4 => 3,    // 5 pairs -> 2 slots (4 + 1)
            5..=8 => 17,   // 4 pairs -> 1 slot
            9..=10 => 42,  // 2 pairs -> 1 slot
            _ => ((p * 7) % experts) as u32,
        })
        .collect();

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let idx_t = upload_u32(dev, &idx, &[n_pairs]);
    let plan = Tensor::allocate(dev, &[slot_cap, 5], DType::U32).map_err(|e| e.to_string())?;
    let spec = specs::moe_slot_plan_m4(experts, n_pairs, n_pairs, slot_cap);

    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &spec,
            std::slice::from_ref(&idx_t),
            std::slice::from_ref(&plan),
            [experts, 1, 1],
            [experts, 1, 1],
        )
        .map_err(|e| e.to_string())?;
    stream.run();

    let got = read_u32(&plan.buffer, slot_cap * 5);
    let mut expected = vec![0xFFFF_FFFFu32; slot_cap * 5];
    let mut slot = 0usize;
    for e in 0..experts as u32 {
        let pairs: Vec<u32> = idx
            .iter()
            .enumerate()
            .filter_map(|(p, &v)| if v == e { Some(p as u32) } else { None })
            .collect();
        for chunk in pairs.chunks(4) {
            let off = slot * 5;
            expected[off] = e;
            for (j, &p) in chunk.iter().enumerate() {
                expected[off + 1 + j] = p;
            }
            slot += 1;
        }
    }
    if got == expected {
        println!("GATE PASS moe_slot_plan_m4, E={experts} NP={n_pairs} slots={slot}, bit exact");
        Ok(())
    } else {
        Err("GATE FAIL moe_slot_plan_m4: plan mismatch".to_string())
    }
}

fn gate_multirow_gemv_bf16() -> Result<(), String> {
    let rows = 4usize;
    let in_dim = 256usize;
    let out_dim = 128usize;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let mat_f: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let vec_f: Vec<f32> = (0..rows * in_dim)
        .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.01)
        .collect();
    let mat_b = bf16_bytes(&mat_f);
    let vec_b = bf16_bytes(&vec_f);
    let mat_t = upload_bf16(dev, &mat_b, &[out_dim, in_dim]);
    let vec_t = upload_bf16(dev, &vec_b, &[rows, in_dim]);
    let out_t = Tensor::allocate(dev, &[rows, out_dim], DType::BF16).map_err(|e| e.to_string())?;

    let (spec, grid, tg) = specs::multirow_gemv_bf16(DType::BF16, rows, in_dim, out_dim);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[mat_t, vec_t], std::slice::from_ref(&out_t), grid, tg)
        .map_err(|e| e.to_string())?;
    stream.run().ok_or("GEMV command failed")?;

    let got = read_u16(&out_t.buffer, rows * out_dim);
    let mut max_abs = 0.0f32;
    for r in 0..rows {
        for o in 0..out_dim {
            let mut acc = 0.0f32;
            for k in 0..in_dim {
                acc += bf16_to_f32(mat_b[o * in_dim + k]) * bf16_to_f32(vec_b[r * in_dim + k]);
            }
            let diff = (bf16_to_f32(got[r * out_dim + o]) - acc).abs();
            if !diff.is_finite() {
                return Err(format!("non-finite GEMV output at row {r}, column {o}"));
            }
            if diff > max_abs {
                max_abs = diff;
            }
        }
    }
    if max_abs <= 1e-2 {
        check_split_gemv(&launcher)?;
        println!("GATE PASS multirow_gemv_bf16, {rows}x{in_dim}->{out_dim}, max_abs={max_abs:.6}");
        Ok(())
    } else {
        Err(format!("GATE FAIL multirow_gemv_bf16, max_abs={max_abs:.6}"))
    }
}

fn gate_multirow_gemv_qkv3() -> Result<(), String> {
    let rows = 4usize;
    let in_dim = 256usize;
    let (c0, c1, c2) = (128usize, 192usize, 256usize);
    let out_dim = c2;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let mat_f: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| (((i * 11 + 7) % 101) as f32 - 50.0) * 0.01)
        .collect();
    let vec3_f: Vec<f32> = (0..3 * rows * in_dim)
        .map(|i| (((i * 19 + 1) % 83) as f32 - 41.0) * 0.01)
        .collect();
    let mat_b = bf16_bytes(&mat_f);
    let vec3_b = bf16_bytes(&vec3_f);
    let mat_t = upload_bf16(dev, &mat_b, &[out_dim, in_dim]);
    let vec3_t = upload_bf16(dev, &vec3_b, &[3, rows, in_dim]);
    let out_t = Tensor::allocate(dev, &[rows, out_dim], DType::BF16).map_err(|e| e.to_string())?;

    let (spec, grid, tg) = specs::multirow_gemv_qkv3(DType::BF16, rows, in_dim, out_dim, c0, c1, c2);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[mat_t, vec3_t], std::slice::from_ref(&out_t), grid, tg)
        .map_err(|e| e.to_string())?;
    stream.run().ok_or("GEMV command failed")?;

    let got = read_u16(&out_t.buffer, rows * out_dim);
    let mut max_abs = 0.0f32;
    for r in 0..rows {
        for o in 0..out_dim {
            let sel = if o < c0 { 0 } else if o < c1 { 1 } else { 2 };
            let mut acc = 0.0f32;
            for k in 0..in_dim {
                acc += bf16_to_f32(mat_b[o * in_dim + k])
                    * bf16_to_f32(vec3_b[(sel * rows + r) * in_dim + k]);
            }
            let diff = (bf16_to_f32(got[r * out_dim + o]) - acc).abs();
            if !diff.is_finite() {
                return Err(format!("non-finite GEMV output at row {r}, column {o}"));
            }
            if diff > max_abs {
                max_abs = diff;
            }
        }
    }
    if max_abs <= 1e-2 {
        println!("GATE PASS multirow_gemv_qkv3, {rows}x{in_dim}->{out_dim}, max_abs={max_abs:.6}");
        Ok(())
    } else {
        Err(format!("GATE FAIL multirow_gemv_qkv3, max_abs={max_abs:.6}"))
    }
}

// K = 1027 exercises all eight SIMD groups plus a partial column tile.
// Integer-valued operands make all sums exact in FP32.
fn check_split_gemv(launcher: &Launcher) -> Result<(), String> {
    let dev = launcher.device().device();
    let (rows, width, n) = (3usize, 1027usize, 15usize);
    let weights: Vec<f32> = (0..n * width).map(|i| (i / width + 1) as f32).collect();
    let x = vec![1.0f32; rows * width];
    let x3: Vec<f32> = (0..3 * rows * width).map(|i| (i / (rows * width) + 1) as f32).collect();
    let w = upload_f32(dev, &weights, &[n, width]);
    let v = upload_f32(dev, &x, &[rows, width]);
    let ids: Vec<u32> = (0..n as u32).rev().collect();
    let cases = [
        (specs::multirow_gemv_bf16(DType::F32, rows, width, n), vec![w.clone(), v.clone()]),
        (specs::multirow_gemv_router16(rows, width, n), vec![
            upload_bf16(dev, &bf16_bytes(&weights), &[n, width]), v.clone(),
        ]),
        (specs::multirow_gemv_qkv3(DType::F32, rows, width, n, 5, 9, 13),
            vec![w.clone(), upload_f32(dev, &x3, &[3, rows, width])]),
        (specs::gather_gemv(DType::F32, rows, width, n), vec![
            w, v, upload_u32(dev, &ids, &[n]), upload_u32(dev, &[13], &[1]),
        ]),
    ];
    for ((spec, grid, tg), inputs) in cases {
        let out = Tensor::allocate(dev, &[rows, n], DType::F32).map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        launcher.launch(&mut stream, &spec, &inputs, std::slice::from_ref(&out), grid, tg)
            .map_err(|e| e.to_string())?;
        stream.run().ok_or("split-K GEMV command failed")?;
        for (i, value) in read_f32(&out.buffer, rows * n).into_iter().enumerate() {
            let j = i % n;
            let factor = match spec.name.as_str() {
                "gather_gemv" if j >= 13 => continue,
                "gather_gemv" => n - j,
                "multirow_gemv_qkv3" if (5..9).contains(&j) => (j + 1) * 2,
                "multirow_gemv_qkv3" if (9..13).contains(&j) => (j + 1) * 3,
                _ => j + 1,
            };
            if value != (factor * width) as f32 {
                return Err(format!("{} split-K mismatch at {i}: {value}", spec.name));
            }
        }
    }
    Ok(())
}

fn bench_multirow_gemv_qkv3(out: &PathBuf) -> Result<(), String> {
    let rows = ik::DECODE_ROWS;
    let in_dim = ik::HIDDEN;
    let (c0, c1, c2) = (ik::QKV_Q_END, ik::QKV_K_END, ik::QKV_OUT);
    let out_dim = c2;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let mat_b = bf16_bytes(
        &(0..out_dim * in_dim)
            .map(|i| (((i * 11 + 7) % 101) as f32 - 50.0) * 0.005)
            .collect::<Vec<_>>(),
    );
    let vec3_b = bf16_bytes(
        &(0..3 * rows * in_dim)
            .map(|i| (((i * 19 + 1) % 83) as f32 - 41.0) * 0.005)
            .collect::<Vec<_>>(),
    );
    let mat_all = upload_bf16(dev, &mat_b, &[out_dim, in_dim]);
    let vec3 = upload_bf16(dev, &vec3_b, &[3, rows, in_dim]);
    let mat_q = upload_bf16(dev, &mat_b[..c0 * in_dim], &[c0, in_dim]);
    let mat_k = upload_bf16(dev, &mat_b[c0 * in_dim..c1 * in_dim], &[c1 - c0, in_dim]);
    let mat_v = upload_bf16(dev, &mat_b[c1 * in_dim..c2 * in_dim], &[c2 - c1, in_dim]);
    let vec_q = upload_bf16(dev, &vec3_b[..rows * in_dim], &[rows, in_dim]);
    let vec_k = upload_bf16(dev, &vec3_b[rows * in_dim..2 * rows * in_dim], &[rows, in_dim]);
    let vec_v = upload_bf16(dev, &vec3_b[2 * rows * in_dim..], &[rows, in_dim]);

    let out_fused = Tensor::allocate(dev, &[rows, out_dim], DType::BF16).map_err(|e| e.to_string())?;
    let out_q = Tensor::allocate(dev, &[rows, c0], DType::BF16).map_err(|e| e.to_string())?;
    let out_k = Tensor::allocate(dev, &[rows, c1 - c0], DType::BF16).map_err(|e| e.to_string())?;
    let out_v = Tensor::allocate(dev, &[rows, c2 - c1], DType::BF16).map_err(|e| e.to_string())?;

    let (spec_f, grid_f, tg_f) = specs::multirow_gemv_qkv3(DType::BF16, rows, in_dim, out_dim, c0, c1, c2);
    let (spec_q, grid_q, tg_q) = specs::multirow_gemv_bf16(DType::BF16, rows, in_dim, c0);
    let (spec_k, grid_k, tg_k) = specs::multirow_gemv_bf16(DType::BF16, rows, in_dim, c1 - c0);
    let (spec_v, grid_v, tg_v) = specs::multirow_gemv_bf16(DType::BF16, rows, in_dim, c2 - c1);

    // Warm both arms and check exact bit parity.
    {
        let mut s = launcher.device().stream();
        launcher
            .launch(&mut s, &spec_f, &[mat_all.clone(), vec3.clone()], std::slice::from_ref(&out_fused), grid_f, tg_f)
            .map_err(|e| e.to_string())?;
        s.run();
    }
    {
        let mut s = launcher.device().stream();
        launcher
            .launch(&mut s, &spec_q, &[mat_q.clone(), vec_q.clone()], std::slice::from_ref(&out_q), grid_q, tg_q)
            .map_err(|e| e.to_string())?;
        launcher
            .launch(&mut s, &spec_k, &[mat_k.clone(), vec_k.clone()], std::slice::from_ref(&out_k), grid_k, tg_k)
            .map_err(|e| e.to_string())?;
        launcher
            .launch(&mut s, &spec_v, &[mat_v.clone(), vec_v.clone()], std::slice::from_ref(&out_v), grid_v, tg_v)
            .map_err(|e| e.to_string())?;
        s.run();
    }

    let fused_bits = read_u16(&out_fused.buffer, rows * out_dim);
    let q_bits = read_u16(&out_q.buffer, rows * c0);
    let k_bits = read_u16(&out_k.buffer, rows * (c1 - c0));
    let v_bits = read_u16(&out_v.buffer, rows * (c2 - c1));
    let mut mismatches = 0usize;
    for r in 0..rows {
        for o in 0..c0 {
            if fused_bits[r * out_dim + o] != q_bits[r * c0 + o] {
                mismatches += 1;
            }
        }
        for o in 0..(c1 - c0) {
            if fused_bits[r * out_dim + c0 + o] != k_bits[r * (c1 - c0) + o] {
                mismatches += 1;
            }
        }
        for o in 0..(c2 - c1) {
            if fused_bits[r * out_dim + c1 + o] != v_bits[r * (c2 - c1) + o] {
                mismatches += 1;
            }
        }
    }
    if mismatches > 0 {
        return Err(format!("parity failed: {mismatches} elements differ"));
    }
    println!("parity: {rows}x{out_dim} bit exact vs 3 separate GEMVs");

    let blocks = 40usize;
    let mut a_samples = Vec::with_capacity(blocks);
    let mut b_samples = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let arms = if block % 2 == 0 { [true, false] } else { [false, true] };
        for is_a in arms {
            let mut s = launcher.device().stream();
            if is_a {
                launcher
                    .launch(&mut s, &spec_f, &[mat_all.clone(), vec3.clone()], std::slice::from_ref(&out_fused), grid_f, tg_f)
                    .map_err(|e| e.to_string())?;
            } else {
                launcher
                    .launch(&mut s, &spec_q, &[mat_q.clone(), vec_q.clone()], std::slice::from_ref(&out_q), grid_q, tg_q)
                    .map_err(|e| e.to_string())?;
                launcher
                    .launch(&mut s, &spec_k, &[mat_k.clone(), vec_k.clone()], std::slice::from_ref(&out_k), grid_k, tg_k)
                    .map_err(|e| e.to_string())?;
                launcher
                    .launch(&mut s, &spec_v, &[mat_v.clone(), vec_v.clone()], std::slice::from_ref(&out_v), grid_v, tg_v)
                    .map_err(|e| e.to_string())?;
            }
            let times = s.run().ok_or("GPU timestamps unavailable")?;
            let ms = (times.1 - times.0) * 1000.0;
            if is_a {
                a_samples.push(ms);
            } else {
                b_samples.push(ms);
            }
        }
    }

    let receipt = Receipt {
        kernel: "multirow_gemv_qkv3".to_string(),
        device: format!("{:?}", launcher.device().architecture()),
        boundary: "GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime, 1 fused launch vs 3 separate launches".to_string(),
        shape: format!("R={rows}, IN={in_dim}, OUT={out_dim} (splits {c0}/{c1}/{c2}), BF16"),
        baseline: "3x multirow_gemv_bf16 (separate Q, K, V launches)".to_string(),
        candidate: "1x multirow_gemv_qkv3 (routed single launch)".to_string(),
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
    println!("candidate {:.4} ms, baseline {:.4} ms, delta {delta:+.2}%", mean(&a_samples), mean(&b_samples));
    println!("receipt: {}", out.display());
    Ok(())
}

fn gate_sample_gumbel_gpu() -> Result<(), String> {
    let rows = 4usize;
    let vocab = 8192usize;
    let chunk = 2048usize;
    let tg = 256usize;
    let nc = vocab.div_ceil(chunk);
    let seed: u64 = 0x1234_5678_9ABC_DEF0;
    let base_pos: u32 = 17;
    let inv_temp: f32 = 1.0 / 0.7;

    let logits: Vec<f32> = (0..rows * vocab)
        .map(|i| (((i * 29 + 13) % 1009) as f32 - 504.0) * 0.01)
        .collect();
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let x_t = upload_f32(dev, &logits, &[rows, vocab]);
    let meta_t = upload_u32(dev, &[seed as u32, (seed >> 32) as u32, base_pos], &[3]);
    let inv_t = upload_f32(dev, &[inv_temp], &[1]);
    let pv = Tensor::allocate(dev, &[rows, nc], DType::F32).map_err(|e| e.to_string())?;
    let pi = Tensor::allocate(dev, &[rows, nc], DType::U32).map_err(|e| e.to_string())?;
    let out = Tensor::allocate(dev, &[rows], DType::U32).map_err(|e| e.to_string())?;

    let p1 = specs::sample_gumbel_p1(rows, vocab, chunk, tg);
    let p2 = specs::argmax_p2(rows, nc, tg);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &p1, &[x_t, meta_t, inv_t], &[pv.clone(), pi.clone()], [nc * tg, rows, 1], [tg, 1, 1])
        .map_err(|e| e.to_string())?;
    launcher
        .launch(&mut stream, &p2, &[pv, pi], std::slice::from_ref(&out), [tg, rows, 1], [tg, 1, 1])
        .map_err(|e| e.to_string())?;
    stream.run();

    let got = read_u32(&out.buffer, rows);
    for r in 0..rows {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        for i in 0..vocab {
            let v = logits[r * vocab + i] * inv_temp
                + specs::gumbel_noise_f32(seed, base_pos + r as u32, i as u32);
            if v > best_v || (v == best_v && (i as u32) < best_i) {
                best_v = v;
                best_i = i as u32;
            }
        }
        if got[r] != best_i {
            return Err(format!("GATE FAIL sample_gumbel_gpu row {r}: got {} expected {best_i}", got[r]));
        }
    }
    println!("GATE PASS sample_gumbel_gpu, {rows}x{vocab}, exact token match vs host SplitMix64");
    Ok(())
}

fn gate_sample_topkp_collect() -> Result<(), String> {
    let rows = 3usize;
    let vocab = 4096usize;
    let cap = 512usize;
    let tg = 256usize;
    let temp = 0.7f32;
    let inv_temp = 1.0 / temp;
    let margin = 14.0 * temp;

    let mut logits = vec![-20.0f32; rows * vocab];
    for r in 0..rows {
        for k in 0..12 {
            logits[r * vocab + (r * 97 + k * 53) % vocab] = 5.0 - (k as f32) * 0.5;
        }
    }
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let x_t = upload_f32(dev, &logits, &[rows, vocab]);
    let params_t = upload_f32(dev, &[inv_temp, margin], &[2]);
    let stats = Tensor::allocate(dev, &[rows * 2], DType::F32).map_err(|e| e.to_string())?;
    let counts = Tensor::allocate(dev, &[rows], DType::U32).map_err(|e| e.to_string())?;
    let c_ids = Tensor::allocate(dev, &[rows, cap], DType::U32).map_err(|e| e.to_string())?;
    let c_vals = Tensor::allocate(dev, &[rows, cap], DType::U32).map_err(|e| e.to_string())?;

    let st_spec = specs::sample_topkp_stats(rows, vocab, tg);
    let col_spec = specs::sample_topkp_collect(rows, vocab, cap);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &st_spec, &[x_t.clone(), params_t.clone()], std::slice::from_ref(&stats), [tg, rows, 1], [tg, 1, 1])
        .map_err(|e| e.to_string())?;
    launcher
        .launch(
            &mut stream,
            &col_spec,
            &[x_t, stats.clone(), params_t],
            &[counts.clone(), c_ids.clone(), c_vals.clone()],
            [vocab.div_ceil(tg) * tg, rows, 1],
            [tg, 1, 1],
        )
        .map_err(|e| e.to_string())?;
    stream.run();

    let stats_h = read_f32(&stats.buffer, rows * 2);
    let counts_h = read_u32(&counts.buffer, rows);
    let ids_h = read_u32(&c_ids.buffer, rows * cap);
    let vals_h = read_u32(&c_vals.buffer, rows * cap);

    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let gm = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if (stats_h[r * 2] - gm).abs() > 1e-6 {
            return Err(format!("GATE FAIL sample_topkp_stats row {r} max mismatch"));
        }
        let mut expected: Vec<(u32, u32)> = row
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v >= gm - margin { Some((i as u32, v.to_bits())) } else { None })
            .collect();
        expected.sort_unstable();
        let cnt = counts_h[r] as usize;
        let mut got: Vec<(u32, u32)> = (0..cnt)
            .map(|j| (ids_h[r * cap + j], vals_h[r * cap + j]))
            .collect();
        got.sort_unstable();
        if got != expected {
            return Err(format!("GATE FAIL sample_topkp_collect row {r}: count {cnt} vs {}", expected.len()));
        }
    }
    println!("GATE PASS sample_topkp_collect, {rows}x{vocab}, exact sparse nucleus match (atomic_outputs + init_value)");
    Ok(())
}

fn gate_sample_topk_blocks() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let (rows, vocab) = (4usize, 4099usize);
    let blocks = vocab.div_ceil(2048);
    let logits: Vec<f32> = (0..rows * vocab)
        .map(|i| match i / vocab {
            0 => ((i * 17 + 7) % 53) as f32 * 0.0625 - 2.0,
            1 => if i % 2 == 0 { -0.0 } else { 0.0 },
            2 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3],
            _ => (i % vocab) as f32,
        })
        .collect();
    let x = upload_f32(dev, &logits, &[rows, vocab]);
    for k in [2, 40, 65, 512] {
        let shape = [rows, blocks * k];
        let scores = Tensor::allocate(dev, &shape, DType::F32).map_err(|e| e.to_string())?;
        let ids = Tensor::allocate(dev, &shape, DType::U32).map_err(|e| e.to_string())?;
        let mut stream = launcher.device().stream();
        launcher.launch(
            &mut stream, &specs::sample_topk_blocks(rows, vocab, k),
            std::slice::from_ref(&x), &[scores.clone(), ids.clone()],
            [blocks * 256, rows, 1], [256, 1, 1],
        ).map_err(|e| e.to_string())?;
        stream.run().ok_or("sample_topk_blocks command failed")?;
        let got = read_u32(&ids.buffer, rows * blocks * k);
        let keys = read_f32(&scores.buffer, rows * blocks * k);
        for (r, row) in logits.chunks_exact(vocab).enumerate() {
            for b in 0..blocks {
                let start = b * 2048;
                let score = |i: usize| row.get(i).filter(|v| v.is_finite())
                    .map_or(f32::INFINITY, |v| -v);
                let mut expected: Vec<_> = (start..start + 2048).collect();
                expected.sort_by(|&a, &b| score(a).partial_cmp(&score(b)).unwrap());
                expected.truncate(k);
                expected.sort_unstable();
                for (i, id) in expected.into_iter().enumerate() {
                    let pos = (r * blocks + b) * k + i;
                    if got[pos] as usize != id || keys[pos] != score(id) {
                        return Err(format!("sample_topk_blocks mismatch row={r} block={b} k={k} slot={i}"));
                    }
                }
            }
        }
    }
    println!("GATE PASS sample_topk_blocks, compact scores and IDs match stable host sort");
    Ok(())
}

fn gate_sample_topkp_select() -> Result<(), String> {
    check_sample_topkp(false, 257)
}

fn gate_sample_topkp_merge() -> Result<(), String> {
    for n in [4099, 248320, 262144] {
        check_sample_topkp(true, n)?;
    }
    Ok(())
}

fn check_sample_topkp(merge: bool, vocab: usize) -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let rows = 4usize;
    let name = if merge { "sample_topkp_merge" } else { "sample_topkp_select" };
    let seed = 0x1234_5678_9abc_def0u64;
    let logits: Vec<f32> = (0..rows * vocab)
        .map(|i| ((i * 17 + 7) % 53) as f32 * 0.0625)
        .collect();
    let mut order = Vec::new();
    for row in logits.chunks_exact(vocab) {
        let mut ids: Vec<_> = (0..vocab as u32).collect();
        ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        order.extend(ids);
    }
    let x = upload_f32(dev, &logits, &[rows, vocab]);
    let meta = upload_u32(dev, &[seed as u32, (seed >> 32) as u32, 11], &[3]);
    let stats = Tensor::allocate(dev, &[rows * 2], DType::F32).map_err(|e| e.to_string())?;
    let out = Tensor::allocate(dev, &[rows], DType::I32).map_err(|e| e.to_string())?;
    let cases = if merge {
        [(40, 1.0f32, 0), (40, 0.01, 0), (64, 0.95, 0), (2, 0.001, 0)]
    } else {
        [(40, 1.0f32, 40), (67, 0.43, 67), (67, 0.43, vocab), (vocab, 0.91, vocab)]
    };
    for (k, p, width) in cases {
        let params = upload_f32(dev, &[1.0, p], &[2]);
        let mut stream = launcher.device().stream();
        launcher.launch(
            &mut stream, &specs::sample_topkp_stats(rows, vocab, 256),
            &[x.clone(), params.clone()], std::slice::from_ref(&stats),
            [256, rows, 1], [256, 1, 1],
        ).map_err(|e| e.to_string())?;
        let mut parallel = None;
        let (spec, values, ids, threads) = if merge {
            let blocks = vocab.div_ceil(2048);
            let shape = [rows, blocks * k];
            let scores = Tensor::allocate(dev, &shape, DType::F32).map_err(|e| e.to_string())?;
            let ids = Tensor::allocate(dev, &shape, DType::U32).map_err(|e| e.to_string())?;
            launcher.launch(
                &mut stream, &specs::sample_topk_blocks(rows, vocab, k),
                std::slice::from_ref(&x), &[scores.clone(), ids.clone()],
                [blocks * 256, rows, 1], [256, 1, 1],
            ).map_err(|e| e.to_string())?;
            let (compact, select) = specs::sample_topkp_parallel(rows, vocab, k);
            let partials = Tensor::allocate(dev, &compact.output_shapes[2].shape, DType::F32)
                .map_err(|e| e.to_string())?;
            let result = Tensor::allocate(dev, &[rows], DType::I32).map_err(|e| e.to_string())?;
            let block_scores = Tensor::allocate(dev, &shape, DType::F32).map_err(|e| e.to_string())?;
            let block_ids = Tensor::allocate(dev, &shape, DType::U32).map_err(|e| e.to_string())?;
            launcher.launch(
                &mut stream, &compact, &[x.clone(), params.clone()],
                &[block_scores.clone(), block_ids.clone(), partials.clone()],
                [blocks * 256, rows, 1], [256, 1, 1],
            ).map_err(|e| e.to_string())?;
            launcher.launch(
                &mut stream, &select,
                &[block_scores, block_ids, partials, params.clone(), meta.clone(), x.clone()],
                std::slice::from_ref(&result), [256, rows, 1], [256, 1, 1],
            ).map_err(|e| e.to_string())?;
            parallel = Some(result);
            (specs::sample_topkp_merge(rows, vocab, k), scores, ids, 256)
        } else {
            let prefix: Vec<_> = order.chunks_exact(vocab)
                .flat_map(|row| row[..width].iter().copied())
                .collect();
            let ids = upload_u32(dev, &prefix, &[rows, width]);
            (specs::sample_topkp_select(rows, vocab, k), x.clone(), ids, 32)
        };
        launcher.launch(
            &mut stream, &spec, &[values, ids, stats.clone(), params, meta.clone()],
            std::slice::from_ref(&out), [threads, rows, 1], [threads, 1, 1],
        ).map_err(|e| e.to_string())?;
        stream.run().ok_or_else(|| format!("{name} command failed"))?;
        let got = read_i32(&out.buffer, rows);
        if let Some(result) = parallel {
            if got != read_i32(&result.buffer, rows) {
                return Err(format!("parallel and reference row sums disagree for k={k} p={p}"));
            }
        }
        for (r, row) in logits.chunks_exact(vocab).enumerate() {
            let total = row.iter().map(|&v| (v as f64).exp()).sum::<f64>();
            let mut mass = 0.0;
            let mut best = f32::NEG_INFINITY;
            let mut token = 0;
            for &id in &order[r * vocab..r * vocab + k] {
                let value = row[id as usize];
                let score = value + specs::gumbel_noise_f32(seed, 11 + r as u32, id);
                if score > best || (score == best && id < token) {
                    best = score;
                    token = id;
                }
                mass += (value as f64).exp();
                if mass >= p as f64 * total {
                    break;
                }
            }
            if got[r] != token as i32 {
                return Err(format!("{name} row={r} k={k} p={p} got {} expected {token}", got[r]));
            }
        }
    }
    println!("GATE PASS {name}, vocab={vocab}, top-k, nucleus and combined filters match host");
    Ok(())
}

fn gate_xattn_verify() -> Result<(), String> {
    let hkv = 2usize;
    let gqa = 2usize;
    let hq = hkv * gqa;
    let rows = 4usize;
    let base = 48usize;
    let seq = base + rows;
    let d = 128usize;
    let rel_w = 8usize;
    let window = 32usize;
    let blocks = 32usize;
    let scale = 1.0f32 / (d as f32).sqrt();

    let q_b = bf16_bytes(&(0..hq * rows * d).map(|i| (((i * 7) % 53) as f32 - 26.0) * 0.02).collect::<Vec<_>>());
    let k_b = bf16_bytes(&(0..hkv * seq * d).map(|i| (((i * 11) % 59) as f32 - 29.0) * 0.02).collect::<Vec<_>>());
    let v_b = bf16_bytes(&(0..hkv * seq * d).map(|i| (((i * 13) % 61) as f32 - 30.0) * 0.02).collect::<Vec<_>>());
    let rel_b = bf16_bytes(&(0..rows * hq * rel_w).map(|i| (((i * 5) % 23) as f32 - 11.0) * 0.03).collect::<Vec<_>>());
    let sink_b = bf16_bytes(&(0..rows * hq).map(|i| -0.5 + (i as f32) * 0.05).collect::<Vec<_>>());

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let q_t = upload_bf16(dev, &q_b, &[1, hq, rows, d]);
    let k_t = upload_bf16(dev, &k_b, &[1, hkv, seq, d]);
    let v_t = upload_bf16(dev, &v_b, &[1, hkv, seq, d]);
    let rel_t = upload_bf16(dev, &rel_b, &[1, rows, hq, rel_w]);
    let sink_t = upload_bf16(dev, &sink_b, &[1, rows, hq]);
    let scale_t = upload_f32(dev, &[scale], &[1]);
    let dims_t = upload_i32(dev, &[base as i32], &[1]);

    let partials = Tensor::allocate(dev, &[hq * rows, blocks, d], DType::BF16).map_err(|e| e.to_string())?;
    let sums = Tensor::allocate(dev, &[hq * rows, blocks], DType::F32).map_err(|e| e.to_string())?;
    let maxs = Tensor::allocate(dev, &[hq * rows, blocks], DType::BF16).map_err(|e| e.to_string())?;
    let out = Tensor::allocate(dev, &[hq * rows, d], DType::BF16).map_err(|e| e.to_string())?;

    let p1 = specs::xattn_pass1_rows(DType::BF16, d, hq, gqa, rows, rel_w, window, blocks);
    let p2 = specs::xattn_pass2(DType::BF16, d, hq, rows, blocks);
    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &p1,
            &[q_t, k_t, v_t, rel_t, sink_t, scale_t, dims_t],
            &[partials.clone(), sums.clone(), maxs.clone()],
            [32 * hkv, gqa * rows, blocks],
            [32, gqa * rows, 1],
        )
        .map_err(|e| e.to_string())?;
    launcher
        .launch(&mut stream, &p2, &[partials, sums, maxs], std::slice::from_ref(&out), [hq * rows * 1024, 1, 1], [1024, 1, 1])
        .map_err(|e| e.to_string())?;
    stream.run();

    let got = read_u16(&out.buffer, hq * rows * d);
    let mut max_abs = 0.0f32;
    for h in 0..hq {
        let kv = h / gqa;
        for r in 0..rows {
            let s_r = base + r + 1;
            let lo = s_r.saturating_sub(window);
            let n = s_r - lo;
            let sink_val = bf16_to_f32(sink_b[r * hq + h]);
            let mut scores = Vec::with_capacity(n);
            let mut m = sink_val;
            for ii in 0..n {
                let mut dot = 0.0f32;
                for j in 0..d {
                    let qv = scale * bf16_to_f32(q_b[(h * rows + r) * d + j]);
                    let kv_v = bf16_to_f32(k_b[(kv * seq + lo + ii) * d + j]);
                    dot += qv * kv_v;
                }
                let dd = n - 1 - ii;
                if dd < rel_w {
                    dot += bf16_to_f32(rel_b[(r * hq + h) * rel_w + dd]);
                }
                m = m.max(dot);
                scores.push(dot);
            }
            let mut denom = (sink_val - m).exp();
            let mut acc = vec![0.0f32; d];
            for (ii, &sc) in scores.iter().enumerate() {
                let w = (sc - m).exp();
                denom += w;
                for j in 0..d {
                    acc[j] += w * bf16_to_f32(v_b[(kv * seq + lo + ii) * d + j]);
                }
            }
            for j in 0..d {
                let expected = acc[j] / denom;
                let diff = (bf16_to_f32(got[(h * rows + r) * d + j]) - expected).abs();
                if diff > max_abs {
                    max_abs = diff;
                }
            }
        }
    }
    if max_abs <= 1e-2 {
        println!("GATE PASS xattn_verify, hq={hq} rows={rows} seq={seq} win={window}, max_abs={max_abs:.6}");
        Ok(())
    } else {
        Err(format!("GATE FAIL xattn_verify, max_abs={max_abs:.6}"))
    }
}

fn gate_accept_len() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let target = upload_i32(dev, &[10, 20, 30, 99, 50, 60, 70], &[7]);
    let props = upload_i32(dev, &[10, 20, 30, 40, 50, 60, 70], &[7]);
    let out = Tensor::allocate(dev, &[1], DType::I32).map_err(|e| e.to_string())?;
    let spec = specs::accept_len(7);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[target, props], std::slice::from_ref(&out), [1, 1, 1], [1, 1, 1])
        .map_err(|e| e.to_string())?;
    stream.run();
    let got = read_i32(&out.buffer, 1)[0];
    if got == 3 {
        println!("GATE PASS accept_len, K=7 prefix=3, exact");
        Ok(())
    } else {
        Err(format!("GATE FAIL accept_len: got {got}, expected 3"))
    }
}

fn gate_h3_gate_adaln_bf16() -> Result<(), String> {
    use metalinfer::shapes::minimax_h3 as h3;
    let rows = h3::GATE_SEQ;
    let width = 512usize;
    let slots = h3::MOD_SLOTS;
    let (gate_slot, shift_slot, scale_slot) = (2usize, 3usize, 4usize);
    let eps = 1e-6f32;

    let res_f: Vec<f32> = (0..rows * width).map(|i| (((i * 7 + 3) % 89) as f32 - 44.0) * 0.02).collect();
    let br_f: Vec<f32> = (0..rows * width).map(|i| (((i * 11 + 5) % 97) as f32 - 48.0) * 0.02).collect();
    let mod_f: Vec<f32> = (0..slots * width).map(|i| (((i * 13 + 1) % 73) as f32 - 36.0) * 0.01).collect();
    let w_f: Vec<f32> = (0..width).map(|i| 0.8 + ((i % 29) as f32) * 0.015).collect();
    let rmap: Vec<u32> = vec![0; rows];

    let res_b = bf16_bytes(&res_f);
    let br_b = bf16_bytes(&br_f);
    let mod_b = bf16_bytes(&mod_f);
    let w_b = bf16_bytes(&w_f);

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let res_t = upload_bf16(dev, &res_b, &[rows, width]);
    let br_t = upload_bf16(dev, &br_b, &[rows, width]);
    let gmod_t = upload_bf16(dev, &mod_b, &[1, slots, width]);
    let rmap_t = upload_u32(dev, &rmap, &[rows]);
    let w_t = upload_bf16(dev, &w_b, &[width]);
    let nmod_t = upload_bf16(dev, &mod_b, &[1, slots, width]);
    let eps_t = upload_f32(dev, &[eps], &[1]);
    let out_gr = Tensor::allocate(dev, &[rows, width], DType::BF16).map_err(|e| e.to_string())?;
    let out_y = Tensor::allocate(dev, &[rows, width], DType::BF16).map_err(|e| e.to_string())?;

    let (spec, grid, tg) = specs::h3_gate_adaln_bf16_exact_simd(rows, width, slots, gate_slot, shift_slot, scale_slot);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[res_t, br_t, gmod_t, rmap_t, w_t, nmod_t, eps_t], &[out_gr.clone(), out_y.clone()], grid, tg)
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_gr = read_u16(&out_gr.buffer, rows * width);
    let got_y = read_u16(&out_y.buffer, rows * width);
    let mut max_gr = 0.0f32;
    let mut max_y = 0.0f32;
    for r in 0..rows {
        let mut sq = 0.0f32;
        let mut gated_row = vec![0.0f32; width];
        for c in 0..width {
            let idx = r * width + c;
            let gv = bf16_to_f32(res_b[idx]) + bf16_to_f32(br_b[idx]) * bf16_to_f32(mod_b[gate_slot * width + c]);
            let gq = bf16_to_f32(bf16_bytes(&[gv])[0]);
            gated_row[c] = gq;
            sq += gq * gq;
            max_gr = max_gr.max((bf16_to_f32(got_gr[idx]) - gq).abs());
        }
        let inv = 1.0f32 / (sq / (width as f32) + eps).sqrt();
        for c in 0..width {
            let nrm = gated_row[c] * inv * bf16_to_f32(w_b[c]);
            let shift = bf16_to_f32(mod_b[shift_slot * width + c]);
            let scale = bf16_to_f32(mod_b[scale_slot * width + c]);
            let expected = nrm * (1.0 + scale) + shift;
            max_y = max_y.max((bf16_to_f32(got_y[r * width + c]) - expected).abs());
        }
    }
    if max_gr <= 1e-3 && max_y <= 2e-2 {
        println!("GATE PASS h3_gate_adaln_bf16, {rows}x{width}, max_gr={max_gr:.6} max_y={max_y:.6}");
        Ok(())
    } else {
        Err(format!("GATE FAIL h3_gate_adaln_bf16: max_gr={max_gr:.6} max_y={max_y:.6}"))
    }
}

fn gate_h3_qkv_rope_bf16() -> Result<(), String> {
    check_h3_qkv(8, false, false)?;
    check_h3_qkv(56, true, false)?;
    check_h3_qkv(7, true, true)
}

fn check_h3_qkv(heads: usize, simd: bool, grouped: bool) -> Result<(), String> {
    use metalinfer::shapes::minimax_h3 as h3;
    let seq = h3::GATE_SEQ;
    let d = h3::HEAD_DIM;
    let rh = h3::ROPE_HALF;
    let eps = if simd { 1e-5f32 } else { 1e-6f32 };
    let inner = heads * d;

    let qkv_b = bf16_bytes(&(0..seq * inner * 3).map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02).collect::<Vec<_>>());
    let qw_b = bf16_bytes(&(0..d).map(|i| 0.9 + ((i % 19) as f32) * 0.01).collect::<Vec<_>>());
    let kw_b = bf16_bytes(&(0..d).map(|i| 0.85 + ((i % 23) as f32) * 0.01).collect::<Vec<_>>());
    let cos_b = bf16_bytes(&(0..seq * rh).map(|i| ((i as f32) * 0.07).cos()).collect::<Vec<_>>());
    let sin_b = bf16_bytes(&(0..seq * rh).map(|i| ((i as f32) * 0.07).sin()).collect::<Vec<_>>());

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let qkv_t = upload_bf16(dev, &qkv_b, &[seq, inner * 3]);
    let qw_t = upload_bf16(dev, &qw_b, &[d]);
    let kw_t = upload_bf16(dev, &kw_b, &[d]);
    let cos_t = upload_bf16(dev, &cos_b, &[seq, rh]);
    let sin_t = upload_bf16(dev, &sin_b, &[seq, rh]);
    let eps_t = upload_f32(dev, &[eps], &[1]);
    let out_q = Tensor::allocate(dev, &[seq, heads, d], DType::BF16).map_err(|e| e.to_string())?;
    let out_k = Tensor::allocate(dev, &[seq, heads, d], DType::BF16).map_err(|e| e.to_string())?;
    let out_v = Tensor::allocate(dev, &[seq, heads, d], DType::BF16).map_err(|e| e.to_string())?;

    let kernel = if simd { specs::h3_qkv_rope_bf16_simd } else { specs::h3_qkv_rope_bf16_coop };
    let (spec, grid, tg) = kernel(seq, heads, rh, grouped);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[qkv_t, qw_t, kw_t, cos_t, sin_t, eps_t], &[out_q.clone(), out_k.clone(), out_v.clone()], grid, tg)
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_q = read_u16(&out_q.buffer, seq * inner);
    let got_k = read_u16(&out_k.buffer, seq * inner);
    let got_v = read_u16(&out_v.buffer, seq * inner);
    let mut max_q = 0.0f32;
    let mut max_k = 0.0f32;
    let mut v_exact = true;
    let norm = |x: u16, inv: f32, weight: u16| {
        let value = bf16_to_f32(x) * inv;
        let w = bf16_to_f32(weight);
        if simd {
            let round = |v| bf16_to_f32(bf16_bytes(&[v])[0]);
            round(round(value) * w)
        } else {
            value * w
        }
    };
    for r in 0..seq {
        let rb = r * inner * 3;
        for h in 0..heads {
            let qb = rb + h * d * if grouped { 3 } else { 1 };
            let stride = if grouped { d } else { inner };
            let kb = qb + stride;
            let vb = qb + stride * 2;
            let mut qs = 0.0f32;
            let mut ks = 0.0f32;
            for j in 0..d {
                let qv = bf16_to_f32(qkv_b[qb + j]);
                let kv = bf16_to_f32(qkv_b[kb + j]);
                qs += qv * qv;
                ks += kv * kv;
                if got_v[(r * heads + h) * d + j] != qkv_b[vb + j] {
                    v_exact = false;
                }
            }
            let qi = 1.0f32 / (qs / (d as f32) + eps).sqrt();
            let ki = 1.0f32 / (ks / (d as f32) + eps).sqrt();
            for j in 0..rh {
                let q0 = norm(qkv_b[qb + j], qi, qw_b[j]);
                let q1 = norm(qkv_b[qb + j + rh], qi, qw_b[j + rh]);
                let k0 = norm(qkv_b[kb + j], ki, kw_b[j]);
                let k1 = norm(qkv_b[kb + j + rh], ki, kw_b[j + rh]);
                let c = bf16_to_f32(cos_b[r * rh + j]);
                let s = bf16_to_f32(sin_b[r * rh + j]);
                let oi = (r * heads + h) * d;
                max_q = max_q.max((bf16_to_f32(got_q[oi + j]) - (q0 * c - q1 * s)).abs());
                max_q = max_q.max((bf16_to_f32(got_q[oi + j + rh]) - (q1 * c + q0 * s)).abs());
                max_k = max_k.max((bf16_to_f32(got_k[oi + j]) - (k0 * c - k1 * s)).abs());
                max_k = max_k.max((bf16_to_f32(got_k[oi + j + rh]) - (k1 * c + k0 * s)).abs());
            }
        }
    }
    if v_exact && max_q <= 2e-2 && max_k <= 2e-2 {
        println!("GATE PASS h3_qkv_rope_bf16, simd={simd} grouped={grouped} seq={seq} heads={heads} D={d}, V bit-exact, max_q={max_q:.6} max_k={max_k:.6}");
        Ok(())
    } else {
        Err(format!("GATE FAIL h3_qkv_rope_bf16 simd={simd} grouped={grouped}: v_exact={v_exact} max_q={max_q:.6} max_k={max_k:.6}"))
    }
}

fn read_i8(buffer: &metal::Buffer, n: usize) -> Vec<i8> {
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const i8, n) }.to_vec()
}

fn gate_h3_quantize_bf16_int8_rows() -> Result<(), String> {
    use metalinfer::shapes::minimax_h3 as h3;
    let rows = h3::GATE_SEQ;
    let width = 512usize;
    let in_f: Vec<f32> = (0..rows * width).map(|i| (((i * 19 + 5) % 131) as f32 - 65.0) * 0.05).collect();
    let in_b = bf16_bytes(&in_f);
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let in_t = upload_bf16(dev, &in_b, &[rows, width]);
    let out_q = Tensor::allocate(dev, &[rows, width], DType::I8).map_err(|e| e.to_string())?;
    let out_s = Tensor::allocate(dev, &[rows], DType::F32).map_err(|e| e.to_string())?;
    let (spec, grid, tg) = specs::h3_quantize_bf16_int8_rows(rows, width);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[in_t], &[out_q.clone(), out_s.clone()], grid, tg)
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_q = read_i8(&out_q.buffer, rows * width);
    let got_s = read_f32(&out_s.buffer, rows);
    let mut max_s_err = 0.0f32;
    let mut max_q_err = 0i32;
    for r in 0..rows {
        let mut ma = 0.0f32;
        for c in 0..width {
            ma = ma.max(bf16_to_f32(in_b[r * width + c]).abs());
        }
        let exp_s = if ma > 0.0 { ma / 127.0 } else { 1.0 / 127.0 };
        let inv_s = if ma > 0.0 { 127.0 / ma } else { 127.0 };
        max_s_err = max_s_err.max((got_s[r] - exp_s).abs());
        for c in 0..width {
            let exp_q = (bf16_to_f32(in_b[r * width + c]) * inv_s).round_ties_even().clamp(-127.0, 127.0) as i32;
            max_q_err = max_q_err.max((got_q[r * width + c] as i32 - exp_q).abs());
        }
    }
    if max_s_err <= 1e-6 && max_q_err <= 1 {
        println!("GATE PASS h3_quantize_bf16_int8_rows, {rows}x{width}, max_s_err={max_s_err:.2e} max_q_err={max_q_err}");
        Ok(())
    } else {
        Err(format!("GATE FAIL h3_quantize_bf16_int8_rows: max_s_err={max_s_err} max_q_err={max_q_err}"))
    }
}

fn gate_h3_gate_adaln_quantize_int8() -> Result<(), String> {
    use metalinfer::shapes::minimax_h3 as h3;
    let rows = h3::GATE_SEQ;
    let width = 512usize;
    let slots = h3::MOD_SLOTS;
    let (gate_slot, shift_slot, scale_slot) = (2usize, 3usize, 4usize);
    let eps = 1e-6f32;

    let res_b = bf16_bytes(&(0..rows * width).map(|i| (((i * 7 + 3) % 89) as f32 - 44.0) * 0.02).collect::<Vec<_>>());
    let br_b = bf16_bytes(&(0..rows * width).map(|i| (((i * 11 + 5) % 97) as f32 - 48.0) * 0.02).collect::<Vec<_>>());
    let mod_b = bf16_bytes(&(0..slots * width).map(|i| (((i * 13 + 1) % 73) as f32 - 36.0) * 0.01).collect::<Vec<_>>());
    let w_b = bf16_bytes(&(0..width).map(|i| 0.8 + ((i % 29) as f32) * 0.015).collect::<Vec<_>>());
    let rmap: Vec<u32> = vec![0; rows];

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let res_t = upload_bf16(dev, &res_b, &[rows, width]);
    let br_t = upload_bf16(dev, &br_b, &[rows, width]);
    let gmod_t = upload_bf16(dev, &mod_b, &[1, slots, width]);
    let rmap_t = upload_u32(dev, &rmap, &[rows]);
    let w_t = upload_bf16(dev, &w_b, &[width]);
    let nmod_t = upload_bf16(dev, &mod_b, &[1, slots, width]);
    let eps_t = upload_f32(dev, &[eps], &[1]);
    let out_gr = Tensor::allocate(dev, &[rows, width], DType::BF16).map_err(|e| e.to_string())?;
    let out_q = Tensor::allocate(dev, &[rows, width], DType::I8).map_err(|e| e.to_string())?;
    let out_s = Tensor::allocate(dev, &[rows], DType::F32).map_err(|e| e.to_string())?;

    let (spec, grid, tg) = specs::h3_gate_adaln_quantize_int8(rows, width, slots, gate_slot, shift_slot, scale_slot);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[res_t, br_t, gmod_t, rmap_t, w_t, nmod_t, eps_t], &[out_gr.clone(), out_q.clone(), out_s.clone()], grid, tg)
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_gr = read_u16(&out_gr.buffer, rows * width);
    let got_q = read_i8(&out_q.buffer, rows * width);
    let got_s = read_f32(&out_s.buffer, rows);
    let mut max_dequant_err = 0.0f32;
    let mut max_gr_err = 0.0f32;
    for r in 0..rows {
        let mut sq = 0.0f32;
        let mut gated_row = vec![0.0f32; width];
        for c in 0..width {
            let idx = r * width + c;
            let gv = bf16_to_f32(res_b[idx]) + bf16_to_f32(br_b[idx]) * bf16_to_f32(mod_b[gate_slot * width + c]);
            let gq = bf16_to_f32(bf16_bytes(&[gv])[0]);
            gated_row[c] = gq;
            sq += gq * gq;
            max_gr_err = max_gr_err.max((bf16_to_f32(got_gr[idx]) - gq).abs());
        }
        let inv = 1.0f32 / (sq / (width as f32) + eps).sqrt();
        for c in 0..width {
            let nrm = gated_row[c] * inv * bf16_to_f32(w_b[c]);
            let shift = bf16_to_f32(mod_b[shift_slot * width + c]);
            let scale = bf16_to_f32(mod_b[scale_slot * width + c]);
            let expected = nrm * (1.0 + scale) + shift;
            let dequant = (got_q[r * width + c] as f32) * got_s[r];
            max_dequant_err = max_dequant_err.max((dequant - expected).abs());
        }
    }
    if max_gr_err == 0.0 && max_dequant_err <= 0.05 {
        println!("GATE PASS h3_gate_adaln_quantize_int8, {rows}x{width}, gr bit-exact, max_dequant_err={max_dequant_err:.6}");
        Ok(())
    } else {
        Err(format!("GATE FAIL h3_gate_adaln_quantize_int8: max_gr={max_gr_err} max_dequant={max_dequant_err}"))
    }
}

fn gate_paged_kv_write() -> Result<(), String> {
    let num_tokens = 4usize;
    let num_blocks = 8usize;
    let block_size = 16usize;
    let hkv = 4usize;
    let d = 128usize;
    let slots = vec![3i32, 19, -1, 111]; // block 0 off 3, block 1 off 3, skip, block 6 off 15

    let k_b = bf16_bytes(&(0..num_tokens * hkv * d).map(|i| (((i * 7 + 1) % 79) as f32 - 39.0) * 0.05).collect::<Vec<_>>());
    let v_b = bf16_bytes(&(0..num_tokens * hkv * d).map(|i| (((i * 11 + 3) % 83) as f32 - 41.0) * 0.05).collect::<Vec<_>>());
    let cache_len = num_blocks * block_size * hkv * d;
    let zeros = vec![0u16; cache_len];

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let k_t = upload_bf16(dev, &k_b, &[num_tokens, hkv, d]);
    let v_t = upload_bf16(dev, &v_b, &[num_tokens, hkv, d]);
    let slot_t = upload_i32(dev, &slots, &[num_tokens]);
    // Allocate existing cache buffers and mutate them IN PLACE
    let k_cache = upload_bf16(dev, &zeros, &[num_blocks, block_size, hkv, d]);
    let v_cache = upload_bf16(dev, &zeros, &[num_blocks, block_size, hkv, d]);

    let (spec, grid, tg) = specs::paged_kv_write(DType::BF16, num_tokens, num_blocks, block_size, hkv, d);
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &[k_t, v_t, slot_t], &[k_cache.clone(), v_cache.clone()], grid, tg)
        .map_err(|e| e.to_string())?;
    stream.run();

    let got_k = read_u16(&k_cache.buffer, cache_len);
    let got_v = read_u16(&v_cache.buffer, cache_len);
    for (tok, &slot) in slots.iter().enumerate() {
        if slot < 0 { continue; }
        let b = (slot as usize) / block_size;
        let o = (slot as usize) % block_size;
        for h in 0..hkv {
            for j in 0..d {
                let src = (tok * hkv + h) * d + j;
                let dst = ((b * block_size + o) * hkv + h) * d + j;
                if got_k[dst] != k_b[src] || got_v[dst] != v_b[src] {
                    return Err(format!("GATE FAIL paged_kv_write mismatch at tok={tok} slot={slot}"));
                }
            }
        }
    }
    println!("GATE PASS paged_kv_write, {num_tokens} tokens -> {num_blocks}x{block_size}x{hkv}x{d}, in-place bit-exact");
    Ok(())
}

fn gate_paged_attention_decode() -> Result<(), String> {
    for (hq, hkv, d, lens, splits) in [
        (8, 2, 128, [37, 21, 0], 7),
        (8, 2, 256, [2048, 9, 1], 64),
        (16, 8, 128, [4095, 998, 0], 32),
    ] {
        check_paged_attention(hq, hkv, d, lens, splits)?;
    }
    Ok(())
}

fn check_paged_attention(hq: usize, hkv: usize, d: usize, ctx_lens: [i32; 3], splits: usize) -> Result<(), String> {
    let batch = ctx_lens.len();
    let block_size = 16usize;
    let max_blocks = (ctx_lens[0] as usize + block_size - 1) / block_size;
    let num_blocks = (max_blocks * batch).next_power_of_two();
    let bt: Vec<i32> = (0..batch * max_blocks)
        .map(|i| ((i * 37 + 13) % num_blocks) as i32)
        .collect();
    let scale = (d as f32).powf(-0.5);

    let q_b = bf16_bytes(&(0..batch * hq * d).map(|i| (((i * 7 + 3) % 53) as f32 - 26.0) * 0.04).collect::<Vec<_>>());
    let kc_b = bf16_bytes(&(0..num_blocks * block_size * hkv * d).map(|i| (((i * 13 + 5) % 61) as f32 - 30.0) * 0.03).collect::<Vec<_>>());
    let vc_b = bf16_bytes(&(0..num_blocks * block_size * hkv * d).map(|i| (((i * 17 + 7) % 67) as f32 - 33.0) * 0.03).collect::<Vec<_>>());

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let q_t = upload_bf16(dev, &q_b, &[batch, hq, d]);
    let kc_t = upload_bf16(dev, &kc_b, &[num_blocks, block_size, hkv, d]);
    let vc_t = upload_bf16(dev, &vc_b, &[num_blocks, block_size, hkv, d]);
    let bt_t = upload_i32(dev, &bt, &[batch, max_blocks]);
    let cl_t = upload_i32(dev, &ctx_lens, &[batch]);
    let sc_t = upload_f32(dev, &[scale], &[1]);
    let out_t = Tensor::allocate(dev, &[batch, hq, d], DType::BF16).map_err(|e| e.to_string())?;

    let inputs = [q_t, kc_t, vc_t, bt_t, cl_t, sc_t];
    let (spec, grid, tg) = specs::paged_attention_decode(DType::BF16, batch, hq, hkv, d, block_size, max_blocks);
    let [(partial, p_grid, p_tg), (reduce, r_grid, r_tg)] =
        specs::paged_attention_decode_split(DType::BF16, batch, hq, hkv, d, block_size, max_blocks, splits);
    let scratch = [Tensor::allocate(dev, &partial.output_shapes[0].shape, DType::F32).map_err(|e| e.to_string())?];
    let reduced = [Tensor::allocate(dev, &[batch, hq, d], DType::BF16).map_err(|e| e.to_string())?];
    let mut stream = launcher.device().stream();
    launcher
        .launch(&mut stream, &spec, &inputs, std::slice::from_ref(&out_t), grid, tg)
        .map_err(|e| e.to_string())?;
    launcher
        .launch(&mut stream, &partial, &inputs, &scratch, p_grid, p_tg)
        .map_err(|e| e.to_string())?;
    launcher
        .launch(&mut stream, &reduce, &scratch, &reduced, r_grid, r_tg)
        .map_err(|e| e.to_string())?;
    stream.run();
    let split = read_u16(&reduced[0].buffer, batch * hq * d);
    let got = read_u16(&out_t.buffer, batch * hq * d);
    let mut max_abs = 0.0f32;
    for b in 0..batch {
        let cl = ctx_lens[b] as usize;
        for h in 0..hq {
            let hk = h / (hq / hkv);
            let mut scores = Vec::with_capacity(cl);
            let mut m = f32::NEG_INFINITY;
            for t in 0..cl {
                let pb = bt[b * max_blocks + t / block_size] as usize;
                let bo = t % block_size;
                let mut dot = 0.0f32;
                for j in 0..d {
                    let qv = bf16_to_f32(q_b[(b * hq + h) * d + j]) * scale;
                    let kv = bf16_to_f32(kc_b[((pb * block_size + bo) * hkv + hk) * d + j]);
                    dot += qv * kv;
                }
                m = m.max(dot);
                scores.push(dot);
            }
            let mut l = 0.0f32;
            let mut acc = vec![0.0f32; d];
            for (t, &s) in scores.iter().enumerate() {
                let w = (s - m).exp();
                l += w;
                let pb = bt[b * max_blocks + t / block_size] as usize;
                let bo = t % block_size;
                for j in 0..d {
                    acc[j] += w * bf16_to_f32(vc_b[((pb * block_size + bo) * hkv + hk) * d + j]);
                }
            }
            for j in 0..d {
                let expected = if cl == 0 { 0.0 } else { acc[j] / l };
                let i = (b * hq + h) * d + j;
                for value in [got[i], split[i]].map(bf16_to_f32) {
                    if !value.is_finite() || (cl == 0 && value != 0.0) {
                        return Err(format!("invalid paged attention output at {i}"));
                    }
                    max_abs = max_abs.max((value - expected).abs());
                }
            }
        }
    }
    if max_abs <= 1e-2 {
        println!("GATE PASS paged_attention_decode, B={batch} Hq={hq} Hkv={hkv} D={d} single / {splits} splits, max_abs={max_abs:.6}");
        Ok(())
    } else {
        Err(format!("GATE FAIL paged_attention_decode: max_abs={max_abs:.6}"))
    }
}

// ---- power-loop -------------------------------------------------------------

/// Run one kernel in a tight loop for `seconds`, so a power sampler can bracket
/// a steady load window. This is the load side of `tools/power_bench.py`; it
/// validates nothing and writes no receipt of its own. It prints one line:
/// `LOOP kernel=<k> iterations=<n> calls=<c> elapsed_s=<e>`.
fn power_loop(name: &str, seconds: f64) -> Result<(), String> {
    match name {
        "packed_residual_rmsnorm" => power_loop_packed_residual_rmsnorm(seconds),
        "multirow_gemv_qkv3" => power_loop_multirow_gemv_qkv3(seconds),
        "moe_slot_plan_m4" => power_loop_moe_slot_plan_m4(seconds),
        "xattn_verify" => power_loop_xattn_verify(seconds),
        "sample_gumbel_gpu" => power_loop_sample_gumbel_gpu(seconds),
        other => Err(format!(
            "no power loop for `{other}`. Registered: packed_residual_rmsnorm, \
             multirow_gemv_qkv3, moe_slot_plan_m4, xattn_verify, sample_gumbel_gpu"
        )),
    }
}

/// Call `iteration` until `seconds` elapse. Returns the iteration count and the
/// measured elapsed time.
fn power_loop_for(
    seconds: f64,
    mut iteration: impl FnMut() -> Result<(), String>,
) -> Result<(u64, f64), String> {
    let start = Instant::now();
    let mut iterations = 0u64;
    while start.elapsed().as_secs_f64() < seconds {
        iteration()?;
        iterations += 1;
    }
    Ok((iterations, start.elapsed().as_secs_f64()))
}

fn report_power_loop(name: &str, iterations: u64, calls_per_iter: u64, seconds: f64) {
    println!(
        "LOOP kernel={name} iterations={iterations} calls={} elapsed_s={seconds:.3}",
        iterations * calls_per_iter
    );
}

fn power_loop_packed_residual_rmsnorm(seconds: f64) -> Result<(), String> {
    const BATCH: u64 = 64;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let device = launcher.device().device();
    let inputs = make_inputs(&launcher);
    let spec = specs::packed_residual_rmsnorm(EPSILON).map_err(|e| e.to_string())?;
    let packed = Tensor::allocate(device, &[2 * WIDTH], DType::BF16).map_err(|e| e.to_string())?;
    let ins = [inputs.x.clone(), inputs.delta.clone(), inputs.weight.clone()];
    let outs = [packed];
    let compiled = launcher.compile(&spec, &ins, &outs).map_err(|e| e.to_string())?;
    let launch = || -> Result<(), String> {
        let mut stream = launcher.device().stream();
        for _ in 0..BATCH {
            launcher
                .encode(&mut stream, &compiled, &ins, &outs, [THREADGROUP, 1, 1], [THREADGROUP, 1, 1])
                .map_err(|e| e.to_string())?;
        }
        stream.run();
        Ok(())
    };
    launch()?;
    let (iterations, elapsed) = power_loop_for(seconds, launch)?;
    report_power_loop("packed_residual_rmsnorm", iterations, BATCH, elapsed);
    Ok(())
}

fn power_loop_multirow_gemv_qkv3(seconds: f64) -> Result<(), String> {
    const BATCH: u64 = 64;
    let rows = ik::DECODE_ROWS;
    let in_dim = ik::HIDDEN;
    let (c0, c1, c2) = (ik::QKV_Q_END, ik::QKV_K_END, ik::QKV_OUT);
    let out_dim = c2;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let mat_b = bf16_bytes(
        &(0..out_dim * in_dim)
            .map(|i| (((i * 11 + 7) % 101) as f32 - 50.0) * 0.005)
            .collect::<Vec<_>>(),
    );
    let vec3_b = bf16_bytes(
        &(0..3 * rows * in_dim)
            .map(|i| (((i * 19 + 1) % 83) as f32 - 41.0) * 0.005)
            .collect::<Vec<_>>(),
    );
    let mat = upload_bf16(dev, &mat_b, &[out_dim, in_dim]);
    let vec3 = upload_bf16(dev, &vec3_b, &[3, rows, in_dim]);
    let out = Tensor::allocate(dev, &[rows, out_dim], DType::BF16).map_err(|e| e.to_string())?;
    let (spec, grid, tg) =
        specs::multirow_gemv_qkv3(DType::BF16, rows, in_dim, out_dim, c0, c1, c2);
    let ins = [mat, vec3];
    let outs = [out];
    let compiled = launcher.compile(&spec, &ins, &outs).map_err(|e| e.to_string())?;
    let launch = || -> Result<(), String> {
        let mut stream = launcher.device().stream();
        for _ in 0..BATCH {
            launcher
                .encode(&mut stream, &compiled, &ins, &outs, grid, tg)
                .map_err(|e| e.to_string())?;
        }
        stream.run();
        Ok(())
    };
    launch()?;
    let (iterations, elapsed) = power_loop_for(seconds, launch)?;
    report_power_loop("multirow_gemv_qkv3", iterations, BATCH, elapsed);
    Ok(())
}

fn power_loop_moe_slot_plan_m4(seconds: f64) -> Result<(), String> {
    const BATCH: u64 = 64;
    let experts = ik::EXPERTS;
    let n_pairs = ik::MOE_PAIRS;
    let slot_cap = ik::MOE_PLAN_CAP;
    let idx: Vec<u32> = (0..n_pairs).map(|p| ((p * 7) % experts) as u32).collect();
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let idx_t = upload_u32(dev, &idx, &[n_pairs]);
    let plan = Tensor::allocate(dev, &[slot_cap, 5], DType::U32).map_err(|e| e.to_string())?;
    let spec = specs::moe_slot_plan_m4(experts, n_pairs, n_pairs, slot_cap);
    let ins = [idx_t];
    let outs = [plan];
    let compiled = launcher.compile(&spec, &ins, &outs).map_err(|e| e.to_string())?;
    let launch = || -> Result<(), String> {
        let mut stream = launcher.device().stream();
        for _ in 0..BATCH {
            launcher
                .encode(&mut stream, &compiled, &ins, &outs, [experts, 1, 1], [experts, 1, 1])
                .map_err(|e| e.to_string())?;
        }
        stream.run();
        Ok(())
    };
    launch()?;
    let (iterations, elapsed) = power_loop_for(seconds, launch)?;
    report_power_loop("moe_slot_plan_m4", iterations, BATCH, elapsed);
    Ok(())
}

fn power_loop_xattn_verify(seconds: f64) -> Result<(), String> {
    const BATCH: u64 = 16;
    let d = ik::HEAD_DIM;
    let hq = ik::XATTN_HQ;
    let gqa = ik::XATTN_GQA;
    let hkv = ik::XATTN_KV_HEADS;
    let rows = ik::DECODE_ROWS;
    let rel_w = ik::XATTN_REL_WIDTH;
    let window = ik::XATTN_WINDOW;
    let seq = window;
    let base = seq - rows;
    let blocks = 8usize;
    let scale = (d as f32).powf(-0.5);

    let q_b = bf16_bytes(&(0..hq * rows * d).map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.03).collect::<Vec<_>>());
    let k_b = bf16_bytes(&(0..hkv * seq * d).map(|i| (((i * 11) % 47) as f32 - 23.0) * 0.02).collect::<Vec<_>>());
    let v_b = bf16_bytes(&(0..hkv * seq * d).map(|i| (((i * 13) % 61) as f32 - 30.0) * 0.02).collect::<Vec<_>>());
    let rel_b = bf16_bytes(&(0..rows * hq * rel_w).map(|i| (((i * 5) % 23) as f32 - 11.0) * 0.03).collect::<Vec<_>>());
    let sink_b = bf16_bytes(&(0..rows * hq).map(|i| -0.5 + ((i % 16) as f32) * 0.05).collect::<Vec<_>>());

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let q_t = upload_bf16(dev, &q_b, &[1, hq, rows, d]);
    let k_t = upload_bf16(dev, &k_b, &[1, hkv, seq, d]);
    let v_t = upload_bf16(dev, &v_b, &[1, hkv, seq, d]);
    let rel_t = upload_bf16(dev, &rel_b, &[1, rows, hq, rel_w]);
    let sink_t = upload_bf16(dev, &sink_b, &[1, rows, hq]);
    let scale_t = upload_f32(dev, &[scale], &[1]);
    let dims_t = upload_i32(dev, &[base as i32], &[1]);

    let partials = Tensor::allocate(dev, &[hq * rows, blocks, d], DType::BF16).map_err(|e| e.to_string())?;
    let sums = Tensor::allocate(dev, &[hq * rows, blocks], DType::F32).map_err(|e| e.to_string())?;
    let maxs = Tensor::allocate(dev, &[hq * rows, blocks], DType::BF16).map_err(|e| e.to_string())?;
    let out = Tensor::allocate(dev, &[hq * rows, d], DType::BF16).map_err(|e| e.to_string())?;

    let p1 = specs::xattn_pass1_rows(DType::BF16, d, hq, gqa, rows, rel_w, window, blocks);
    let p2 = specs::xattn_pass2(DType::BF16, d, hq, rows, blocks);
    let p1_ins = [q_t, k_t, v_t, rel_t, sink_t, scale_t, dims_t];
    let p1_outs = [partials.clone(), sums.clone(), maxs.clone()];
    let p2_ins = [partials, sums, maxs];
    let p2_outs = [out];
    let c1 = launcher.compile(&p1, &p1_ins, &p1_outs).map_err(|e| e.to_string())?;
    let c2 = launcher.compile(&p2, &p2_ins, &p2_outs).map_err(|e| e.to_string())?;

    let launch = || -> Result<(), String> {
        let mut stream = launcher.device().stream();
        for _ in 0..BATCH {
            launcher
                .encode(&mut stream, &c1, &p1_ins, &p1_outs, [32 * hkv, gqa * rows, blocks], [32, gqa * rows, 1])
                .map_err(|e| e.to_string())?;
            launcher
                .encode(&mut stream, &c2, &p2_ins, &p2_outs, [hq * rows * 1024, 1, 1], [1024, 1, 1])
                .map_err(|e| e.to_string())?;
        }
        stream.run();
        Ok(())
    };
    launch()?;
    let (iterations, elapsed) = power_loop_for(seconds, launch)?;
    report_power_loop("xattn_verify", iterations, BATCH, elapsed);
    Ok(())
}

fn power_loop_sample_gumbel_gpu(seconds: f64) -> Result<(), String> {
    const BATCH: u64 = 16;
    let rows = ik::DECODE_ROWS;
    let vocab = ik::VOCAB;
    let chunk = ik::SAMPLE_CHUNK;
    let tg = 256usize;
    let nc = vocab.div_ceil(chunk);
    let seed: u64 = 0x1234_5678_9ABC_DEF0;
    let base_pos: u32 = 17;
    let inv_temp: f32 = 1.0 / 0.7;

    let logits: Vec<f32> = (0..rows * vocab)
        .map(|i| (((i * 29 + 13) % 1009) as f32 - 504.0) * 0.01)
        .collect();
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();

    let x_t = upload_f32(dev, &logits, &[rows, vocab]);
    let meta_t = upload_u32(dev, &[seed as u32, (seed >> 32) as u32, base_pos], &[3]);
    let inv_t = upload_f32(dev, &[inv_temp], &[1]);
    let pv = Tensor::allocate(dev, &[rows, nc], DType::F32).map_err(|e| e.to_string())?;
    let pi = Tensor::allocate(dev, &[rows, nc], DType::U32).map_err(|e| e.to_string())?;
    let out = Tensor::allocate(dev, &[rows], DType::U32).map_err(|e| e.to_string())?;

    let p1 = specs::sample_gumbel_p1(rows, vocab, chunk, tg);
    let p2 = specs::argmax_p2(rows, nc, tg);
    let p1_ins = [x_t, meta_t, inv_t];
    let p1_outs = [pv.clone(), pi.clone()];
    let p2_ins = [pv, pi];
    let p2_outs = [out];
    let c1 = launcher.compile(&p1, &p1_ins, &p1_outs).map_err(|e| e.to_string())?;
    let c2 = launcher.compile(&p2, &p2_ins, &p2_outs).map_err(|e| e.to_string())?;

    let launch = || -> Result<(), String> {
        let mut stream = launcher.device().stream();
        for _ in 0..BATCH {
            launcher
                .encode(&mut stream, &c1, &p1_ins, &p1_outs, [nc * tg, rows, 1], [tg, 1, 1])
                .map_err(|e| e.to_string())?;
            launcher
                .encode(&mut stream, &c2, &p2_ins, &p2_outs, [tg, rows, 1], [tg, 1, 1])
                .map_err(|e| e.to_string())?;
        }
        stream.run();
        Ok(())
    };
    launch()?;
    let (iterations, elapsed) = power_loop_for(seconds, launch)?;
    report_power_loop("sample_gumbel_gpu", iterations, BATCH, elapsed);
    Ok(())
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
