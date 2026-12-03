//! Correctness gates and paired timing for `metal-kernels`.
//!
//! Usage:
//!
//! ```text
//! metal-kernels-bench gate <kernel>       # run the kernel's correctness gate
//! metal-kernels-bench bench <kernel>      # paired timing against the baseline
//! metal-kernels-bench list                # list kernels with specs and evidence
//! ```

fn main() {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "list".to_string());
    match command.as_str() {
        "list" => list(),
        "gate" | "bench" => {
            let kernel = args.next().unwrap_or_else(|| {
                eprintln!("usage: metal-kernels-bench {command} <kernel>");
                std::process::exit(2);
            });
            eprintln!("{command} for `{kernel}` is not wired yet");
            std::process::exit(2);
        }
        other => {
            eprintln!("unknown command `{other}`");
            std::process::exit(2);
        }
    }
}

fn list() {
    println!("GPU lane kernels (see kernels/gpu/ and evidence/gpu/):");
    println!("  mpp_bf16_gemm_nt            Metal 4 MPP BF16 NT GEMM");
    println!("  gated_delta_eight_lanes     Gated-DeltaNet recurrence");
    println!("  gdn_fused_prep              causal conv + SiLU + q/k/v + norm");
    println!("  packed_residual_rmsnorm     residual add + RMSNorm");
    println!("  layer_norm_modulate_4096    LayerNorm + modulation");
    println!();
    println!("ANE lane kernels (see kernels/ane/ and evidence/ane/):");
    println!("  ane_tile_handoff            GPU rows + ANE tiles to packed layout");
    println!("  ane_tile_merge              merge ANE tile shards");
    println!();
    println!("Each entry's evidence/ file holds the paired receipt and the gate.");
}
