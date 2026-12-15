//! Compile-only verification for the general-lane kernels ingested from
//! apxinf native/ (bare bodies). Mirrors the inkling2 compile test: real
//! MSL compilation to MTLComputePipelineState, zero GPU dispatches.

use metalinfer::specs;
use metalinfer::{wrapper, DType, KernelSpec, Launcher, Tensor};

fn alloc(launcher: &Launcher, shape: &[usize], dtype: DType) -> Tensor {
    Tensor::allocate(launcher.device().device(), shape, dtype).expect("allocate tensor")
}

fn check_mpp(launcher: &Launcher, spec: &KernelSpec, inputs: &[Tensor], outputs: &[Tensor]) {
    let device = launcher.device().device();
    if device.supports_family(metal::MTLGPUFamily::Metal4) {
        launcher.compile(spec, inputs, outputs).expect("compile MPP pipeline");
        return;
    }

    let built = wrapper::build(spec, inputs, outputs).expect("build MPP source");
    let library = device
        .new_library_with_source(&built.source, &metal::CompileOptions::new())
        .expect("compile MPP library");
    library.get_function(&built.entry, None).expect("resolve MPP entry");
    println!("{}: {} lacks Metal 4; verified MSL and entry only", spec.name, device.name());
}

#[test]
fn all_general_lane_kernels_compile_to_metal_pipelines() {
    let launcher = Launcher::system_default().expect("metal device");

    // q4_transpose_decode_f16 (N=32 rows, K=256, row0=0)
    {
        let (spec, _, _) = specs::q4_transpose_decode_f16(32, 256, 0, 32);
        let inputs = [
            alloc(&launcher, &[32, 32], DType::U32),
            alloc(&launcher, &[32, 4], DType::BF16),
            alloc(&launcher, &[32, 4], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[256, 32], DType::F16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile q4_transpose_decode_f16");
    }

    // q4_transpose_decode_bf16
    {
        let (spec, _, _) = specs::q4_transpose_decode_bf16(32, 256, 0, 32);
        let inputs = [
            alloc(&launcher, &[32, 32], DType::U32),
            alloc(&launcher, &[32, 4], DType::BF16),
            alloc(&launcher, &[32, 4], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[256, 32], DType::F16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile q4_transpose_decode_bf16");
    }

    // q4_row_decode_f16
    {
        let (spec, _, _) = specs::q4_row_decode_f16(32, 256);
        let inputs = [
            alloc(&launcher, &[32, 32], DType::U32),
            alloc(&launcher, &[32, 4], DType::BF16),
            alloc(&launcher, &[32, 4], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[32, 256], DType::F16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile q4_row_decode_f16");
    }

    // pad_rows_f16 (T=3 rows, D=64 -> padded=64)
    {
        let (spec, _, _) = specs::pad_rows_f16(3, 64);
        let inputs = [alloc(&launcher, &[1, 3, 64], DType::BF16)];
        let outputs = [alloc(&launcher, &[1, 64, 64], DType::F16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile pad_rows_f16");
    }

    // f16_gate_swiglu (K=64, N=64)
    {
        let (spec, _, _) = specs::f16_gate_swiglu(64, 64);
        let inputs = [
            alloc(&launcher, &[1, 64, 64], DType::F16),
            alloc(&launcher, &[64, 64], DType::F16),
            alloc(&launcher, &[1, 64, 64], DType::F16),
            alloc(&launcher, &[1], DType::I32),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 64], DType::F16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile f16_gate_swiglu");
    }

    // interleaved_qk_norm_rope (B=1, L=16, H=4, D=128, F16)
    {
        let spec = specs::interleaved_qk_norm_rope(DType::F16, 1, 16, 4, 128);
        let inputs = [
            alloc(&launcher, &[1, 16, 512], DType::F16),
            alloc(&launcher, &[1, 16, 512], DType::F16),
            alloc(&launcher, &[128], DType::F16),
            alloc(&launcher, &[128], DType::F16),
            alloc(&launcher, &[16, 64], DType::F32),
            alloc(&launcher, &[16, 64], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1, 4, 16, 128], DType::F16),
            alloc(&launcher, &[1, 4, 16, 128], DType::F16),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile interleaved_qk_norm_rope");
    }

    // swiglu_down_m1_packed
    {
        let (spec, _, _) = specs::swiglu_down_m1_packed();
        let inputs = [
            alloc(&launcher, &[256, 3072, 4], DType::BF16),
            alloc(&launcher, &[3072], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1024], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile swiglu_down_m1_packed");
    }

    // swiglu_gate_up_m2
    {
        let (spec, _, _) = specs::swiglu_gate_up_m2();
        let inputs = [
            alloc(&launcher, &[3072, 1024], DType::BF16),
            alloc(&launcher, &[3072, 1024], DType::BF16),
            alloc(&launcher, &[1, 2, 1024], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, 2, 3072], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile swiglu_gate_up_m2");
    }

    // f16_gemm_bf16 (T=64, K=64, N=64)
    {
        let (spec, _, _) = specs::f16_gemm_bf16(64, 64, 64);
        let inputs = [
            alloc(&launcher, &[1, 64, 64], DType::F16),
            alloc(&launcher, &[64, 64], DType::F16),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 64], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile f16_gemm_bf16");
    }

    // f16_gemm_bf16_high (T=64, K=64, NW=64 -> N=128)
    {
        let (spec, _, _) = specs::f16_gemm_bf16_high(64, 64, 64);
        let inputs = [
            alloc(&launcher, &[64, 64], DType::F16),
            alloc(&launcher, &[1, 64, 64], DType::BF16),
            alloc(&launcher, &[1, 64, 64], DType::F16),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 128], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile f16_gemm_bf16_high");
    }

    // f16_gemm_bf16_steel (T=64, K=64, N=64)
    {
        let (spec, _, _) = specs::f16_gemm_bf16_steel(64, 64, 64);
        let inputs = [
            alloc(&launcher, &[1, 64, 64], DType::F16),
            alloc(&launcher, &[64, 64], DType::F16),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 64], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile f16_gemm_bf16_steel");
    }

    // f16_gemm_bf16_wn2 (T=64, K=64, NW=64)
    {
        let (spec, _, _) = specs::f16_gemm_bf16_wn2(64, 64, 64);
        let inputs = [
            alloc(&launcher, &[1, 64, 64], DType::F16),
            alloc(&launcher, &[64, 64], DType::F16),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 64], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile f16_gemm_bf16_wn2");
    }

    // f16_gemm_bf16_wn2_copy_low (T=64, K=64, NW=64 -> N=128)
    {
        let (spec, _, _) = specs::f16_gemm_bf16_wn2_copy_low(64, 64, 64);
        let inputs = [
            alloc(&launcher, &[64, 64], DType::F16),
            alloc(&launcher, &[1, 64, 64], DType::BF16),
            alloc(&launcher, &[1, 64, 64], DType::F16),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 128], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile f16_gemm_bf16_wn2_copy_low");
    }

    // mpp_f16_gemm_bf16 (T=64, K=64, N=64)
    {
        let (spec, _, _) = specs::mpp_f16_gemm_bf16(64, 64, 64);
        let inputs = [
            alloc(&launcher, &[1, 64, 64], DType::F16),
            alloc(&launcher, &[64, 64], DType::F16),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 64], DType::BF16)];
        check_mpp(&launcher, &spec, &inputs, &outputs);
    }

    // mpp_f16_gemm_bf16_copy_low (T=64, K=64, NW=64 -> N=128)
    {
        let (spec, _, _) = specs::mpp_f16_gemm_bf16_copy_low(64, 64, 64);
        let inputs = [
            alloc(&launcher, &[64, 64], DType::F16),
            alloc(&launcher, &[1, 64, 64], DType::BF16),
            alloc(&launcher, &[1, 64, 64], DType::F16),
        ];
        let outputs = [alloc(&launcher, &[1, 64, 128], DType::BF16)];
        check_mpp(&launcher, &spec, &inputs, &outputs);
    }
}
