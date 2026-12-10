//! Compile-contract tests for the Qwen4 Gated-DeltaNet decode kernels.
//!
//! `Launcher::compile` builds the wrapper source and compiles it to a real
//! `MTLComputePipelineState` on the CPU. Nothing is dispatched, so the test is
//! safe to run while the GPU is busy.
//!
//! The Qwen4 head geometry is not yet in `metalinfer::shapes::qwen4`, so the
//! checkpoint values are the defaults here and are passed to the builders.

use metalinfer::specs::qwen4_decode;
use metalinfer::wrapper;
use metalinfer::{DType, ExactnessClass, Launcher, TemplateArg, Tensor};

/// `linear_num_key_heads`.
const HK: usize = 16;
/// `linear_num_value_heads`.
const HV: usize = 32;
/// `linear_key_head_dim`.
const DK: usize = 128;
/// `linear_value_head_dim`.
const DV: usize = 128;
/// `linear_conv_kernel_dim`.
const CONV_TAPS: usize = 4;

fn alloc(launcher: &Launcher, shape: &[usize], dtype: DType) -> Tensor {
    Tensor::allocate(launcher.device().device(), shape, dtype).expect("allocate tensor")
}

/// A shape-`[]` tensor, which the wrapper binds as a reference rather than a
/// pointer. `Tensor::allocate` refuses an empty shape, so this takes the
/// one-element buffer and clears the shape.
fn scalar(launcher: &Launcher, dtype: DType) -> Tensor {
    let mut tensor = alloc(launcher, &[1], dtype);
    tensor.shape.clear();
    tensor.strides.clear();
    tensor
}

fn gdn_tensors(launcher: &Launcher, hk: usize, hv: usize) -> (Vec<Tensor>, Vec<Tensor>) {
    let channels = 2 * hk * DK + hv * DV;
    let inputs = vec![
        alloc(launcher, &[1, 1, channels], DType::BF16),          // qkv
        alloc(launcher, &[1, 1, hv * DV], DType::BF16),          // z
        alloc(launcher, &[1, 1, hv], DType::BF16),               // b_in
        alloc(launcher, &[1, 1, hv], DType::BF16),               // a_in
        alloc(launcher, &[1, 3, channels], DType::BF16),         // conv_state
        alloc(launcher, &[channels, CONV_TAPS, 1], DType::BF16), // conv_w
        scalar(launcher, DType::BF16),                           // q_scale
        alloc(launcher, &[hv], DType::BF16),                     // A_log
        alloc(launcher, &[hv], DType::BF16),                     // dt_bias
        alloc(launcher, &[1, hv, DV, DK], DType::F32),           // state_in
        alloc(launcher, &[DV], DType::BF16),                     // norm_w
        scalar(launcher, DType::F32),                            // eps
    ];
    let outputs = vec![
        alloc(launcher, &[1, 3, channels], DType::BF16), // conv_out
        alloc(launcher, &[1, hv, DV, DK], DType::F32),   // state_out
        alloc(launcher, &[1, 1, hv * DV], DType::BF16),  // out
    ];
    (inputs, outputs)
}

fn gated_delta_tensors(
    launcher: &Launcher,
    dk: usize,
    dv: usize,
    hk: usize,
    hv: usize,
    length: usize,
) -> (Vec<Tensor>, Vec<Tensor>) {
    let inputs = vec![
        alloc(launcher, &[1, length, hk, dk], DType::BF16), // q
        alloc(launcher, &[1, length, hk, dk], DType::BF16), // k
        alloc(launcher, &[1, length, hv, dv], DType::BF16), // v
        alloc(launcher, &[1, length, hv], DType::F32),      // g
        alloc(launcher, &[1, length, hv], DType::BF16),     // beta
        alloc(launcher, &[1, hv, dv, dk], DType::F32),      // state
        scalar(launcher, DType::I32),                       // length
    ];
    let outputs = vec![
        alloc(launcher, &[1, length, hv, dv], DType::BF16), // y
        alloc(launcher, &[1, hv, dv, dk], DType::F32),      // next_state
    ];
    (inputs, outputs)
}

#[test]
fn gdn_decode_step_declares_its_contract() {
    let (spec, grid, threadgroup) = qwen4_decode::gdn_decode_step(HK, HV);
    let channels = 2 * HK * DK + HV * DV;
    assert_eq!(channels, 8192);

    assert_eq!(
        spec.inputs,
        [
            "qkv", "z", "b_in", "a_in", "conv_state", "conv_w", "q_scale", "A_log", "dt_bias",
            "state_in", "norm_w", "eps",
        ]
    );
    assert_eq!(
        spec.templates,
        [
            ("T", TemplateArg::DType(DType::BF16)),
            ("HK", TemplateArg::Int(HK as i32)),
            ("HV", TemplateArg::Int(HV as i32)),
            ("DK", TemplateArg::Int(DK as i32)),
            ("DV", TemplateArg::Int(DV as i32)),
            ("C", TemplateArg::Int(channels as i32)),
        ]
    );
    let outputs: Vec<(&str, Vec<usize>, DType)> = spec
        .output_shapes
        .iter()
        .map(|o| (o.name.as_str(), o.shape.clone(), o.dtype))
        .collect();
    assert_eq!(
        outputs,
        [
            ("conv_out", vec![1, 3, channels], DType::BF16),
            ("state_out", vec![1, HV, DV, DK], DType::F32),
            ("out", vec![1, 1, HV * DV], DType::BF16),
        ]
    );
    assert_eq!(grid, [32, DV / 8, HV]);
    assert_eq!(threadgroup, [32, DV / 8, 1]);
    assert_eq!(spec.exactness, ExactnessClass::Unspecified);
    assert!(!spec.fp_contract_off);
    assert!(!spec.atomic_outputs);
    assert_eq!(spec.init_value, None);
    assert!(spec.row_contiguous);
    assert_eq!(spec.qualified_architectures, ["applegpu_g17d"]);

    // The MLX preamble comes first, then the GDN helper header.
    let preamble = spec
        .header
        .find("METALINFER_MLX_PREAMBLE_H")
        .expect("mlx preamble");
    let helpers = spec
        .header
        .find("apxinf_gdn_softplus")
        .expect("gdn decode header");
    assert!(preamble < helpers);
}

#[test]
fn gdn_decode_step_compiles_for_accepted_head_counts() {
    let launcher = Launcher::system_default().expect("metal device");
    // Qwen4's 16 key heads over 32 value heads, then two other ratios the body
    // accepts: every value head with its own key head, and four value heads
    // sharing one key head.
    for (hk, hv) in [(HK, HV), (2, 2), (1, 4)] {
        let (spec, _, _) = qwen4_decode::gdn_decode_step(hk, hv);
        let (inputs, outputs) = gdn_tensors(&launcher, hk, hv);

        let built = wrapper::build(&spec, &inputs, &outputs).expect("build gdn_decode_step");
        assert_eq!(built.bindings.len(), inputs.len() + outputs.len());
        assert!(built
            .source
            .contains("const device bfloat& q_scale [[buffer(6)]]"));
        assert!(built
            .source
            .contains("const device float& eps [[buffer(11)]]"));

        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile gdn_decode_step HK={hk} HV={hv}: {e}"));
    }
}

#[test]
fn gated_delta_pipelined_16_declares_its_contract() {
    let length = 5;
    let (spec, grid, threadgroup) =
        qwen4_decode::gated_delta_pipelined_16(DK, DV, HK, HV, length);

    assert_eq!(spec.inputs, ["q", "k", "v", "g", "beta", "state", "length"]);
    assert_eq!(
        spec.templates,
        [
            ("InT", TemplateArg::DType(DType::BF16)),
            ("Dk", TemplateArg::Int(DK as i32)),
            ("Dv", TemplateArg::Int(DV as i32)),
            ("Hk", TemplateArg::Int(HK as i32)),
            ("Hv", TemplateArg::Int(HV as i32)),
        ]
    );
    let outputs: Vec<(&str, Vec<usize>, DType)> = spec
        .output_shapes
        .iter()
        .map(|o| (o.name.as_str(), o.shape.clone(), o.dtype))
        .collect();
    assert_eq!(
        outputs,
        [
            ("y", vec![1, length, HV, DV], DType::BF16),
            ("next_state", vec![1, HV, DV, DK], DType::F32),
        ]
    );
    assert_eq!(grid, [128 * (DV / 16), HV, 1]);
    assert_eq!(threadgroup, [128, 1, 1]);
    assert_eq!(spec.exactness, ExactnessClass::ReorderedFp32);
    assert!(!spec.fp_contract_off);
    assert!(!spec.atomic_outputs);
    assert_eq!(spec.init_value, None);
    assert!(spec.row_contiguous);
    assert_eq!(spec.qualified_architectures, ["applegpu_g17d"]);
    assert!(spec.header.is_empty());
}

#[test]
fn gated_delta_pipelined_16_compiles_for_accepted_shapes() {
    let launcher = Launcher::system_default().expect("metal device");
    // Qwen4's geometry at a short length, then the smallest head geometry the
    // contract allows (`Dk == 128`, `Dv % 16 == 0`, `Hk` dividing `Hv`) at one
    // step and across the body's 12-step block boundary.
    for (dk, dv, hk, hv, length) in [
        (DK, DV, HK, HV, 5),
        (DK, 16, 1, 1, 1),
        (DK, 32, 2, 4, 13),
    ] {
        let (spec, _, _) = qwen4_decode::gated_delta_pipelined_16(dk, dv, hk, hv, length);
        let (inputs, outputs) = gated_delta_tensors(&launcher, dk, dv, hk, hv, length);

        let built = wrapper::build(&spec, &inputs, &outputs).expect("build gated_delta_pipelined_16");
        assert_eq!(built.bindings.len(), inputs.len() + outputs.len());
        assert!(built
            .source
            .contains("const device int& length [[buffer(6)]]"));

        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile gated_delta_pipelined_16 Dv={dv} Hk={hk} Hv={hv} L={length}: {e}"));
    }
}
