//! Compile-contract tests for the Qwen4 MoE decode family.
//!
//! `Launcher::compile` builds a real `MTLComputePipelineState` on the CPU and
//! dispatches nothing, so this runs safely alongside a busy GPU.
//!
//! Widths come from [`metalinfer::shapes::qwen4`]. The expert count is cut to
//! [`TEST_EXPERTS`]: compilation binds buffers and never reads them, so `E` only
//! bounds the allocation, and the real `[256, ..]` stacks would cost half a
//! gigabyte per kernel. Every template branch that changes the generated MSL is
//! compiled.

use metalinfer::shapes::qwen4;
use metalinfer::specs::qwen4_moe;
use metalinfer::{DType, ExactnessClass, KernelSpec, Launcher, TemplateArg, Tensor};

const TEST_EXPERTS: usize = 2;

const ARCHITECTURE: &str = "applegpu_g17d";

fn alloc(launcher: &Launcher, shape: &[usize], dtype: DType) -> Tensor {
    Tensor::allocate(launcher.device().device(), shape, dtype).expect("allocate tensor")
}

fn template_names(spec: &KernelSpec) -> Vec<&'static str> {
    spec.templates.iter().map(|(name, _)| *name).collect()
}

/// The parts of a spec a caller depends on and a refactor could silently move.
fn assert_contract(
    spec: &KernelSpec,
    name: &str,
    inputs: &[&str],
    templates: &[&str],
    outputs: &[(&str, &[usize], DType)],
    exactness: ExactnessClass,
    fp_contract_off: bool,
) {
    assert_eq!(spec.name, name);
    assert_eq!(spec.inputs, inputs);
    assert_eq!(template_names(spec), templates);
    let declared: Vec<(&str, Vec<usize>, DType)> = spec
        .output_shapes
        .iter()
        .map(|o| (o.name.as_str(), o.shape.clone(), o.dtype))
        .collect();
    let expected: Vec<(&str, Vec<usize>, DType)> = outputs
        .iter()
        .map(|(n, shape, dtype)| (*n, shape.to_vec(), *dtype))
        .collect();
    assert_eq!(declared, expected);
    assert_eq!(spec.exactness, exactness);
    assert_eq!(spec.fp_contract_off, fp_contract_off);
    assert_eq!(spec.qualified_architectures, &[ARCHITECTURE]);
    assert!(spec.row_contiguous);
    assert!(!spec.atomic_outputs);
    assert_eq!(spec.init_value, None);
}

/// `w`/`scales`/`rhs` of the routed MXFP8 experts, sized for one kernel's `K`
/// and row count.
fn routed_experts(launcher: &Launcher, rows: usize, k: usize) -> [Tensor; 3] {
    [
        alloc(launcher, &[TEST_EXPERTS, rows, k / 4], DType::U32),
        alloc(launcher, &[TEST_EXPERTS, rows, k / 32], DType::U8),
        alloc(launcher, &[1, 1, qwen4::TOP_K], DType::U32),
    ]
}

#[test]
fn mxfp8_gather_gate_up_swiglu_declares_its_contract_and_compiles() {
    let launcher = Launcher::system_default().expect("metal device");
    let k = qwen4::HIDDEN;
    let ni = qwen4::MOE_INTERMEDIATE;
    let top_k = qwen4::TOP_K;

    // Every variant the engine's `VARIANTS` table can select.
    for (nsg, rps) in [(2usize, 1usize), (2, 2), (4, 2)] {
        let (spec, grid, threadgroup) = qwen4_moe::mxfp8_gather_gate_up_swiglu(k, ni, top_k, nsg, rps);
        assert_contract(
            &spec,
            "mxfp8_gather_gate_up_swiglu",
            &["x", "w", "scales", "rhs"],
            &["K", "NI", "NSG", "RPS"],
            &[("y", &[1, 1, top_k, 1, ni], DType::BF16)],
            ExactnessClass::BitExactMlx,
            true,
        );
        assert_eq!(spec.templates[2].1, TemplateArg::Int(nsg as i32));
        assert_eq!(grid, [32, (ni / (nsg * rps)) * nsg, top_k]);
        assert_eq!(threadgroup, [32, nsg, 1]);

        let [w, scales, rhs] = routed_experts(&launcher, 2 * ni, k);
        let inputs = [alloc(&launcher, &[1, 1, k], DType::BF16), w, scales, rhs];
        let outputs = [alloc(&launcher, &[1, 1, top_k, 1, ni], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile mxfp8_gather_gate_up_swiglu nsg={nsg} rps={rps}: {e:?}"));
    }
}

#[test]
fn mxfp8_down_shared_combine_declares_its_contract_and_compiles() {
    let launcher = Launcher::system_default().expect("metal device");
    let k = qwen4::MOE_INTERMEDIATE;
    let ks = qwen4::SHARED_EXPERT_INTERMEDIATE;
    let n = qwen4::HIDDEN;
    let top_k = qwen4::TOP_K;
    let rps = 2;
    // `proj` is `[router gate, shared gate, shared up, combine gate]`, so the
    // shared gate slice ends where the shared up slice begins.
    let s1 = qwen4::NUM_EXPERTS;
    let s2 = s1 + ks;
    let s3 = s2 + ks;

    let (spec, grid, threadgroup) =
        qwen4_moe::mxfp8_down_shared_combine(k, ks, n, top_k, rps, s1, s2, s3);
    assert_contract(
        &spec,
        "mxfp8_down_shared_combine",
        &["x_act", "w", "scales", "rhs", "scores", "proj", "w_sdown"],
        &["K", "KS", "N", "TOPK", "RPS", "S1", "S2", "S3"],
        &[("out", &[1, 1, n], DType::BF16)],
        ExactnessClass::BitExactMlx,
        true,
    );
    assert_eq!(grid, [32, (n / rps) * (top_k + 1), 1]);
    assert_eq!(threadgroup, [32, top_k + 1, 1]);

    let [w, scales, rhs] = routed_experts(&launcher, n, k);
    let inputs = [
        alloc(&launcher, &[1, 1, top_k, 1, k], DType::BF16),
        w,
        scales,
        rhs,
        alloc(&launcher, &[1, 1, top_k], DType::BF16),
        alloc(&launcher, &[1, 1, s3 + 1], DType::BF16),
        alloc(&launcher, &[n, ks], DType::BF16),
    ];
    let outputs = [alloc(&launcher, &[1, 1, n], DType::BF16)];
    launcher
        .compile(&spec, &inputs, &outputs)
        .expect("compile mxfp8_down_shared_combine");
}

#[test]
fn mxfp8_down_shared_w8_combine_declares_its_contract_and_compiles() {
    let launcher = Launcher::system_default().expect("metal device");
    let k = qwen4::MOE_INTERMEDIATE;
    let ks = qwen4::SHARED_EXPERT_INTERMEDIATE;
    let n = qwen4::HIDDEN;
    let top_k = qwen4::TOP_K;
    let rps = 2;
    // The `split_router_bf16` layout: `sgu_buf` is `[shared gate, shared up]`
    // and `gate_buf` is the same buffer, so the gate sits after both slices.
    let sg_off = 0;
    let su_off = ks;
    let gate_off = 2 * ks;

    // Every group size the engine's `seam2` guard admits.
    for gs in [32usize, 64, 128] {
        let (spec, grid, threadgroup) = qwen4_moe::mxfp8_down_shared_w8_combine(
            k, ks, gs, n, top_k, rps, sg_off, su_off, gate_off,
        );
        assert_contract(
            &spec,
            "mxfp8_down_shared_w8_combine",
            &[
                "x_act", "w", "scales", "rhs", "scores", "sgu_buf", "gate_buf", "w_sq", "w_ss",
                "w_sb",
            ],
            &["K", "KS", "GS", "N", "TOPK", "RPS", "SG_OFF", "SU_OFF", "GATE_OFF"],
            &[("out", &[1, 1, n], DType::BF16)],
            ExactnessClass::Quantized,
            true,
        );
        assert_eq!(spec.templates[2].1, TemplateArg::Int(gs as i32));
        assert_eq!(grid, [32, (n / rps) * (top_k + 1), 1]);
        assert_eq!(threadgroup, [32, top_k + 1, 1]);

        let [w, scales, rhs] = routed_experts(&launcher, n, k);
        let inputs = [
            alloc(&launcher, &[1, 1, top_k, 1, k], DType::BF16),
            w,
            scales,
            rhs,
            alloc(&launcher, &[1, 1, top_k], DType::BF16),
            alloc(&launcher, &[1, 1, gate_off + 1], DType::BF16),
            alloc(&launcher, &[1, 1, gate_off + 1], DType::BF16),
            alloc(&launcher, &[n, ks / 4], DType::U32),
            alloc(&launcher, &[n, ks / gs], DType::BF16),
            alloc(&launcher, &[n, ks / gs], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, 1, n], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile mxfp8_down_shared_w8_combine gs={gs}: {e:?}"));
    }
}

#[test]
fn moe_router_softmax_topk_declares_its_contract_and_compiles() {
    let launcher = Launcher::system_default().expect("metal device");
    let k = qwen4::TOP_K;

    // `NE = 256` gives the softmax two 128-wide passes, `NE = 128` one.
    for ne in [qwen4::NUM_EXPERTS, 128] {
        let (spec, grid, threadgroup) = qwen4_moe::moe_router_softmax_topk(ne, k);
        assert_contract(
            &spec,
            "moe_router_softmax_topk",
            &["logits"],
            &["T", "NE", "K"],
            &[
                ("indices", &[1, 1, k], DType::U32),
                ("scores", &[1, 1, k], DType::BF16),
            ],
            ExactnessClass::BitExactMlx,
            false,
        );
        assert_eq!(grid, [32, 1, 1]);
        assert_eq!(threadgroup, [32, 1, 1]);

        let inputs = [alloc(&launcher, &[1, 1, ne], DType::BF16)];
        let outputs = [
            alloc(&launcher, &[1, 1, k], DType::U32),
            alloc(&launcher, &[1, 1, k], DType::BF16),
        ];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile moe_router_softmax_topk ne={ne}: {e:?}"));
    }
}
