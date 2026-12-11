//! Compile-contract test for the Qwen4 hyper-connection megakernels.
//!
//! Every kernel is compiled to a real `MTLComputePipelineState` through
//! [`Launcher::compile`], which is CPU-side Metal shader compilation only, so
//! this test dispatches nothing and is safe to run while the GPU is busy. The
//! numerical gates live in `crates/metalinfer-bench/src/qwen4_hc_mega.rs`.
//!
//! Shapes come from [`metalinfer::shapes::qwen4`], the geometry the engine
//! builds this family for. Every template branch that changes the generated
//! MSL is compiled: both `BM`/`TM` variants of the up kernels and all six
//! accepted `(bits, group_size)` combinations of the quantized three.

use metalinfer::shapes::qwen4 as q;
use metalinfer::specs::qwen4_hc_mega as hc;
use metalinfer::{DType, ExactnessClass, Launcher, Tensor};

const WIDTH: usize = q::HC_COUNT * q::HIDDEN;
const LOWRANK: usize = q::HC_LOWRANK;
const OUT_N: usize = LOWRANK + q::HC_COUNT;
/// `TM` of the down pair. The engine pins it at 4.
const DOWN_TM: usize = 4;
/// The engine's default and alternative `BM`/`TM` of the up pair.
const UP_VARIANTS: [(usize, usize); 2] = [(8, 2), (4, 4)];
/// The `bits` and `group_size` values `prepare_hc_quant` accepts.
const QUANT_BITS: [usize; 2] = [4, 8];
const QUANT_GROUP_SIZES: [usize; 3] = [32, 64, 128];
/// The architecture these bodies were verified on in the engine.
const QUALIFIED: &[&str] = &["applegpu_g17d"];

fn alloc(launcher: &Launcher, shape: &[usize], dtype: DType) -> Tensor {
    Tensor::allocate(launcher.device().device(), shape, dtype).expect("allocate tensor")
}

/// Every kernel in this family declares one exactness class and one
/// `fp_contract_off` flag.
fn assert_common(spec: &metalinfer::KernelSpec, expected: ExactnessClass, fp_contract_off: bool) {
    assert_eq!(spec.exactness, expected, "{} exactness", spec.name);
    assert_eq!(spec.fp_contract_off, fp_contract_off, "{} fp contract", spec.name);
    assert_eq!(spec.qualified_architectures, QUALIFIED, "{} architectures", spec.name);
    // The header the engine passes: the MLX preamble, then the exact epilogues.
    assert!(spec.header.contains("typedef bfloat bfloat16_t;"), "{} preamble", spec.name);
    assert!(
        spec.header.contains("hc_exact_sigmoid_bf16"),
        "{} epilogues",
        spec.name
    );
}

fn template_ints(spec: &metalinfer::KernelSpec) -> Vec<(&'static str, i32)> {
    spec.templates
        .iter()
        .map(|(name, arg)| match arg {
            metalinfer::TemplateArg::Int(v) => (*name, *v),
            other => panic!("{}: template `{name}` is not an int: {other:?}", spec.name),
        })
        .collect()
}

#[test]
fn norm_kernels_compile_and_declare_their_contract() {
    let launcher = Launcher::system_default().expect("metal device");

    {
        let (spec, grid, threadgroup) = hc::hc_mega_norm_write(q::HIDDEN, q::HC_COUNT);
        assert_common(&spec, ExactnessClass::Unspecified, false);
        assert_eq!(spec.inputs, ["hin", "brn", "gte", "scl", "eps"]);
        assert_eq!(template_ints(&spec), [("HH", q::HIDDEN as i32)]);
        assert_eq!(spec.output_shapes.len(), 2);
        assert_eq!(spec.output_shapes[0].name, "won");
        assert_eq!(spec.output_shapes[0].shape, [1, 1, WIDTH]);
        assert_eq!(spec.output_shapes[0].dtype, DType::BF16);
        assert_eq!(spec.output_shapes[1].name, "normed");
        assert_eq!(spec.output_shapes[1].shape, [1, 1, WIDTH]);
        assert_eq!(spec.output_shapes[1].dtype, DType::BF16);
        // One threadgroup per stream, 512 threads of 4 reads each.
        assert_eq!(grid, [q::HIDDEN / 4, q::HC_COUNT, 1]);
        assert_eq!(threadgroup, [q::HIDDEN / 4, 1, 1]);

        let inputs = [
            alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
            alloc(&launcher, &[1, 1, q::HIDDEN], DType::BF16),
            alloc(&launcher, &[1, 1, q::HC_COUNT], DType::BF16),
            alloc(&launcher, &[1, 1, q::HC_COUNT, q::HIDDEN], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
            alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
        ];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile hc_mega_norm_write");
    }

    {
        let (spec, grid, threadgroup) = hc::hc_mega_norm_nowrite(q::HIDDEN, q::HC_COUNT);
        assert_common(&spec, ExactnessClass::Unspecified, false);
        assert_eq!(spec.inputs, ["hin", "scl", "eps"]);
        assert_eq!(template_ints(&spec), [("HH", q::HIDDEN as i32)]);
        assert_eq!(spec.output_shapes.len(), 1);
        assert_eq!(spec.output_shapes[0].name, "normed");
        assert_eq!(spec.output_shapes[0].shape, [1, 1, WIDTH]);
        assert_eq!(spec.output_shapes[0].dtype, DType::BF16);
        assert_eq!(grid, [q::HIDDEN / 4, q::HC_COUNT, 1]);
        assert_eq!(threadgroup, [q::HIDDEN / 4, 1, 1]);

        let inputs = [
            alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
            alloc(&launcher, &[1, 1, q::HC_COUNT, q::HIDDEN], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[1, 1, WIDTH], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile hc_mega_norm_nowrite");
    }
}

#[test]
fn down_kernels_compile_and_declare_their_contract() {
    let launcher = Launcher::system_default().expect("metal device");

    {
        let (spec, grid, threadgroup) = hc::hc_mega_down_inj(WIDTH, LOWRANK, q::HC_COUNT, DOWN_TM);
        assert_common(&spec, ExactnessClass::Unspecified, true);
        assert_eq!(spec.inputs, ["normed", "w_in"]);
        assert_eq!(
            template_ints(&spec),
            [
                ("IN_K", WIDTH as i32),
                ("TM", DOWN_TM as i32),
                ("OUT_N", OUT_N as i32),
                ("LOWRANK", LOWRANK as i32),
            ]
        );
        assert_eq!(spec.output_shapes.len(), 2);
        assert_eq!(spec.output_shapes[0].name, "mix_act");
        assert_eq!(spec.output_shapes[0].shape, [LOWRANK]);
        assert_eq!(spec.output_shapes[0].dtype, DType::BF16);
        assert_eq!(spec.output_shapes[1].name, "inj");
        assert_eq!(spec.output_shapes[1].shape, [1, 1, q::HC_COUNT]);
        assert_eq!(spec.output_shapes[1].dtype, DType::BF16);
        assert_eq!(grid, [OUT_N.div_ceil(DOWN_TM) * 256, 1, 1]);
        assert_eq!(threadgroup, [256, 1, 1]);

        let inputs = [
            alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
            alloc(&launcher, &[OUT_N, WIDTH], DType::BF16),
        ];
        let outputs = [
            alloc(&launcher, &[LOWRANK], DType::BF16),
            alloc(&launcher, &[1, 1, q::HC_COUNT], DType::BF16),
        ];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile hc_mega_down_inj");
    }

    {
        let (spec, grid, threadgroup) = hc::hc_mega_down_noinj(WIDTH, LOWRANK, DOWN_TM);
        assert_common(&spec, ExactnessClass::Unspecified, true);
        assert_eq!(spec.inputs, ["normed", "w_in"]);
        assert_eq!(
            template_ints(&spec),
            [
                ("IN_K", WIDTH as i32),
                ("TM", DOWN_TM as i32),
                ("OUT_N", LOWRANK as i32),
                ("LOWRANK", LOWRANK as i32),
            ]
        );
        assert_eq!(spec.output_shapes.len(), 1);
        assert_eq!(spec.output_shapes[0].name, "mix_act");
        assert_eq!(spec.output_shapes[0].shape, [LOWRANK]);
        assert_eq!(spec.output_shapes[0].dtype, DType::BF16);
        assert_eq!(grid, [LOWRANK.div_ceil(DOWN_TM) * 256, 1, 1]);
        assert_eq!(threadgroup, [256, 1, 1]);

        let inputs = [
            alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
            alloc(&launcher, &[LOWRANK, WIDTH], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[LOWRANK], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile hc_mega_down_noinj");
    }
}

#[test]
fn up_kernels_compile_for_every_bm_tm_variant() {
    let launcher = Launcher::system_default().expect("metal device");

    for (bm, tm) in UP_VARIANTS {
        let (spec, grid, threadgroup) = hc::hc_mega_up_mix(q::HIDDEN, LOWRANK, bm, tm);
        assert_common(&spec, ExactnessClass::Unspecified, true);
        assert_eq!(spec.inputs, ["mix_act", "w_up", "normed"]);
        assert_eq!(
            template_ints(&spec),
            [
                ("HH", q::HIDDEN as i32),
                ("LOWRANK", LOWRANK as i32),
                ("BM", bm as i32),
                ("TM", tm as i32),
            ]
        );
        assert_eq!(spec.output_shapes.len(), 1);
        assert_eq!(spec.output_shapes[0].name, "mixed");
        assert_eq!(spec.output_shapes[0].shape, [1, 1, q::HIDDEN]);
        assert_eq!(spec.output_shapes[0].dtype, DType::BF16);
        assert_eq!(grid, [q::HIDDEN / (bm * tm) * bm * 32, 1, 1]);
        assert_eq!(threadgroup, [bm * 32, 1, 1]);

        let inputs = [
            alloc(&launcher, &[LOWRANK], DType::BF16),
            alloc(&launcher, &[WIDTH, LOWRANK], DType::BF16),
            alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, 1, q::HIDDEN], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile hc_mega_up_mix bm={bm} tm={tm}: {e}"));
    }
}

#[test]
fn quantized_kernels_compile_for_every_bits_and_group_size() {
    let launcher = Launcher::system_default().expect("metal device");

    for bits in QUANT_BITS {
        let per_word = 32 / bits;
        for group_size in QUANT_GROUP_SIZES {
            let quantized_templates = [
                ("BITS_Q", bits as i32),
                ("GS_Q", group_size as i32),
            ];

            // hc_mega_down_q_inj
            {
                let (spec, grid, threadgroup) =
                    hc::hc_mega_down_q_inj(WIDTH, LOWRANK, q::HC_COUNT, DOWN_TM, bits, group_size);
                assert_common(&spec, ExactnessClass::Quantized, true);
                assert_eq!(spec.inputs, ["normed", "w_q", "w_s", "w_b"]);
                assert_eq!(
                    template_ints(&spec),
                    [
                        ("IN_K", WIDTH as i32),
                        ("TM", DOWN_TM as i32),
                        ("OUT_N", OUT_N as i32),
                        ("LOWRANK", LOWRANK as i32),
                        quantized_templates[0],
                        quantized_templates[1],
                    ]
                );
                assert_eq!(spec.output_shapes[0].name, "mix_act");
                assert_eq!(spec.output_shapes[0].shape, [LOWRANK]);
                assert_eq!(spec.output_shapes[1].name, "inj");
                assert_eq!(spec.output_shapes[1].shape, [1, 1, q::HC_COUNT]);
                assert_eq!(grid, [OUT_N.div_ceil(DOWN_TM) * 256, 1, 1]);
                assert_eq!(threadgroup, [256, 1, 1]);

                let inputs = [
                    alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
                    alloc(&launcher, &[OUT_N, WIDTH / per_word], DType::U32),
                    alloc(&launcher, &[OUT_N, WIDTH / group_size], DType::BF16),
                    alloc(&launcher, &[OUT_N, WIDTH / group_size], DType::BF16),
                ];
                let outputs = [
                    alloc(&launcher, &[LOWRANK], DType::BF16),
                    alloc(&launcher, &[1, 1, q::HC_COUNT], DType::BF16),
                ];
                launcher
                    .compile(&spec, &inputs, &outputs)
                    .unwrap_or_else(|e| {
                        panic!("compile hc_mega_down_q_inj bits={bits} gs={group_size}: {e}")
                    });
            }

            // hc_mega_down_q_noinj
            {
                let (spec, grid, threadgroup) =
                    hc::hc_mega_down_q_noinj(WIDTH, LOWRANK, DOWN_TM, bits, group_size);
                assert_common(&spec, ExactnessClass::Quantized, true);
                assert_eq!(spec.inputs, ["normed", "w_q", "w_s", "w_b"]);
                assert_eq!(
                    template_ints(&spec),
                    [
                        ("IN_K", WIDTH as i32),
                        ("TM", DOWN_TM as i32),
                        ("OUT_N", LOWRANK as i32),
                        ("LOWRANK", LOWRANK as i32),
                        quantized_templates[0],
                        quantized_templates[1],
                    ]
                );
                assert_eq!(spec.output_shapes.len(), 1);
                assert_eq!(spec.output_shapes[0].name, "mix_act");
                assert_eq!(spec.output_shapes[0].shape, [LOWRANK]);
                assert_eq!(grid, [LOWRANK.div_ceil(DOWN_TM) * 256, 1, 1]);
                assert_eq!(threadgroup, [256, 1, 1]);

                let inputs = [
                    alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
                    alloc(&launcher, &[LOWRANK, WIDTH / per_word], DType::U32),
                    alloc(&launcher, &[LOWRANK, WIDTH / group_size], DType::BF16),
                    alloc(&launcher, &[LOWRANK, WIDTH / group_size], DType::BF16),
                ];
                let outputs = [alloc(&launcher, &[LOWRANK], DType::BF16)];
                launcher
                    .compile(&spec, &inputs, &outputs)
                    .unwrap_or_else(|e| {
                        panic!("compile hc_mega_down_q_noinj bits={bits} gs={group_size}: {e}")
                    });
            }

            // hc_mega_up_q_mix, both BM/TM variants
            for (bm, tm) in UP_VARIANTS {
                let (spec, grid, threadgroup) =
                    hc::hc_mega_up_q_mix(q::HIDDEN, LOWRANK, bm, tm, bits, group_size);
                assert_common(&spec, ExactnessClass::Quantized, true);
                assert_eq!(spec.inputs, ["mix_act", "w_q", "w_s", "w_b", "normed"]);
                assert_eq!(
                    template_ints(&spec),
                    [
                        ("HH", q::HIDDEN as i32),
                        ("LOWRANK", LOWRANK as i32),
                        ("BM", bm as i32),
                        ("TM", tm as i32),
                        quantized_templates[0],
                        quantized_templates[1],
                    ]
                );
                assert_eq!(spec.output_shapes.len(), 1);
                assert_eq!(spec.output_shapes[0].name, "mixed");
                assert_eq!(spec.output_shapes[0].shape, [1, 1, q::HIDDEN]);
                assert_eq!(grid, [q::HIDDEN / (bm * tm) * bm * 32, 1, 1]);
                assert_eq!(threadgroup, [bm * 32, 1, 1]);

                let inputs = [
                    alloc(&launcher, &[LOWRANK], DType::BF16),
                    alloc(&launcher, &[WIDTH, LOWRANK / per_word], DType::U32),
                    alloc(&launcher, &[WIDTH, LOWRANK / group_size], DType::BF16),
                    alloc(&launcher, &[WIDTH, LOWRANK / group_size], DType::BF16),
                    alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
                ];
                let outputs = [alloc(&launcher, &[1, 1, q::HIDDEN], DType::BF16)];
                launcher
                    .compile(&spec, &inputs, &outputs)
                    .unwrap_or_else(|e| {
                        panic!(
                            "compile hc_mega_up_q_mix bits={bits} gs={group_size} bm={bm} tm={tm}: {e}"
                        )
                    });
            }
        }
    }
}

/// The generated wrapper must bind the metadata and the built-in attributes the
/// bodies name, and nothing else. The norm pair reads `thread_index_in_threadgroup`
/// and `threadgroup_position_in_grid`; nothing in this family names a `_shape`,
/// `_strides` or `_ndim` parameter, so every input binds as data alone.
#[test]
fn generated_wrapper_binds_only_data_and_the_named_attributes() {
    use metalinfer::wrapper::{self, Binding};

    let launcher = Launcher::system_default().expect("metal device");
    let (spec, _, _) = hc::hc_mega_norm_write(q::HIDDEN, q::HC_COUNT);
    let inputs = [
        alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
        alloc(&launcher, &[1, 1, q::HIDDEN], DType::BF16),
        alloc(&launcher, &[1, 1, q::HC_COUNT], DType::BF16),
        alloc(&launcher, &[1, 1, q::HC_COUNT, q::HIDDEN], DType::F32),
        alloc(&launcher, &[1], DType::F32),
    ];
    let outputs = [
        alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
        alloc(&launcher, &[1, 1, WIDTH], DType::BF16),
    ];
    let built = wrapper::build(&spec, &inputs, &outputs).expect("build hc_mega_norm_write");
    assert_eq!(
        built.bindings,
        vec![
            Binding::InputData(0),
            Binding::InputData(1),
            Binding::InputData(2),
            Binding::InputData(3),
            Binding::InputData(4),
            Binding::OutputData(0),
            Binding::OutputData(1),
        ]
    );
    // `eps` is `[1]`, so it binds as a pointer and indexes as `eps[0]`.
    assert!(built.source.contains("const device float* eps"));
    assert!(built.source.contains("device bfloat* won"));
    assert!(built.source.contains("device bfloat* normed"));
    assert!(built.source.contains("uint3 threadgroup_position_in_grid"));
    assert!(built.source.contains("uint thread_index_in_threadgroup"));
    assert!(built.source.contains("uint thread_index_in_simdgroup"));
    assert!(built.source.contains("uint simdgroup_index_in_threadgroup"));
    // The template instantiation the launcher looks the entry point up by.
    // `template_hash` maps `<2048>` to `_2048` and drops the closing bracket.
    assert_eq!(built.entry, "custom_kernel_hc_mega_norm_write__2048");
}
