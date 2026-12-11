//! Compile-contract tests for the Qwen4 sparse-attention kernels.
//!
//! `Launcher::compile` builds the MSL and compiles it to a real
//! `MTLComputePipelineState` on the CPU. Nothing is dispatched, so these tests
//! are safe to run while the GPU is busy.
//!
//! Every shape below is the Qwen4 geometry from [`metalinfer::shapes::qwen4`]
//! with the key, block and row counts kept small. The buffers are zeroed
//! placeholders: compilation binds them by shape and dtype only.

use metalinfer::shapes::qwen4;
use metalinfer::specs::qwen4_qsa as qsa;
use metalinfer::wrapper::{self, Binding};
use metalinfer::{DType, ExactnessClass, KernelSpec, Launcher, TemplateArg, Tensor};

/// Rows of one `qsa_prep_qk` launch; the engine's verify arm takes up to
/// `attn_fused.MAX_ROWS`.
const ROWS: usize = 2;
/// Keys of the SDPA fixtures: three per partition at the dense path's 128.
const KEYS: usize = 384;
/// Partitions of the select-mask and indexer fixtures.
const BLOCKS: usize = 128;
/// Qwen4's indexer block budget, `indexer_budget / indexer_compress_ratio`.
const BLOCK_TOPK: usize = 512;
/// The engine's own prewarm bank for the decode index score and select mask,
/// which is the smallest bank above `BLOCK_TOPK`.
const PREWARM_BLOCKS: usize = 1025;

fn alloc(launcher: &Launcher, shape: &[usize], dtype: DType) -> Tensor {
    Tensor::allocate(launcher.device().device(), shape, dtype).expect("allocate tensor")
}

/// Assert the contract a builder declares, apart from its dispatch.
fn assert_contract(
    spec: &KernelSpec,
    inputs: &[&str],
    templates: &[(&'static str, TemplateArg)],
    outputs: &[(&str, Vec<usize>, DType)],
    exactness: ExactnessClass,
    fp_contract_off: bool,
    row_contiguous: bool,
) {
    assert_eq!(spec.inputs, inputs);
    assert_eq!(spec.templates, templates);
    let declared: Vec<(&str, Vec<usize>, DType)> = spec
        .output_shapes
        .iter()
        .map(|o| (o.name.as_str(), o.shape.clone(), o.dtype))
        .collect();
    let expected: Vec<(&str, Vec<usize>, DType)> = outputs
        .iter()
        .map(|(name, shape, dtype)| (*name, shape.clone(), *dtype))
        .collect();
    assert_eq!(declared, expected);
    assert_eq!(spec.exactness, exactness);
    assert_eq!(spec.fp_contract_off, fp_contract_off);
    assert_eq!(spec.row_contiguous, row_contiguous);
    assert_eq!(spec.qualified_architectures, &["applegpu_g17d"]);
    assert!(!spec.atomic_outputs);
    assert_eq!(spec.init_value, None);
}

#[test]
fn qsa_specs_declare_their_contracts() {
    let d = qwen4::HEAD_DIM;
    let h = qwen4::ATTN_HEADS;
    let kh = qwen4::KV_HEADS;
    let rot = qsa::ROTARY_DIM;

    let (spec, grid, tg) = qsa::qsa_prep_qk(DType::BF16, ROWS, h, kh, d, rot, 3);
    assert_contract(
        &spec,
        &[
            "q_proj",
            "k_proj",
            "q_scale",
            "k_scale",
            "eps",
            "position_ids",
            "inv_freq",
            "position_selector",
            "rope_scale",
        ],
        &[
            ("T", TemplateArg::DType(DType::BF16)),
            ("QH", TemplateArg::Int(h as i32)),
            ("KH", TemplateArg::Int(kh as i32)),
            ("D", TemplateArg::Int(d as i32)),
            ("ROT", TemplateArg::Int(rot as i32)),
            ("POS_NDIM", TemplateArg::Int(3)),
        ],
        &[
            ("queries", vec![1, h, ROWS, d], DType::BF16),
            ("keys", vec![1, kh, ROWS, d], DType::BF16),
        ],
        ExactnessClass::Unspecified,
        true,
        true,
    );
    assert_eq!(grid, [64 * (h + kh), ROWS, 1]);
    assert_eq!(tg, [64, 1, 1]);

    let (spec, grid, tg) = qsa::qsa_decode_index_score(BLOCKS, 3);
    assert_contract(
        &spec,
        &[
            "qk_raw",
            "q_scale",
            "eps",
            "pos_id",
            "inv_freq",
            "position_selector",
            "rope_scale",
            "pooled_keys",
            "divisor",
        ],
        &[("POS_NDIM", TemplateArg::Int(3))],
        &[("order_keys", vec![BLOCKS], DType::U32)],
        ExactnessClass::Unspecified,
        true,
        true,
    );
    assert_eq!(grid, [BLOCKS.div_ceil(4) * 128, 1, 1]);
    assert_eq!(tg, [128, 1, 1]);

    let tail = 1;
    let spec = qsa::qsa_decode_select_mask(BLOCKS, 8, qwen4::INDEXER_COMPRESS_RATIO, tail);
    assert_contract(
        &spec,
        &["order_keys", "tail_arr"],
        &[
            ("K", TemplateArg::Int(8)),
            ("R", TemplateArg::Int(qwen4::INDEXER_COMPRESS_RATIO as i32)),
            ("PER", TemplateArg::Int(1)),
        ],
        &[(
            "mask",
            vec![1, 1, 1, BLOCKS * qwen4::INDEXER_COMPRESS_RATIO + tail],
            DType::Bool,
        )],
        ExactnessClass::Unspecified,
        false,
        true,
    );

    let (spec, grid, tg) =
        qsa::qsa_dense_sdpa_pass1(DType::BF16, 1, d, h, kh, qsa::DENSE_BLOCKS);
    assert_contract(
        &spec,
        &["queries", "keys", "values", "n_keys", "scale"],
        &[
            ("T", TemplateArg::DType(DType::BF16)),
            ("D", TemplateArg::Int(d as i32)),
            ("GQA", TemplateArg::Int(qsa::GQA as i32)),
            ("BLOCKS", TemplateArg::Int(qsa::DENSE_BLOCKS as i32)),
        ],
        &[
            ("partials", vec![h * qsa::DENSE_BLOCKS * d], DType::BF16),
            ("sums", vec![h * qsa::DENSE_BLOCKS], DType::F32),
            ("maxs", vec![h * qsa::DENSE_BLOCKS], DType::F32),
        ],
        ExactnessClass::Unspecified,
        false,
        false,
    );
    assert_eq!(grid, [32 * kh, qsa::GQA, qsa::DENSE_BLOCKS]);
    assert_eq!(tg, [32, qsa::GQA, 1]);

    let (spec, grid, tg) = qsa::qsa_masked_sdpa_pass1(DType::BF16, d, d, h, kh, BLOCKS);
    assert_contract(
        &spec,
        &["queries", "keys", "values", "mask", "scale"],
        &[
            ("T", TemplateArg::DType(DType::BF16)),
            ("D", TemplateArg::Int(d as i32)),
            ("V", TemplateArg::Int(d as i32)),
            ("BLOCKS", TemplateArg::Int(BLOCKS as i32)),
        ],
        &[
            ("partials", vec![h, BLOCKS, d], DType::BF16),
            ("sums", vec![h, BLOCKS], DType::F32),
            ("maxs", vec![h, BLOCKS], DType::F32),
        ],
        ExactnessClass::Unspecified,
        false,
        false,
    );
    assert_eq!(grid, [32 * kh, qsa::GQA, BLOCKS]);
    assert_eq!(tg, [32, qsa::GQA, 1]);

    let (spec, grid, tg) = qsa::qsa_sdpa_pass2_gate(DType::BF16, d, h, BLOCKS);
    assert_contract(
        &spec,
        &["partials", "sums", "maxs", "q_proj"],
        &[
            ("T", TemplateArg::DType(DType::BF16)),
            ("D", TemplateArg::Int(d as i32)),
            ("BLOCKS", TemplateArg::Int(BLOCKS as i32)),
        ],
        &[("out", vec![1, 1, h * d], DType::BF16)],
        ExactnessClass::Unspecified,
        true,
        true,
    );
    assert_eq!(grid, [h * 1024, 1, 1]);
    assert_eq!(tg, [1024, 1, 1]);

    let (spec, grid, tg) = qsa::qsa_indexer_scores(ROWS, BLOCKS);
    assert_contract(
        &spec,
        &["q", "k", "params"],
        &[],
        &[("out", vec![1, ROWS, BLOCKS], DType::F32)],
        ExactnessClass::Unspecified,
        false,
        true,
    );
    assert_eq!(grid, [BLOCKS.div_ceil(8) * 32, ROWS.div_ceil(2), 1]);
    assert_eq!(tg, [32, 1, 1]);
}

/// The wrappers bind `<name>_shape` and `<name>_strides` only where the body
/// names them, and a metadata parameter must never shift a later tensor slot.
#[test]
fn qsa_wrapper_binds_metadata_without_shifting_slots() {
    let launcher = Launcher::system_default().expect("metal device");
    let d = qwen4::HEAD_DIM;
    let h = qwen4::ATTN_HEADS;
    let kh = qwen4::KV_HEADS;

    // `qsa_prep_qk` reads no metadata: it takes the row count from
    // `threadgroups_per_grid` and the position stride from `POS_NDIM`.
    let (spec, _, _) = qsa::qsa_prep_qk(DType::BF16, ROWS, h, kh, d, qsa::ROTARY_DIM, 3);
    let inputs = [
        alloc(&launcher, &[ROWS, h * 2 * d], DType::BF16),
        alloc(&launcher, &[ROWS, kh * d], DType::BF16),
        alloc(&launcher, &[d], DType::F32),
        alloc(&launcher, &[d], DType::F32),
        alloc(&launcher, &[1], DType::F32),
        alloc(&launcher, &[3, ROWS], DType::I32),
        alloc(&launcher, &[qsa::ROTARY_DIM / 2], DType::F32),
        alloc(&launcher, &[qsa::ROTARY_DIM / 2], DType::I32),
        alloc(&launcher, &[1], DType::F32),
    ];
    let outputs = [
        alloc(&launcher, &[1, h, ROWS, d], DType::BF16),
        alloc(&launcher, &[1, kh, ROWS, d], DType::BF16),
    ];
    let built = wrapper::build(&spec, &inputs, &outputs).expect("build qsa_prep_qk");
    let data_only: Vec<Binding> = (0..9)
        .map(Binding::InputData)
        .chain((0..2).map(Binding::OutputData))
        .collect();
    assert_eq!(built.bindings, data_only);

    // `qsa_decode_index_score` names `pooled_keys_shape` and nothing else.
    let (spec, _, _) = qsa::qsa_decode_index_score(BLOCKS, 3);
    let inputs = [
        alloc(&launcher, &[4 * qwen4::INDEXER_HEAD_DIM], DType::BF16),
        alloc(&launcher, &[qwen4::INDEXER_HEAD_DIM], DType::F32),
        alloc(&launcher, &[1], DType::F32),
        alloc(&launcher, &[3], DType::I32),
        alloc(&launcher, &[qsa::ROTARY_DIM / 2], DType::F32),
        alloc(&launcher, &[qsa::ROTARY_DIM / 2], DType::I32),
        alloc(&launcher, &[1], DType::F32),
        alloc(&launcher, &[BLOCKS, qwen4::INDEXER_HEAD_DIM], DType::BF16),
        alloc(&launcher, &[1], DType::F32),
    ];
    let outputs = [alloc(&launcher, &[BLOCKS], DType::U32)];
    let built = wrapper::build(&spec, &inputs, &outputs).expect("build qsa_decode_index_score");
    assert_eq!(
        built.bindings,
        vec![
            Binding::InputData(0),
            Binding::InputData(1),
            Binding::InputData(2),
            Binding::InputData(3),
            Binding::InputData(4),
            Binding::InputData(5),
            Binding::InputData(6),
            Binding::InputData(7),
            Binding::InputShape(7),
            Binding::InputData(8),
            Binding::OutputData(0),
        ]
    );

    // `qsa_dense_sdpa_pass1` strides the cache views only.
    let (spec, _, _) = qsa::qsa_dense_sdpa_pass1(DType::BF16, 1, d, h, kh, qsa::DENSE_BLOCKS);
    let inputs = [
        alloc(&launcher, &[1, h, 1, d], DType::BF16),
        alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
        alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
        alloc(&launcher, &[1], DType::I32),
        alloc(&launcher, &[1], DType::F32),
    ];
    let outputs = [
        alloc(&launcher, &[h * qsa::DENSE_BLOCKS * d], DType::BF16),
        alloc(&launcher, &[h * qsa::DENSE_BLOCKS], DType::F32),
        alloc(&launcher, &[h * qsa::DENSE_BLOCKS], DType::F32),
    ];
    let built = wrapper::build(&spec, &inputs, &outputs).expect("build qsa_dense_sdpa_pass1");
    assert_eq!(
        built.bindings,
        vec![
            Binding::InputData(0),
            Binding::InputData(1),
            Binding::InputStrides(1),
            Binding::InputData(2),
            Binding::InputStrides(2),
            Binding::InputData(3),
            Binding::InputData(4),
            Binding::OutputData(0),
            Binding::OutputData(1),
            Binding::OutputData(2),
        ]
    );

    // `qsa_masked_sdpa_pass1` is the widest: it names the key count and the
    // strides of four of its five inputs.
    let (spec, _, _) = qsa::qsa_masked_sdpa_pass1(DType::BF16, d, d, h, kh, BLOCKS);
    let inputs = [
        alloc(&launcher, &[1, h, 1, d], DType::BF16),
        alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
        alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
        alloc(&launcher, &[1, 1, 1, KEYS], DType::Bool),
        alloc(&launcher, &[1], DType::F32),
    ];
    let outputs = [
        alloc(&launcher, &[h, BLOCKS, d], DType::BF16),
        alloc(&launcher, &[h, BLOCKS], DType::F32),
        alloc(&launcher, &[h, BLOCKS], DType::F32),
    ];
    let built = wrapper::build(&spec, &inputs, &outputs).expect("build qsa_masked_sdpa_pass1");
    assert_eq!(
        built.bindings,
        vec![
            Binding::InputData(0),
            Binding::InputStrides(0),
            Binding::InputData(1),
            Binding::InputShape(1),
            Binding::InputStrides(1),
            Binding::InputData(2),
            Binding::InputStrides(2),
            Binding::InputData(3),
            Binding::InputStrides(3),
            Binding::InputData(4),
            Binding::OutputData(0),
            Binding::OutputData(1),
            Binding::OutputData(2),
        ]
    );
}

/// `rope_scale` selects the YaRN path at run time, not at compile time, so the
/// two paths must generate the same MSL. `POS_NDIM` is a template argument and
/// must not.
#[test]
fn qsa_rope_scale_branch_is_runtime_only() {
    let launcher = Launcher::system_default().expect("metal device");
    let d = qwen4::HEAD_DIM;
    let h = qwen4::ATTN_HEADS;
    let kh = qwen4::KV_HEADS;
    let (spec, _, _) = qsa::qsa_prep_qk(DType::BF16, ROWS, h, kh, d, qsa::ROTARY_DIM, 3);
    let inputs = [
        alloc(&launcher, &[ROWS, h * 2 * d], DType::BF16),
        alloc(&launcher, &[ROWS, kh * d], DType::BF16),
        alloc(&launcher, &[d], DType::F32),
        alloc(&launcher, &[d], DType::F32),
        alloc(&launcher, &[1], DType::F32),
        alloc(&launcher, &[3, ROWS], DType::I32),
        alloc(&launcher, &[qsa::ROTARY_DIM / 2], DType::F32),
        alloc(&launcher, &[qsa::ROTARY_DIM / 2], DType::I32),
        alloc(&launcher, &[1], DType::F32),
    ];
    let outputs = [
        alloc(&launcher, &[1, h, ROWS, d], DType::BF16),
        alloc(&launcher, &[1, kh, ROWS, d], DType::BF16),
    ];
    let base = wrapper::build(&spec, &inputs, &outputs).expect("build qsa_prep_qk").source;
    // The two paths are one `if` in the body, so the source must already carry
    // both the fast and the contract-off rotation.
    assert!(base.contains("#pragma clang fp contract(off)"));
    assert!(base.contains("metal::precise::cos(angle) * rope_scale[0]"));
    assert!(base.contains("metal::cos(angle)"));

    let (spec, _, _) = qsa::qsa_prep_qk(DType::BF16, ROWS, h, kh, d, qsa::ROTARY_DIM, 2);
    let positional = wrapper::build(&spec, &inputs, &outputs)
        .expect("build qsa_prep_qk")
        .source;
    assert_ne!(base, positional);
    assert!(positional.contains("POS_NDIM == 3"));
}

#[test]
fn qsa_kernels_compile_to_metal_pipelines() {
    let launcher = Launcher::system_default().expect("metal device");
    let d = qwen4::HEAD_DIM;
    let h = qwen4::ATTN_HEADS;
    let kh = qwen4::KV_HEADS;
    let rot = qsa::ROTARY_DIM;
    let idim = qwen4::INDEXER_HEAD_DIM;

    // 1. qsa_prep_qk: both position ranks and both activation dtypes.
    for pos_ndim in [2usize, 3] {
        for dtype in [DType::BF16, DType::F16] {
            let (spec, _, _) = qsa::qsa_prep_qk(dtype, ROWS, h, kh, d, rot, pos_ndim);
            let inputs = [
                alloc(&launcher, &[ROWS, h * 2 * d], dtype),
                alloc(&launcher, &[ROWS, kh * d], dtype),
                alloc(&launcher, &[d], DType::F32),
                alloc(&launcher, &[d], DType::F32),
                alloc(&launcher, &[1], DType::F32),
                alloc(&launcher, &[pos_ndim, ROWS], DType::I32),
                alloc(&launcher, &[rot / 2], DType::F32),
                alloc(&launcher, &[rot / 2], DType::I32),
                alloc(&launcher, &[1], DType::F32),
            ];
            let outputs = [
                alloc(&launcher, &[1, h, ROWS, d], dtype),
                alloc(&launcher, &[1, kh, ROWS, d], dtype),
            ];
            launcher
                .compile(&spec, &inputs, &outputs)
                .unwrap_or_else(|e| panic!("compile qsa_prep_qk pos_ndim={pos_ndim} {dtype:?}: {e}"));
        }
    }

    // 2. qsa_decode_index_score: both position ranks, at the engine's own
    //    prewarm bank so the dispatch covers more than one threadgroup.
    for pos_ndim in [2usize, 3] {
        let (spec, _, _) = qsa::qsa_decode_index_score(PREWARM_BLOCKS, pos_ndim);
        let inputs = [
            alloc(&launcher, &[4 * idim], DType::BF16),
            alloc(&launcher, &[idim], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[pos_ndim], DType::I32),
            alloc(&launcher, &[rot / 2], DType::F32),
            alloc(&launcher, &[rot / 2], DType::I32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[PREWARM_BLOCKS, idim], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[PREWARM_BLOCKS], DType::U32)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile qsa_decode_index_score pos_ndim={pos_ndim}: {e}"));
    }

    // 3. qsa_decode_select_mask: the engine's prewarm bank (PER = 1) and a
    //    bank past one threadgroup (PER = 2), with the Qwen4 top-k and ratio.
    for blocks in [PREWARM_BLOCKS, 2 * qsa::SELECT_THREADS] {
        let spec = qsa::qsa_decode_select_mask(blocks, BLOCK_TOPK, qwen4::INDEXER_COMPRESS_RATIO, 1);
        let inputs = [
            alloc(&launcher, &[blocks], DType::U32),
            alloc(&launcher, &[1], DType::I32),
        ];
        let outputs = [alloc(
            &launcher,
            &[1, 1, 1, blocks * qwen4::INDEXER_COMPRESS_RATIO + 1],
            DType::Bool,
        )];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile qsa_decode_select_mask blocks={blocks}: {e}"));
    }

    // 4. qsa_dense_sdpa_pass1: the dense path has one partition count.
    {
        let (spec, _, _) = qsa::qsa_dense_sdpa_pass1(DType::BF16, 1, d, h, kh, qsa::DENSE_BLOCKS);
        let inputs = [
            alloc(&launcher, &[1, h, 1, d], DType::BF16),
            alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
            alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
            alloc(&launcher, &[1], DType::I32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[h * qsa::DENSE_BLOCKS * d], DType::BF16),
            alloc(&launcher, &[h * qsa::DENSE_BLOCKS], DType::F32),
            alloc(&launcher, &[h * qsa::DENSE_BLOCKS], DType::F32),
        ];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile qsa_dense_sdpa_pass1");
    }

    // 5. qsa_masked_sdpa_pass1 and 6. qsa_sdpa_pass2_gate: every partition
    //    count `_two_pass_blocks` can pick on a 'd'-class GPU.
    for blocks in qsa::MASKED_BLOCKS {
        let (spec, _, _) = qsa::qsa_masked_sdpa_pass1(DType::BF16, d, d, h, kh, blocks);
        let inputs = [
            alloc(&launcher, &[1, h, 1, d], DType::BF16),
            alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
            alloc(&launcher, &[1, kh, KEYS, d], DType::BF16),
            alloc(&launcher, &[1, 1, 1, KEYS], DType::Bool),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[h, blocks, d], DType::BF16),
            alloc(&launcher, &[h, blocks], DType::F32),
            alloc(&launcher, &[h, blocks], DType::F32),
        ];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile qsa_masked_sdpa_pass1 blocks={blocks}: {e}"));

        let (spec, _, _) = qsa::qsa_sdpa_pass2_gate(DType::BF16, d, h, blocks);
        let inputs = [
            alloc(&launcher, &[h, blocks, d], DType::BF16),
            alloc(&launcher, &[h, blocks], DType::F32),
            alloc(&launcher, &[h, blocks], DType::F32),
            alloc(&launcher, &[h * 2 * d], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, 1, h * d], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .unwrap_or_else(|e| panic!("compile qsa_sdpa_pass2_gate blocks={blocks}: {e}"));
    }

    // 7. qsa_indexer_scores: no templates, so one specialization.
    {
        let (spec, _, _) = qsa::qsa_indexer_scores(ROWS, BLOCKS);
        let inputs = [
            alloc(&launcher, &[1, 4, ROWS, idim], DType::BF16),
            alloc(&launcher, &[1, BLOCKS, idim], DType::BF16),
            alloc(&launcher, &[4], DType::I32),
        ];
        let outputs = [alloc(&launcher, &[1, ROWS, BLOCKS], DType::F32)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile qsa_indexer_scores");
    }
}

/// Geometry a caller cannot read off the spec: the output extents the bodies
/// index and the dispatch a builder derives from its arguments.
#[test]
fn qsa_geometry_follows_the_arguments() {
    let d = qwen4::HEAD_DIM;
    let h = qwen4::ATTN_HEADS;
    let kh = qwen4::KV_HEADS;

    let (spec, _, _) = qsa::qsa_dense_sdpa_pass1(DType::BF16, 3, d, h, kh, qsa::DENSE_BLOCKS);
    assert_eq!(spec.output_shapes[0].shape, vec![3 * h * qsa::DENSE_BLOCKS * d]);
    assert_eq!(spec.output_shapes[1].shape, vec![3 * h * qsa::DENSE_BLOCKS]);
    assert_eq!(spec.output_shapes[2].shape, vec![3 * h * qsa::DENSE_BLOCKS]);

    let spec = qsa::qsa_decode_select_mask(PREWARM_BLOCKS, BLOCK_TOPK, 4, 3);
    assert_eq!(spec.output_shapes[0].shape, vec![1, 1, 1, PREWARM_BLOCKS * 4 + 3]);
    assert_eq!(
        spec.templates[2],
        ("PER", TemplateArg::Int(PREWARM_BLOCKS.div_ceil(qsa::SELECT_THREADS) as i32))
    );

    let (spec, grid, _) = qsa::qsa_indexer_scores(5, 13);
    assert_eq!(spec.output_shapes[0].shape, vec![1, 5, 13]);
    assert_eq!(grid, [2 * 32, 3, 1]);
}
