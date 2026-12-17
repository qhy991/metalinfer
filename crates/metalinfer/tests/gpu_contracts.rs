//! Compile-time and binding-contract tests for the Tier-1 GPU kernels.
//!
//! Uses `wrapper::build` and `Launcher::compile` (CPU-side Metal shader
//! compilation only — zero GPU dispatches), so it is safe to run even while the
//! GPU is busy with other workloads.
//!
//! Workload dimensions come from [`metalinfer::shapes`]. The buffer shapes are
//! built from the same constants; a few packing strides and derived tile counts
//! stay literal because they are kernel-internal, not workload geometry.

mod common;

use metalinfer::shapes::inkling2 as ik;
use metalinfer::specs;
use metalinfer::wrapper::{self, Binding};
use metalinfer::{DType, Launcher, TemplateArg, Tensor};

fn alloc(launcher: &Launcher, shape: &[usize], dtype: DType) -> Tensor {
    Tensor::allocate(launcher.device().device(), shape, dtype).expect("allocate tensor")
}

#[test]
fn resident_bf16_rejects_invalid_matrices_before_encoding() {
    use metalinfer::{PreparedBf16, SharedBf16};
    let launcher = Launcher::system_default().unwrap();
    let w = alloc(&launcher, &[2, 128], DType::BF16);
    assert!(PreparedBf16::prepare_many(&launcher, &[]).unwrap().is_empty());
    assert!(SharedBf16::prepare_many(&launcher, &[]).unwrap().is_empty());
    let mut strided = w.clone();
    strided.strides[0] += 1;
    let mut truncated = w.clone();
    truncated.shape[0] += 1;
    for bad in [
        strided, truncated, alloc(&launcher, &[2, 128], DType::F16),
        alloc(&launcher, &[2, 127], DType::BF16), alloc(&launcher, &[128], DType::BF16),
    ] {
        assert!(PreparedBf16::new(&launcher, &bad, None).is_err());
        assert!(PreparedBf16::new(&launcher, &w, Some(&bad)).is_err());
        assert!(SharedBf16::new(&launcher, &bad, None).is_err());
        assert!(SharedBf16::new(&launcher, &w, Some(&bad)).is_err());
    }
    let other = alloc(&launcher, &[3, 128], DType::BF16);
    assert!(PreparedBf16::new(&launcher, &w, Some(&other)).is_err());
    assert!(SharedBf16::new(&launcher, &w, Some(&other)).is_err());
}

#[test]
fn wrapper_tracks_strided_and_atomic_bindings_accurately() {
    let launcher = Launcher::system_default().expect("metal device");

    // 1. xattn_pass1_rows uses *_strides on 5 of its 7 inputs; verify every
    //    metadata binding maps back to the owning input index without shifting
    //    any subsequent input or output.
    let spec = specs::xattn_pass1_rows(
        DType::BF16,
        ik::HEAD_DIM,
        ik::XATTN_HQ,
        ik::XATTN_GQA,
        ik::DECODE_ROWS,
        ik::XATTN_REL_WIDTH,
        ik::XATTN_WINDOW,
        32,
    );
    let inputs = [
        alloc(&launcher, &[1, ik::XATTN_HQ, ik::DECODE_ROWS, ik::HEAD_DIM], DType::BF16), // q
        alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_SEQ, ik::HEAD_DIM], DType::BF16), // k
        alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_SEQ, ik::HEAD_DIM], DType::BF16), // v
        alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_HQ, ik::XATTN_REL_WIDTH], DType::BF16), // rel
        alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_HQ], DType::BF16), // sinks
        alloc(&launcher, &[1], DType::F32), // scale
        alloc(&launcher, &[1], DType::I32), // dims
    ];
    let outputs = [
        alloc(&launcher, &[ik::XATTN_HQ * ik::DECODE_ROWS, 32, ik::HEAD_DIM], DType::BF16),
        alloc(&launcher, &[ik::XATTN_HQ * ik::DECODE_ROWS, 32], DType::F32),
        alloc(&launcher, &[ik::XATTN_HQ * ik::DECODE_ROWS, 32], DType::F32),
    ];
    let built = wrapper::build(&spec, &inputs, &outputs).expect("build xattn_pass1_rows");
    assert_eq!(
        built.bindings,
        vec![
            Binding::InputData(0),
            Binding::InputStrides(0),
            Binding::InputData(1),
            Binding::InputStrides(1),
            Binding::InputData(2),
            Binding::InputStrides(2),
            Binding::InputData(3),
            Binding::InputStrides(3),
            Binding::InputData(4),
            Binding::InputStrides(4),
            Binding::InputData(5),
            Binding::InputData(6),
            Binding::OutputData(0),
            Binding::OutputData(1),
            Binding::OutputData(2),
        ]
    );

    // 2. sample_topkp_collect declares atomic_outputs + init_value(0.0).
    let collect_spec = specs::sample_topkp_collect(ik::DECODE_ROWS, ik::VOCAB, ik::TOPKP_CAP);
    assert!(collect_spec.atomic_outputs);
    assert_eq!(collect_spec.init_value, Some(0.0));
    let c_in = [
        alloc(&launcher, &[ik::DECODE_ROWS, ik::VOCAB], DType::F32),
        alloc(&launcher, &[ik::DECODE_ROWS * 2], DType::F32),
        alloc(&launcher, &[2], DType::F32),
    ];
    let c_out = [
        alloc(&launcher, &[ik::DECODE_ROWS], DType::U32),
        alloc(&launcher, &[ik::DECODE_ROWS, ik::TOPKP_CAP], DType::U32),
        alloc(&launcher, &[ik::DECODE_ROWS, ik::TOPKP_CAP], DType::U32),
    ];
    let c_built = wrapper::build(&collect_spec, &c_in, &c_out).expect("build sample_topkp_collect");
    assert!(c_built.source.contains("device atomic<uint>* counts"));
    assert!(c_built.source.contains("device atomic<uint>* c_ids"));
    assert!(c_built.source.contains("device atomic<uint>* c_vals"));
}

#[test]
fn gpu_kernels_compile_to_metal_pipelines() {
    let launcher = Launcher::system_default().expect("metal device");

    // 1. moe_slot_plan_m4
    for experts in [17, ik::EXPERTS, 384, 1024] {
        let spec = specs::moe_slot_plan_m4(experts, ik::MOE_PAIRS, ik::MOE_PAIRS, ik::MOE_PLAN_CAP);
        let inputs = [alloc(&launcher, &[ik::MOE_PAIRS], DType::U32)];
        let outputs = [alloc(&launcher, &[ik::MOE_PLAN_CAP, 5], DType::U32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile moe_slot_plan_m4");
    }

    // 2. moe_slot_m4_qmv (FP4 g16)
    for routing in [specs::MoeRouting::Slots(ik::MOE_SLOTS), specs::MoeRouting::Direct] {
        let spec = specs::moe_slot_m4_qmv(
            DType::BF16, 4, 16, ik::MOE_IN, ik::MOE_OUT, ik::DECODE_ROWS, ik::MOE_TOP_K, ik::MOE_TOP_K, routing,
        );
        let inputs = [
            alloc(&launcher, &[64, 256, 64], DType::U32),
            alloc(&launcher, &[64, 256, 32], DType::U8),
            alloc(&launcher, &[32, ik::MOE_IN], DType::BF16),
            alloc(&launcher, &[ik::MOE_SLOTS, 5], DType::U32),
        ];
        let outputs = [alloc(&launcher, &[ik::DECODE_ROWS * ik::MOE_TOP_K, ik::MOE_OUT], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile moe_slot_m4_qmv");
    }

    // 3. moe_slot_m4_qmv_swiglu (FP4 g16, with expert scale)
    for routing in [specs::MoeRouting::Slots(ik::MOE_SLOTS), specs::MoeRouting::Direct] {
        let spec = specs::moe_slot_m4_qmv_swiglu(
            DType::BF16, 4, 16, ik::MOE_IN, ik::MOE_UP, ik::DECODE_ROWS, ik::MOE_TOP_K, routing, true,
        );
        let inputs = [
            alloc(&launcher, &[64, ik::MOE_UP, 64], DType::U32),
            alloc(&launcher, &[64, ik::MOE_UP, 32], DType::U8),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::MOE_UP], DType::BF16),
            alloc(&launcher, &[ik::MOE_SLOTS, 5], DType::U32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[ik::DECODE_ROWS * ik::MOE_TOP_K, ik::MOE_OUT], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile moe_slot_m4_qmv_swiglu");
    }

    // 4. multirow_gemv_bf16
    {
        let (spec, _, _) = specs::multirow_gemv_bf16(DType::BF16, ik::DECODE_ROWS, ik::HIDDEN, ik::OUT_DIM);
        let inputs = [
            alloc(&launcher, &[ik::OUT_DIM, ik::HIDDEN], DType::BF16),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::HIDDEN], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[ik::DECODE_ROWS, ik::OUT_DIM], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile multirow_gemv_bf16");
    }

    {
        let (spec, _, _) = specs::gdn_input_gemv(1024, 16, 16);
        let bf = |shape: &[usize]| alloc(&launcher, shape, DType::BF16);
        let inputs = [bf(&[1, 1, 1024]), bf(&[6144, 1024]), bf(&[2048, 1024]),
                      bf(&[16, 1024]), bf(&[16, 1024])];
        let outputs: Vec<_> = spec.output_shapes.iter().map(|o| bf(&o.shape)).collect();
        launcher.compile(&spec, &inputs, &outputs).expect("compile gdn_input_gemv");
    }

    for (k, variant) in [(1024, specs::GdnVariant::Qwen35), (2048, specs::GdnVariant::Qwen4),
                         (4096, specs::GdnVariant::Qwen35)] {
        let spec = specs::gdn_decode_with_gates(k, DType::BF16, variant);
        let inputs: Vec<_> = (0..spec.inputs.len()).map(|i| {
            let dtype = match i {
                2 | 3 if k == 4096 => DType::U32,
                6 | 10 => DType::F32,
                _ => DType::BF16,
            };
            alloc(&launcher, &[1], dtype)
        }).collect();
        let outputs: Vec<_> = spec.output_shapes.iter()
            .map(|o| alloc(&launcher, &o.shape, o.dtype)).collect();
        launcher.compile(&spec, &inputs, &outputs).expect("compile GDN decode with gates");
    }

    for (dtype, variant) in [(DType::BF16, specs::GdnVariant::Qwen35),
                             (DType::F32, specs::GdnVariant::Qwen35),
                             (DType::BF16, specs::GdnVariant::Qwen4)] {
        let spec = specs::gdn_decode_step_with_variant(16, 16, dtype, variant);
        let bf = |shape: &[usize]| alloc(&launcher, shape, DType::BF16);
        let inputs = [
            bf(&[1, 1, 6144]), bf(&[1, 1, 16, 128]), bf(&[1, 1, 16]), bf(&[1, 1, 16]),
            bf(&[1, 3, 6144]), bf(&[6144, 4, 1]),
            alloc(&launcher, &[1, 16, 128, 128], DType::F32),
            alloc(&launcher, &[16], dtype), bf(&[16]), alloc(&launcher, &[128], dtype),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs: Vec<_> = spec.output_shapes.iter()
            .map(|o| alloc(&launcher, &o.shape, o.dtype)).collect();
        launcher.compile(&spec, &inputs, &outputs).expect("compile gdn_decode_step");

        let (spec, _, _) = specs::gdn_output_with_variant(2, 13, 5, dtype, variant);
        let inputs = [bf(&[2, 13, 5, 128]), bf(&[2, 13, 5, 128]),
                      alloc(&launcher, &[128], dtype), alloc(&launcher, &[1], DType::F32)];
        launcher.compile(&spec, &inputs, &[bf(&[2, 13, 5, 128])]).expect("compile gdn_output");
    }

    for (dtype, variant) in [(DType::BF16, specs::GdnVariant::Qwen35),
                             (DType::F32, specs::GdnVariant::Qwen35),
                             (DType::BF16, specs::GdnVariant::Qwen4)] {
        let (spec, _, _) = specs::gdn_prefill_inputs_with_variant(2, 19, 2, 4, variant);
        let bf = |shape: &[usize]| alloc(&launcher, shape, DType::BF16);
        let inputs = [
            bf(&[2, 19, 1024]), bf(&[2, 19, 4]), bf(&[2, 19, 4]), bf(&[2, 3, 1024]),
            bf(&[1024, 4, 1]), alloc(&launcher, &[4], dtype), bf(&[4]),
        ];
        let outputs: Vec<_> = spec.output_shapes.iter()
            .map(|o| alloc(&launcher, &o.shape, o.dtype)).collect();
        launcher.compile(&spec, &inputs, &outputs).expect("compile gdn_prefill_inputs");
    }

    for lanes in [4, 8, 16, 32] {
        let (spec, _, _) = specs::gated_delta_prefill(1, 19, 2, 4, lanes);
        let bf = |shape: &[usize]| alloc(&launcher, shape, DType::BF16);
        let inputs = [
            bf(&[1, 19, 2, 128]), bf(&[1, 19, 2, 128]), bf(&[1, 19, 4, 128]),
            alloc(&launcher, &[1, 19, 4], DType::F32), bf(&[1, 19, 4]),
            alloc(&launcher, &[1, 4, 128, 128], DType::F32),
        ];
        let outputs: Vec<_> = spec.output_shapes.iter()
            .map(|o| alloc(&launcher, &o.shape, o.dtype)).collect();
        launcher.compile(&spec, &inputs, &outputs).expect("compile gated_delta_prefill");
    }

    {
        let (pack, _, _) = specs::lossless_bf16_pack(17);
        let inputs = [alloc(&launcher, &[17, 128], DType::BF16)];
        let outputs = [32, 16, 1].map(|n| alloc(&launcher, &[17 * n], DType::U32));
        launcher.compile(&pack, &inputs, &outputs).expect("compile BF16 pack");
        let (pack, _, _) = specs::lossless_bf16_pack_pair(256, 7);
        let weights = || alloc(&launcher, &[7, 256], DType::BF16);
        let outputs = [32, 16, 1].map(|n| alloc(&launcher, &[28 * n], DType::U32));
        launcher.compile(&pack, &[weights(), weights()], &outputs).expect("compile paired pack");
        for paired in [false, true] {
            let groups = if paired { 28 } else { 14 };
            let (compact, _, _) = specs::lossless_bf16_compact(256, 7, paired, 3);
            let indices = || alloc(&launcher, &[groups], DType::U32);
            let inputs = [weights(), weights(), indices(), indices()];
            let outputs = [indices(), alloc(&launcher, &[3, 128], DType::BF16)];
            launcher.compile(&compact, &inputs, &outputs).expect("compile raw BF16 groups");
        }
    }
    for tm in [2, 4] {
        let (mut spec, _, _) = specs::swiglu_gemv(1, 1024, 3584);
        spec.templates.iter_mut().find(|(key, _)| *key == "TM").unwrap().1 = TemplateArg::Int(tm);
        let bf = |shape: &[usize]| alloc(&launcher, shape, DType::BF16);
        let inputs = [bf(&[3584, 1024]), bf(&[3584, 1024]), bf(&[1, 1024])];
        let outputs = [bf(&[1, 3584])];
        launcher.compile(&spec, &inputs, &outputs).expect("compile swiglu_gemv");
    }
    for (k, n, swiglu) in [(1024, 3584, true), (2048, 6144, true), (2048, 512, true),
                           (1024, 2048, false), (1024, 248320, false)] {
        let (mut pack, _, _) = specs::lossless_bf16_gemv(1, k, n, swiglu);
        let packed = [DType::U32, DType::U32, DType::U32, DType::BF16, DType::BF16]
            .map(|t| alloc(&launcher, &[1], t));
        let outputs = [alloc(&launcher, &[1, n], DType::BF16)];
        launcher.compile(&pack, &packed, &outputs).expect("compile lossless projection");
        if swiglu {
            pack.templates.iter_mut().find(|(key, _)| *key == "FUSED_SILU").unwrap().1 = TemplateArg::Int(1);
            launcher.compile(&pack, &packed, &outputs).expect("compile lossless fused SiLU");
        }
    }

    {
        let (mut spec, _, _) = specs::mpp_swiglu_gemm(128, 1024, 3584);
        let bf = |shape: &[usize]| alloc(&launcher, shape, DType::BF16);
        let inputs = [bf(&[3584, 1024]), bf(&[3584, 1024]), bf(&[128, 1024])];
        common::check_mpp(&launcher, &spec, &inputs, &[bf(&[128, 3584])]);
        spec.templates.iter_mut().find(|e| e.0 == "STRIPE").unwrap().1 = TemplateArg::Int(2);
        common::check_mpp(&launcher, &spec, &inputs, &[bf(&[128, 3584])]);
        let (qk, _, _) = specs::mpp_project_qk_norm_rope(128, 1024, 4, 2);
        let inputs = [
            bf(&[128, 1024]), bf(&[512, 1024]), bf(&[256, 1024]), bf(&[128]), bf(&[128]),
            alloc(&launcher, &[128, 128], DType::F32), alloc(&launcher, &[1], DType::F32),
        ];
        common::check_mpp(&launcher, &qk, &inputs, &[bf(&[1, 4, 128, 128]), bf(&[1, 2, 128, 128])]);
    }

    // 5. multirow_gemv_qkv3
    {
        let (spec, _, _) = specs::multirow_gemv_qkv3(
            DType::BF16, ik::DECODE_ROWS, ik::HIDDEN, ik::QKV_OUT, ik::QKV_Q_END, ik::QKV_K_END, ik::QKV_OUT,
        );
        let inputs = [
            alloc(&launcher, &[ik::QKV_OUT, ik::HIDDEN], DType::BF16),
            alloc(&launcher, &[3, ik::DECODE_ROWS, ik::HIDDEN], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[ik::DECODE_ROWS, ik::QKV_OUT], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile multirow_gemv_qkv3");
    }

    // 6. q8_screen_lm_head (R=6 exercises TM=1 path, R=4 exercises TM=2 path)
    for rows in [ik::DECODE_ROWS, 6usize] {
        let (spec, _, _) = specs::q8_screen_lm_head(
            DType::BF16, rows, ik::HIDDEN, ik::LM_VOCAB, ik::LM_VOCAB_UNPADDED,
        );
        let tm = if rows > ik::DECODE_ROWS { 1 } else { 2 };
        let ntg = ik::LM_VOCAB.div_ceil(tm * 8);
        let inputs = [
            alloc(&launcher, &[ik::LM_VOCAB, 512], DType::U32),
            alloc(&launcher, &[ik::LM_VOCAB, 32], DType::F32),
            alloc(&launcher, &[ik::LM_VOCAB, 32], DType::F32),
            alloc(&launcher, &[ik::LM_VOCAB, 32], DType::F32),
            alloc(&launcher, &[rows, ik::HIDDEN], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[rows, ik::LM_VOCAB], DType::F32),
            alloc(&launcher, &[rows, ntg], DType::F32),
        ];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile q8_screen_lm_head");
    }

    for bits in 4..=5 {
        let (spec, _, _) = specs::compact_screen_lm_head(1024, 19, bits);
        let inputs = [DType::U32, DType::BF16, DType::BF16, DType::BF16, DType::BF16,
                      DType::F32, DType::F32].map(|t| alloc(&launcher, &[1], t));
        let outputs = [0, 1].map(|_| alloc(&launcher, &[19], DType::F32));
        launcher.compile(&spec, &inputs, &outputs).expect("compile compact screen");
    }

    // 7. q8_screen_select
    {
        let spec = specs::q8_screen_select(ik::DECODE_ROWS, ik::LM_VOCAB, ik::GATHER_CAP);
        let inputs = [
            alloc(&launcher, &[ik::DECODE_ROWS, ik::LM_VOCAB], DType::F32),
            alloc(&launcher, &[ik::DECODE_ROWS], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1], DType::U32),
            alloc(&launcher, &[ik::GATHER_CAP], DType::U32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile q8_screen_select");
    }

    // 8. xattn_pass1_rows + xattn_pass2
    {
        let p1 = specs::xattn_pass1_rows(
            DType::BF16, ik::HEAD_DIM, ik::XATTN_HQ, ik::XATTN_GQA, ik::DECODE_ROWS, ik::XATTN_REL_WIDTH,
            ik::XATTN_WINDOW, 32,
        );
        let p1_in = [
            alloc(&launcher, &[1, ik::XATTN_HQ, ik::DECODE_ROWS, ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_SEQ, ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_SEQ, ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_HQ, ik::XATTN_REL_WIDTH], DType::BF16),
            alloc(&launcher, &[1, ik::XATTN_KV_HEADS, ik::XATTN_HQ], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::I32),
        ];
        let p1_out = [
            alloc(&launcher, &[ik::XATTN_HQ * ik::DECODE_ROWS, 32, ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[ik::XATTN_HQ * ik::DECODE_ROWS, 32], DType::F32),
            alloc(&launcher, &[ik::XATTN_HQ * ik::DECODE_ROWS, 32], DType::BF16),
        ];
        launcher.compile(&p1, &p1_in, &p1_out).expect("compile xattn_pass1_rows");

        let p2 = specs::xattn_pass2(DType::BF16, ik::HEAD_DIM, ik::XATTN_HQ, ik::DECODE_ROWS, 32);
        let p2_out = [alloc(&launcher, &[ik::XATTN_HQ * ik::DECODE_ROWS, ik::HEAD_DIM], DType::BF16)];
        launcher.compile(&p2, &p1_out, &p2_out).expect("compile xattn_pass2");
    }

    // 9. sample_gumbel_p1 + argmax_p2
    {
        let p1 = specs::sample_gumbel_p1(ik::DECODE_ROWS, ik::VOCAB, ik::SAMPLE_CHUNK, 256);
        let nc = ik::VOCAB.div_ceil(ik::SAMPLE_CHUNK);
        let p1_in = [
            alloc(&launcher, &[ik::DECODE_ROWS, ik::VOCAB], DType::F32),
            alloc(&launcher, &[3], DType::U32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let p1_out = [
            alloc(&launcher, &[ik::DECODE_ROWS, nc], DType::F32),
            alloc(&launcher, &[ik::DECODE_ROWS, nc], DType::U32),
        ];
        launcher.compile(&p1, &p1_in, &p1_out).expect("compile sample_gumbel_p1");

        let p2 = specs::argmax_p2(ik::DECODE_ROWS, nc, 256);
        let p2_out = [alloc(&launcher, &[ik::DECODE_ROWS], DType::U32)];
        launcher.compile(&p2, &p1_out, &p2_out).expect("compile argmax_p2");
    }

    // 10. sample_topkp_stats + sample_topkp_collect
    {
        let st = specs::sample_topkp_stats(ik::DECODE_ROWS, ik::VOCAB, 256);
        let st_in = [
            alloc(&launcher, &[ik::DECODE_ROWS, ik::VOCAB], DType::F32),
            alloc(&launcher, &[2], DType::F32),
        ];
        let st_out = [alloc(&launcher, &[ik::DECODE_ROWS * 2], DType::F32)];
        launcher.compile(&st, &st_in, &st_out).expect("compile sample_topkp_stats");

        let blocks = specs::sample_topk_blocks(ik::DECODE_ROWS, ik::VOCAB, 40);
        let shape = [ik::DECODE_ROWS, ik::VOCAB.div_ceil(2048) * 40];
        let compact = [
            alloc(&launcher, &shape, DType::F32),
            alloc(&launcher, &shape, DType::U32),
        ];
        launcher.compile(&blocks, &st_in[..1], &compact).expect("compile sample_topk_blocks");

        let select = specs::sample_topkp_select(ik::DECODE_ROWS, ik::VOCAB, 40);
        let select_in = [
            st_in[0].clone(),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::VOCAB], DType::U32),
            st_out[0].clone(),
            st_in[1].clone(),
            alloc(&launcher, &[3], DType::U32),
        ];
        let selected = [alloc(&launcher, &[ik::DECODE_ROWS], DType::I32)];
        launcher.compile(&select, &select_in, &selected).expect("compile sample_topkp_select");
        let merge = specs::sample_topkp_merge(ik::DECODE_ROWS, ik::VOCAB, 40);
        let mut merge_in = select_in;
        merge_in[..2].clone_from_slice(&compact);
        launcher.compile(&merge, &merge_in, &selected).expect("compile sample_topkp_merge");

        let (blocks, merge) = specs::sample_topkp_parallel(ik::DECODE_ROWS, ik::VOCAB, 40);
        let partials = alloc(&launcher, &blocks.output_shapes[2].shape, DType::F32);
        let parallel = [compact[0].clone(), compact[1].clone(), partials.clone()];
        launcher.compile(&blocks, &st_in, &parallel).expect("compile top-k with partial sums");
        let mut parallel_in = Vec::from(merge_in);
        parallel_in[2] = partials;
        parallel_in.push(st_in[0].clone());
        launcher.compile(&merge, &parallel_in, &selected).expect("compile parallel nucleus merge");

        let col = specs::sample_topkp_collect(ik::DECODE_ROWS, ik::VOCAB, ik::TOPKP_CAP);
        let col_in = [st_in[0].clone(), st_out[0].clone(), st_in[1].clone()];
        let col_out = [
            alloc(&launcher, &[ik::DECODE_ROWS], DType::U32),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::TOPKP_CAP], DType::U32),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::TOPKP_CAP], DType::U32),
        ];
        launcher.compile(&col, &col_in, &col_out).expect("compile sample_topkp_collect");
    }

    // 11. markov_sample_p1 + markov_sample_p2
    {
        let nc = ik::VOCAB.div_ceil(ik::SAMPLE_CHUNK);
        let p1 = specs::markov_sample_p1(ik::VOCAB, ik::SAMPLE_CHUNK, 256, true);
        let p1_in = [
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[2], DType::F32),
            alloc(&launcher, &[2], DType::U32),
            alloc(&launcher, &[1], DType::U32),
        ];
        let p1_out = [alloc(&launcher, &[nc * 5], DType::U32)];
        launcher.compile(&p1, &p1_in, &p1_out).expect("compile markov_sample_p1");

        let p2 = specs::markov_sample_p2(nc, 256);
        let p2_in = [p1_out[0].clone(), p1_in[4].clone()];
        let p2_out = [alloc(&launcher, &[2], DType::U32)];
        launcher.compile(&p2, &p2_in, &p2_out).expect("compile markov_sample_p2");
    }

    // 12. accept_len
    {
        let spec = specs::accept_len(ik::SPEC_LEN);
        let inputs = [
            alloc(&launcher, &[ik::SPEC_LEN], DType::I32),
            alloc(&launcher, &[ik::SPEC_LEN], DType::I32),
        ];
        let outputs = [alloc(&launcher, &[1], DType::I32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile accept_len");
    }

    // 13. wide_gemv
    {
        let (spec, _, _) = specs::wide_gemv(DType::BF16, ik::WIDE_ROWS, ik::HIDDEN, ik::OUT_DIM, 4, 1);
        let inputs = [
            alloc(&launcher, &[ik::OUT_DIM, ik::HIDDEN], DType::BF16),
            alloc(&launcher, &[ik::WIDE_ROWS, ik::HIDDEN], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[ik::WIDE_ROWS, ik::OUT_DIM], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile wide_gemv");
    }

    // 14. moe_combine_sorted + moe_combine_rows
    {
        let sorted = specs::moe_combine_sorted(DType::BF16, ik::DECODE_ROWS, ik::MOE_COMBINE_HD, ik::MOE_TOP_K, true);
        let s_in = [
            alloc(&launcher, &[ik::DECODE_ROWS * ik::MOE_TOP_K, ik::MOE_COMBINE_HD], DType::BF16),
            alloc(&launcher, &[ik::DECODE_ROWS * ik::MOE_TOP_K], DType::U32),
            alloc(&launcher, &[ik::DECODE_ROWS * ik::MOE_TOP_K], DType::F32),
            alloc(&launcher, &[ik::DECODE_ROWS * ik::MOE_TOP_K], DType::F32),
        ];
        let s_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::MOE_COMBINE_HD], DType::BF16)];
        launcher.compile(&sorted, &s_in, &s_out).expect("compile moe_combine_sorted");

        let rows_spec = specs::moe_combine_rows(DType::BF16, ik::DECODE_ROWS, ik::MOE_COMBINE_HD, ik::MOE_TOP_K, true);
        let r_in = [
            alloc(&launcher, &[32, ik::MOE_COMBINE_HD], DType::BF16),
            alloc(&launcher, &[32], DType::F32),
            alloc(&launcher, &[32], DType::U32),
            alloc(&launcher, &[ik::MOE_TOP_K], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let r_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::MOE_COMBINE_HD], DType::BF16)];
        launcher.compile(&rows_spec, &r_in, &r_out).expect("compile moe_combine_rows");
    }

    // 15. screen_lstar + gather_gemv + screen_final
    {
        let ntg = 16usize;
        let lstar = specs::screen_lstar(ik::DECODE_ROWS, ntg, 1024);
        let l_in = [
            alloc(&launcher, &[ik::DECODE_ROWS, ntg], DType::F32),
            alloc(&launcher, &[65536], DType::F32),
        ];
        let l_out = [alloc(&launcher, &[ik::DECODE_ROWS], DType::F32)];
        launcher.compile(&lstar, &l_in, &l_out).expect("compile screen_lstar");

        let (gather, _, _) = specs::gather_gemv(DType::BF16, ik::DECODE_ROWS, ik::HIDDEN, ik::GATHER_CAP);
        let g_in = [
            alloc(&launcher, &[ik::OUT_DIM, ik::HIDDEN], DType::BF16),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::HIDDEN], DType::BF16),
            alloc(&launcher, &[ik::GATHER_CAP], DType::U32),
            alloc(&launcher, &[1], DType::U32),
        ];
        let g_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::GATHER_CAP], DType::BF16)];
        launcher.compile(&gather, &g_in, &g_out).expect("compile gather_gemv");

        let final_spec = specs::screen_final(ik::DECODE_ROWS, ik::GATHER_CAP, 256);
        let f_in = [
            alloc(&launcher, &[ik::DECODE_ROWS, ik::GATHER_CAP], DType::BF16),
            alloc(&launcher, &[ik::GATHER_CAP], DType::U32),
            alloc(&launcher, &[1], DType::U32),
            alloc(&launcher, &[ik::OUT_DIM], DType::F32),
            alloc(&launcher, &[ik::OUT_DIM], DType::F32),
            alloc(&launcher, &[ik::DECODE_ROWS], DType::F32),
        ];
        let f_out = [alloc(&launcher, &[ik::DECODE_ROWS], DType::I32)];
        launcher.compile(&final_spec, &f_in, &f_out).expect("compile screen_final");
    }

    // 16. prefill_residual_rms + prefill_residual_out
    {
        let rms = specs::prefill_residual_rms(ik::HEAD_DIM, ik::PREFILL_ROWS, false);
        let h = alloc(&launcher, &[ik::PREFILL_ROWS, ik::HEAD_DIM], DType::F32);
        let a = alloc(&launcher, &[ik::PREFILL_ROWS, ik::HEAD_DIM], DType::F32);
        let eps = alloc(&launcher, &[1], DType::F32);
        let rms_out = [
            alloc(&launcher, &[ik::PREFILL_ROWS, ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[ik::PREFILL_ROWS, ik::HEAD_DIM], DType::F32),
        ];
        launcher
            .compile(&rms, &[h, a, eps], &rms_out)
            .expect("compile prefill_residual_rms");

        let out_spec = specs::prefill_residual_out(DType::BF16, ik::PREFILL_ROWS * ik::HEAD_DIM);
        let o_in = [
            alloc(&launcher, &[ik::PREFILL_ROWS * ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[ik::PREFILL_ROWS * ik::HEAD_DIM], DType::F32),
        ];
        let o_out = [alloc(&launcher, &[ik::PREFILL_ROWS * ik::HEAD_DIM], DType::BF16)];
        launcher
            .compile(&out_spec, &o_in, &o_out)
            .expect("compile prefill_residual_out");
    }

    // 17. markov_argmax_p1 + markov_argmax_p2
    {
        let nc = ik::VOCAB.div_ceil(ik::SAMPLE_CHUNK);
        let p1 = specs::markov_argmax_p1(ik::VOCAB, ik::SAMPLE_CHUNK, 256, true);
        let p1_in = [
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[ik::VOCAB], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let p1_out = [alloc(&launcher, &[nc * 3], DType::U32)];
        launcher.compile(&p1, &p1_in, &p1_out).expect("compile markov_argmax_p1");

        let p2 = specs::markov_argmax_p2(nc, 256);
        let p2_out = [alloc(&launcher, &[2], DType::U32)];
        launcher.compile(&p2, &p1_out, &p2_out).expect("compile markov_argmax_p2");
    }

    // 18. loopmix family
    {
        // gemv_t: R=4, K=2048, N=1024; loopmix_launch yields u=8 tn=1 sgs=4 sgs_total=256
        let (gt, _, _) = specs::loopmix_gemv_t(ik::DECODE_ROWS, ik::HIDDEN, ik::LOOPMIX_N, 8, 1, 4, 256);
        let gt_in = [
            alloc(&launcher, &[1, ik::HIDDEN, ik::LOOPMIX_N], DType::BF16),
            alloc(&launcher, &[1, ik::DECODE_ROWS, ik::HIDDEN], DType::F32),
        ];
        let gt_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::LOOPMIX_N], DType::F32)];
        launcher.compile(&gt, &gt_in, &gt_out).expect("compile loopmix_gemv_t");

        // down: paired halves, same params
        let (dn, _, _) = specs::loopmix_down(ik::DECODE_ROWS, ik::HIDDEN, ik::LOOPMIX_N, 8, 1, 4, 256);
        let dn_in = [
            alloc(&launcher, &[2, ik::HIDDEN, ik::LOOPMIX_N], DType::BF16),
            alloc(&launcher, &[2, ik::DECODE_ROWS, ik::HIDDEN], DType::F32),
        ];
        let dn_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::LOOPMIX_N], DType::F32)];
        launcher.compile(&dn, &dn_in, &dn_out).expect("compile loopmix_down");

        // down_perm: U=6 SGS=2
        let (dp, _, _) = specs::loopmix_down_perm(ik::DECODE_ROWS, ik::HIDDEN, ik::LOOPMIX_N, 256);
        let dp_in = [
            alloc(&launcher, &[2, 256, ik::LOOPMIX_N], DType::U32),
            alloc(&launcher, &[2, ik::DECODE_ROWS, ik::HIDDEN], DType::F32),
        ];
        let dp_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::LOOPMIX_N], DType::F32)];
        launcher.compile(&dp, &dp_in, &dp_out).expect("compile loopmix_down_perm");

        // gates: strided, HH=128
        let (gg, _, _) = specs::loopmix_gates(ik::DECODE_ROWS, ik::HIDDEN, ik::HEAD_DIM, 8, 1, 4, 32);
        let gg_in = [
            alloc(&launcher, &[1, ik::HIDDEN, ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[1, ik::DECODE_ROWS, ik::HIDDEN], DType::F32),
            alloc(&launcher, &[1, ik::DECODE_ROWS, 1, ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[1, ik::DECODE_ROWS, 1, ik::HEAD_DIM], DType::F32),
        ];
        let gg_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::HEAD_DIM], DType::F32)];
        launcher.compile(&gg, &gg_in, &gg_out).expect("compile loopmix_gates");
    }

    // 18b. multirow_gemv_router16 + gather_qmv_tile_swiglu
    {
        let (r16, _, _) = specs::multirow_gemv_router16(ik::DECODE_ROWS, ik::ROUTER_IN, ik::ROUTER_OUT);
        let r16_in = [
            alloc(&launcher, &[ik::ROUTER_OUT, ik::ROUTER_IN], DType::BF16),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::ROUTER_IN], DType::F32),
        ];
        let r16_out = [alloc(&launcher, &[ik::DECODE_ROWS, ik::ROUTER_OUT], DType::F32)];
        launcher.compile(&r16, &r16_in, &r16_out).expect("compile multirow_gemv_router16");

        let gqs = specs::gather_qmv_tile_swiglu(
            DType::BF16, ik::DECODE_ROWS, ik::QMV_TILE_TOP_K, ik::QMV_TILE_OUT, ik::QMV_TILE_IN, 4, 16, true,
        );
        let gqs_in = [
            alloc(&launcher, &[64, 256, 64], DType::U32),
            alloc(&launcher, &[64, 256, 32], DType::U8),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::QMV_TILE_IN], DType::BF16),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::QMV_TILE_TOP_K], DType::U32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let gqs_out = [alloc(
            &launcher,
            &[ik::DECODE_ROWS * ik::QMV_TILE_TOP_K, 1, ik::QMV_TILE_OUT / 2],
            DType::BF16,
        )];
        launcher.compile(&gqs, &gqs_in, &gqs_out).expect("compile gather_qmv_tile_swiglu");
    }

    // 19. conv_window + prefill_static_conv
    {
        let (cw, _, _) = specs::conv_window(ik::PREFILL_LENGTH, ik::CONV_CHANNELS);
        let cw_in = [
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
        ];
        let cw_out = [alloc(&launcher, &[1, 3 + ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32)];
        launcher.compile(&cw, &cw_in, &cw_out).expect("compile conv_window");

        let (sc, _, _) = specs::prefill_static_conv(DType::F32, ik::PREFILL_LENGTH, ik::CONV_CHANNELS, ik::CONV_TAPS);
        let sc_in = [
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS, ik::CONV_TAPS], DType::F32),
            alloc(&launcher, &[1, ik::CONV_TAPS - 1, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let sc_out = [
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::CONV_TAPS - 1, ik::CONV_CHANNELS], DType::F32),
        ];
        launcher.compile(&sc, &sc_in, &sc_out).expect("compile prefill_static_conv");
    }

    // 20. gather_qmv_tile + prefill_moe_swiglu_v4 + moe_swiglu_scaled
    {
        let gq = specs::gather_qmv_tile(
            DType::BF16, ik::DECODE_ROWS, ik::QMV_TILE_TOP_K, ik::QMV_TILE_OUT, ik::QMV_TILE_IN, 4, 16, false,
        );
        let gq_in = [
            alloc(&launcher, &[64, 256, 64], DType::U32),
            alloc(&launcher, &[64, 256, 32], DType::U8),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::QMV_TILE_IN], DType::BF16),
            alloc(&launcher, &[ik::DECODE_ROWS, ik::QMV_TILE_TOP_K], DType::U32),
        ];
        let gq_out = [alloc(
            &launcher,
            &[ik::DECODE_ROWS * ik::QMV_TILE_TOP_K, 1, ik::QMV_TILE_OUT],
            DType::BF16,
        )];
        launcher.compile(&gq, &gq_in, &gq_out).expect("compile gather_qmv_tile");

        let (v4, _, _) = specs::prefill_moe_swiglu_v4(DType::BF16, ik::MOE_SWIGLU_PAIRS, ik::MOE_UP, true);
        let v4_in = [
            alloc(&launcher, &[ik::MOE_SWIGLU_PAIRS, 2 * ik::MOE_UP], DType::BF16),
            alloc(&launcher, &[ik::MOE_SWIGLU_PAIRS], DType::U32),
            alloc(&launcher, &[ik::MOE_SWIGLU_PAIRS], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let v4_out = [alloc(&launcher, &[ik::MOE_SWIGLU_PAIRS, ik::MOE_UP], DType::BF16)];
        launcher.compile(&v4, &v4_in, &v4_out).expect("compile prefill_moe_swiglu_v4");

        let (ms, _, _) = specs::moe_swiglu_scaled(DType::BF16, ik::MOE_SWIGLU_PAIRS, ik::MOE_UP, true);
        launcher.compile(&ms, &v4_in, &v4_out).expect("compile moe_swiglu_scaled");
    }
}

#[test]
fn loop_glue_and_attn_kernels_compile() {
    let launcher = Launcher::system_default().expect("metal device");

    // 1. xattn_xr_probe: simd_sum butterfly parity probe
    {
        let spec = specs::xattn_xr_probe(1 << 15);
        let inputs = [alloc(&launcher, &[1], DType::U32)];
        let outputs = [alloc(&launcher, &[1 << 15], DType::U32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile xattn_xr_probe");
    }

    // 2. xattn_pass2_gate: gated reduction epilogue
    {
        let spec = specs::xattn_pass2_gate(
            DType::BF16, ik::HEAD_DIM, ik::XATTN_GATE_HQ, ik::XATTN_GATE_ROWS, 32,
        );
        let rows = ik::XATTN_GATE_HQ * ik::XATTN_GATE_ROWS;
        let inputs = [
            alloc(&launcher, &[rows, 32, ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[rows, 32], DType::F32),
            alloc(&launcher, &[rows, 32], DType::BF16),
            alloc(&launcher, &[1, ik::XATTN_GATE_HQ, ik::HEAD_DIM], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, ik::XATTN_GATE_HQ * ik::HEAD_DIM], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile xattn_pass2_gate");
    }

    // 3. nax_full_attention: NAX_KERNEL_FN calls the steel kernel from the
    //    namespace, so the MSL body must sit *inside* the [[kernel]] wrapper
    //    (the namespace body already lives in the header). Also pull in
    //    limits.h for Limits<AccumType>. Two compile-time arms: GQA=1 (one
    //    simdgroup per head, R=1) and GQA=4 (four simdgroups per head, R=4).
    {
        for (hq, hk, gqa, rel_width) in [(4usize, 4usize, 1usize, 1usize), (32, 4, 8, 4)] {
            let spec = specs::nax_full_attention(
                DType::BF16, ik::HEAD_DIM, hq, hk, 1, ik::NAX_LENGTH, rel_width, 64, 32,
            );
            let inputs = [
                alloc(&launcher, &[1, ik::NAX_LENGTH, hq, ik::HEAD_DIM], DType::BF16),
                alloc(&launcher, &[1, ik::NAX_LENGTH, hk, ik::HEAD_DIM], DType::BF16),
                alloc(&launcher, &[1, ik::NAX_LENGTH, hk, ik::HEAD_DIM], DType::BF16),
                alloc(&launcher, &[1, ik::NAX_LENGTH, hq, rel_width], DType::BF16),
                alloc(&launcher, &[1, hq], DType::BF16),
                alloc(&launcher, &[ik::NAX_LENGTH], DType::I32),
                alloc(&launcher, &[ik::NAX_LENGTH], DType::F32),
            ];
            let outputs = [alloc(&launcher, &[1, ik::NAX_LENGTH, hq, ik::HEAD_DIM], DType::BF16)];
            println!("nax_full_attention hq={hq} hk={hk} gqa={gqa}");
            common::check_mpp(&launcher, &spec, &inputs, &outputs);
        }
    }

    // 4. l2_clip_fused
    {
        let spec = specs::l2_clip_fused(
            ik::ROW_DIM, ik::L2_CLIP_HEADS, ik::L2_CLIP_LENGTH, ik::L2_CLIP_ROWS, true, true,
        );
        let inputs = [
            alloc(&launcher, &[1, ik::L2_CLIP_ROWS, ik::L2_CLIP_LENGTH, ik::ROW_DIM], DType::F32),
            alloc(&launcher, &[ik::L2_CLIP_LENGTH], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[ik::L2_CLIP_ROWS], DType::F32),
        ];
        let outputs = [alloc(
            &launcher,
            &[1, ik::L2_CLIP_ROWS, ik::L2_CLIP_LENGTH, ik::ROW_DIM],
            DType::F32,
        )];
        launcher.compile(&spec, &inputs, &outputs).expect("compile l2_clip_fused");
    }

    // 5. rms_fused
    {
        let spec = specs::rms_fused(DType::BF16, DType::BF16, DType::BF16, ik::ROW_DIM, true);
        let inputs = [
            alloc(&launcher, &[ik::DECODE_ROWS, ik::ROW_DIM], DType::BF16),
            alloc(&launcher, &[ik::ROW_DIM], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[ik::DECODE_ROWS, ik::ROW_DIM], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile rms_fused");
    }

    // 6. conv_fused: static/none, dyn/residual-start, and dyn/residual-out
    {
        // mode 0 static
        let (spec, _, _) = specs::conv_fused(
            DType::F32, DType::F32, ik::PREFILL_LENGTH, ik::CONV_CHANNELS, ik::CONV_TAPS, false, 0,
        );
        let inputs = [
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS, ik::CONV_TAPS], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::CONV_TAPS - 1 + ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile conv_fused static none");

        // mode 1 dyn, BOUNDARY false -> uses h input and strides
        let (spec1, _, _) = specs::conv_fused(
            DType::F32, DType::F32, ik::PREFILL_LENGTH, ik::CONV_CHANNELS, ik::CONV_TAPS, true, 1,
        );
        let inputs1 = [
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_TAPS, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
        ];
        let outputs1 = [
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::CONV_TAPS - 1 + ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
        ];
        launcher.compile(&spec1, &inputs1, &outputs1).expect("compile conv_fused dyn residual-start");

        // mode 2 dyn, TH=BF16
        let (spec2, _, _) = specs::conv_fused(
            DType::F32, DType::F32, ik::PREFILL_LENGTH, ik::CONV_CHANNELS, ik::CONV_TAPS, true, 2,
        );
        let inputs2 = [
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_TAPS, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
        ];
        let outputs2 = [
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::CONV_TAPS - 1 + ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
        ];
        launcher.compile(&spec2, &inputs2, &outputs2).expect("compile conv_fused dyn residual-out");
    }

    // 7. prefill_dynamic_conv
    {
        let spec = specs::prefill_dynamic_conv(
            ik::PREFILL_LENGTH, ik::CONV_CHANNELS, ik::CONV_TAPS, ik::PREFILL_CONV_HEADS,
        );
        let inputs = [
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[ik::CONV_TAPS, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::CONV_TAPS - 1, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::CONV_CHANNELS], DType::F32),
            alloc(&launcher, &[1, ik::CONV_TAPS - 1, ik::CONV_CHANNELS], DType::F32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_dynamic_conv");
    }

    // 8. prefill_mix_head + prefill_mix_head_opt
    {
        let spec = specs::prefill_mix_head(ik::PREFILL_N, ik::PREFILL_LENGTH, ik::HEAD_DIM);
        let inputs = [
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[4, 20, ik::HEAD_DIM], DType::F32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_mix_head");

        let spec_opt =
            specs::prefill_mix_head_opt(ik::PREFILL_N, ik::PREFILL_LENGTH, ik::HEAD_DIM, true);
        launcher.compile(&spec_opt, &inputs, &outputs).expect("compile prefill_mix_head_opt");
    }

    // 9. prefill_mix_tail + prefill_mix_tail_rms
    {
        let spec = specs::prefill_mix_tail(ik::PREFILL_N, ik::PREFILL_LENGTH, ik::HEAD_DIM);
        let inputs = [
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM * 2], DType::F32),
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::F32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_mix_tail");

        let spec_rms =
            specs::prefill_mix_tail_rms(DType::BF16, ik::PREFILL_N, ik::PREFILL_LENGTH, ik::HEAD_DIM, true);
        let inputs_rms = [
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM * 2], DType::F32),
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::F32),
            alloc(&launcher, &[ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs_rms = [alloc(&launcher, &[ik::PREFILL_N, 4, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::BF16)];
        launcher.compile(&spec_rms, &inputs_rms, &outputs_rms).expect("compile prefill_mix_tail_rms");
    }

    // 10. prefill_gate_out
    {
        let spec = specs::prefill_gate_out(DType::BF16, ik::PREFILL_HEADS, ik::PREFILL_LENGTH, ik::HEAD_DIM);
        let inputs = [
            alloc(&launcher, &[1, ik::PREFILL_HEADS, ik::PREFILL_LENGTH, ik::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[1, ik::PREFILL_LENGTH, ik::PREFILL_HEADS * ik::HEAD_DIM], DType::BF16),
        ];
        let outputs = [alloc(
            &launcher,
            &[1, ik::PREFILL_LENGTH, ik::PREFILL_HEADS * ik::HEAD_DIM],
            DType::BF16,
        )];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_gate_out");
    }

    // 11. attn_res (regs=false, blocks=2, queries=32)
    {
        let spec = specs::attn_res(
            ik::ATTN_RES_BLOCKS, ik::ATTN_RES_QUERIES, ik::ROW_DIM, ik::ATTN_RES_BATCH, 256, false,
        );
        let inputs = [
            alloc(&launcher, &[ik::ATTN_RES_BATCH, ik::ROW_DIM], DType::F32),
            alloc(&launcher, &[ik::ATTN_RES_BATCH, ik::ROW_DIM], DType::F32),
            alloc(&launcher, &[ik::ATTN_RES_BATCH, ik::ROW_DIM], DType::F32),
            alloc(&launcher, &[ik::ATTN_RES_QUERIES, ik::ROW_DIM], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(
            &launcher,
            &[ik::ATTN_RES_BATCH, ik::ATTN_RES_QUERIES, ik::ROW_DIM],
            DType::F32,
        )];
        launcher.compile(&spec, &inputs, &outputs).expect("compile attn_res");
    }
}

#[test]
fn host_gumbel_noise_is_deterministic_and_finite() {
    let a = specs::gumbel_noise_f32(42, 0, 123);
    let b = specs::gumbel_noise_f32(42, 0, 123);
    let c = specs::gumbel_noise_f32(42, 1, 123);
    let d = specs::gumbel_noise_f32(42, 0, 124);
    assert!(a.is_finite() && c.is_finite() && d.is_finite());
    assert_eq!(a.to_bits(), b.to_bits());
    assert_ne!(a.to_bits(), c.to_bits());
    assert_ne!(a.to_bits(), d.to_bits());
}

#[test]
fn minimax_h3_kernels_compile() {
    use metalinfer::shapes::minimax_h3 as h3;
    let launcher = Launcher::system_default().expect("Metal device");

    // 1. h3_gate_adaln_bf16_exact_simd
    {
        let (spec, _, _) = specs::h3_gate_adaln_bf16_exact_simd(
            h3::GATE_SEQ, h3::DIT_WIDTH, h3::MOD_SLOTS, 2, 3, 4,
        );
        let inputs = [
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[1, h3::MOD_SLOTS, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ], DType::U32),
            alloc(&launcher, &[h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[1, h3::MOD_SLOTS, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile h3_gate_adaln_bf16_exact_simd");
    }

    // 2. h3_qkv_rope_bf16_coop (contiguous and grouped)
    for grouped in [false, true] {
        let (spec, _, _) = specs::h3_qkv_rope_bf16_coop(
            h3::GATE_SEQ, h3::ATTN_HEADS, h3::ROPE_HALF, grouped,
        );
        let inputs = [
            alloc(&launcher, &[h3::GATE_SEQ, 3 * h3::ATTN_HEADS * h3::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[h3::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[h3::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::ROPE_HALF], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::ROPE_HALF], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[h3::GATE_SEQ, h3::ATTN_HEADS, h3::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::ATTN_HEADS, h3::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::ATTN_HEADS, h3::HEAD_DIM], DType::BF16),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile h3_qkv_rope_bf16_coop");
        let (simd, _, _) = specs::h3_qkv_rope_bf16_simd(
            h3::GATE_SEQ, h3::ATTN_HEADS, h3::ROPE_HALF, grouped,
        );
        launcher.compile(&simd, &inputs, &outputs).expect("compile h3_qkv_rope_bf16_simd");
    }
}

#[test]
fn dit_and_quant_kernels_compile() {
    use metalinfer::shapes::minimax_h3 as h3;
    let launcher = Launcher::system_default().expect("Metal device");

    // 1. layer_norm_modulate_4096
    {
        let (spec, _, _) = specs::layer_norm_modulate_4096(h3::GATE_SEQ);
        let inputs = [
            alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16),
            alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile layer_norm_modulate_4096");
    }

    // 2. gated_residual_layer_norm_modulate_4096
    {
        let (spec, _, _) = specs::gated_residual_layer_norm_modulate_4096(h3::GATE_SEQ);
        let inputs = [
            alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16),
            alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16),
            alloc(&launcher, &[1, h3::GATE_SEQ, 8192], DType::BF16),
            alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16),
        ];
        let outputs = [
            alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16),
            alloc(&launcher, &[1, h3::GATE_SEQ, 4096], DType::BF16),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile gated_residual_layer_norm_modulate_4096");
    }

    // 3. h3_gate_adaln_quantize_int8
    {
        let (spec, _, _) = specs::h3_gate_adaln_quantize_int8(
            h3::GATE_SEQ, h3::DIT_WIDTH, h3::MOD_SLOTS, 2, 3, 4,
        );
        let inputs = [
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[1, h3::MOD_SLOTS, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ], DType::U32),
            alloc(&launcher, &[h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[1, h3::MOD_SLOTS, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16),
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::I8),
            alloc(&launcher, &[h3::GATE_SEQ], DType::F32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile h3_gate_adaln_quantize_int8");
    }

    // 4. h3_quantize_bf16_int8_rows
    {
        let (spec, _, _) = specs::h3_quantize_bf16_int8_rows(h3::GATE_SEQ, h3::DIT_WIDTH);
        let inputs = [alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::BF16)];
        let outputs = [
            alloc(&launcher, &[h3::GATE_SEQ, h3::DIT_WIDTH], DType::I8),
            alloc(&launcher, &[h3::GATE_SEQ], DType::F32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile h3_quantize_bf16_int8_rows");
    }
}

#[test]
fn paged_attention_kernels_compile() {
    use metalinfer::shapes::paged_attn as pa;
    let launcher = Launcher::system_default().expect("Metal device");

    {
        let (spec, _, _) = specs::paged_kv_write(
            DType::BF16, pa::BATCH, pa::NUM_BLOCKS, pa::BLOCK_SIZE, pa::HKV, pa::HEAD_DIM,
        );
        let inputs = [
            alloc(&launcher, &[pa::BATCH, pa::HKV, pa::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[pa::BATCH, pa::HKV, pa::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[pa::BATCH], DType::I32),
        ];
        let outputs = [
            alloc(&launcher, &[pa::NUM_BLOCKS, pa::BLOCK_SIZE, pa::HKV, pa::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[pa::NUM_BLOCKS, pa::BLOCK_SIZE, pa::HKV, pa::HEAD_DIM], DType::BF16),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile paged_kv_write");
    }

    {
        let (spec, _, _) = specs::paged_attention_decode(
            DType::BF16, pa::BATCH, pa::HQ, pa::HKV, pa::HEAD_DIM, pa::BLOCK_SIZE, pa::MAX_BLOCKS_PER_SEQ,
        );
        let inputs = [
            alloc(&launcher, &[pa::BATCH, pa::HQ, pa::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[pa::NUM_BLOCKS, pa::BLOCK_SIZE, pa::HKV, pa::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[pa::NUM_BLOCKS, pa::BLOCK_SIZE, pa::HKV, pa::HEAD_DIM], DType::BF16),
            alloc(&launcher, &[pa::BATCH, pa::MAX_BLOCKS_PER_SEQ], DType::I32),
            alloc(&launcher, &[pa::BATCH], DType::I32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[pa::BATCH, pa::HQ, pa::HEAD_DIM], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile paged_attention_decode");
        let [(partial, _, _), (reduce, _, _)] = specs::paged_attention_decode_split(
            DType::BF16, pa::BATCH, pa::HQ, pa::HKV, pa::HEAD_DIM, pa::BLOCK_SIZE, pa::MAX_BLOCKS_PER_SEQ, 16,
        );
        let scratch = [alloc(&launcher, &partial.output_shapes[0].shape, DType::F32)];
        launcher.compile(&partial, &inputs, &scratch).expect("compile paged partials");
        launcher.compile(&reduce, &scratch, &outputs).expect("compile paged reduction");
    }
}

#[test]
fn split_rotary_attention_compiles() {
    let launcher = Launcher::system_default().expect("Metal device");
    for (hq, hkv, dim, rotary) in [(16, 8, 128, 128), (8, 2, 256, 64)] {
        let (spec, _, _) = specs::split_qk_norm_rope(1, 7, hq, hkv, dim, rotary);
        let inputs = [
            alloc(&launcher, &[1, 7, hq, dim], DType::BF16),
            alloc(&launcher, &[1, 7, hkv, dim], DType::BF16),
            alloc(&launcher, &[dim], DType::BF16),
            alloc(&launcher, &[dim], DType::BF16),
            alloc(&launcher, &[7, rotary], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs: Vec<_> = spec.output_shapes.iter().map(|o| alloc(&launcher, &o.shape, o.dtype)).collect();
        launcher.compile(&spec, &inputs, &outputs).expect("compile split_qk_norm_rope");
    }
}

#[test]
fn bf16_and_block_fp8_expert_pipelines() {
    use metalinfer::specs::{MoeRouting, MoeStage::{Down, SwiGLU}};
    let launcher = Launcher::system_default().unwrap();
    let (rows, top_k) = (2, 8);
    for (stage, k, n) in [(SwiGLU, 2048, 512), (Down, 512, 2048)] {
        for routing in [MoeRouting::Direct, MoeRouting::Slots(8)] {
            for fp8 in [true, false] {
                let builder = if fp8 { specs::block_fp8_moe } else { specs::bf16_moe };
                let (spec, _, _) = builder(stage, rows, top_k, k, n, routing);
                let x_rows = if stage == SwiGLU { rows } else { rows * top_k };
                let mut inputs = vec![
                    alloc(&launcher, &[x_rows, k], DType::BF16),
                    alloc(&launcher, if routing == MoeRouting::Direct { &[16] } else { &[8, 5] }, DType::U32),
                ];
                for _ in 0..if stage == SwiGLU { 2 } else { 1 } {
                    if fp8 {
                        inputs.push(alloc(&launcher, &[8, n, k], DType::U8));
                        inputs.push(alloc(&launcher, &[8, n / 128, k / 128], DType::F32));
                    } else {
                        inputs.push(alloc(&launcher, &[8, n, k], DType::BF16));
                    }
                }
                let output = alloc(&launcher, &spec.output_shapes[0].shape, DType::BF16);
                let outputs = [output];
                launcher.compile(&spec, &inputs, &outputs).expect("compile selected expert projection");
                if fp8 {
                    let vector = specs::with_vectorized_fp8(spec);
                    launcher.compile(&vector, &inputs, &outputs).expect("compile vectorized block FP8 projection");
                }
            }
        }
    }
}

#[test]
fn affine_q4_expert_pipelines() {
    use metalinfer::specs::{MoeRouting, MoeStage::{Down, SwiGLU}};
    let launcher = Launcher::system_default().unwrap();
    for (stage, k, n) in [(SwiGLU, 4608, 4608), (Down, 2304, 4608)] {
        for routing in [MoeRouting::Slots(2), MoeRouting::Direct] {
            let (spec, _, _) = specs::moe_affine_q4(stage, 4, 2, k, n, routing);
            let x_rows = if stage == SwiGLU { 4 } else { 8 };
            let mut inputs = vec![
                alloc(&launcher, &[2, n, k / 8], DType::U32),
                alloc(&launcher, &[2, n, k / 64], DType::BF16),
                alloc(&launcher, &[2, n, k / 64], DType::BF16),
                alloc(&launcher, &[x_rows, k], DType::BF16),
                alloc(&launcher, if routing == MoeRouting::Direct { &[8] } else { &[2, 5] }, DType::U32),
            ];
            if stage == SwiGLU {
                inputs.push(alloc(&launcher, &[1], DType::F32));
                inputs.push(alloc(&launcher, &[1], DType::F32));
            }
            let output = alloc(&launcher, &spec.output_shapes[0].shape, DType::BF16);
            launcher.compile(&spec, &inputs, &[output]).expect("compile affine Q4 expert projection");
        }
    }
}

#[test]
fn hybrid_pipelines() {
    use DType::{BF16, F32, U32};
    let launcher = Launcher::system_default().expect("metal device");
    let compile = |spec: metalinfer::KernelSpec, dtypes: &[DType]| {
        let inputs: Vec<_> = dtypes.iter().map(|&t| alloc(&launcher, &[1], t)).collect();
        let outputs: Vec<_> = spec.output_shapes.iter().map(|o| alloc(&launcher, &o.shape, o.dtype)).collect();
        launcher.compile(&spec, &inputs, &outputs).expect("compile hybrid projection");
    };
    for (vocab, k) in [(248320, 40), (262144, 64)] {
        let (blocks, merge) = specs::sample_topkp_parallel(1, vocab, k);
        compile(blocks, &[F32, F32]);
        compile(merge, &[F32, U32, F32, F32, U32, F32]);
        compile(specs::sample_topkp_merge(1, vocab, k), &[F32, U32, F32, F32, U32]);
    }
    for score in [BF16, DType::F16, F32] {
        compile(specs::sample_topkp_stats(2, 248100, 256), &[score, F32]);
        let [sums, prefix, p1, p2] = specs::sample_nucleus(2, 248100);
        compile(sums.0, &[score, U32, F32]);
        compile(prefix.0, &[F32]);
        compile(p1.0, &[score, U32, F32, U32, F32, F32]);
        compile(p2.0, &[F32, U32]);
    }
    for score in [BF16, DType::F16, F32] {
        for byte in 0..score.size() {
            let [bins, offsets, scatter] = specs::sample_radix_byte(2, 248100, byte);
            compile(bins.0, &[score, U32]);
            compile(offsets.0, &[U32]);
            compile(scatter.0, &[U32; 4]);
        }
    }
    compile(specs::hyper_norm(4, 2048).0, &[BF16, F32, F32]);
    compile(specs::hyper_add_norm(2).0, &[BF16, F32, F32, BF16, BF16]);
    compile(specs::hyper_down_act(8192, 260, 4).0, &[BF16; 3]);
    compile(specs::hyper_up_mix(256, 4, 2048).0, &[BF16; 3]);
    compile(specs::moe_router_softmax_topk(256, 8).0, &[BF16]);
    compile(specs::moe_router_softmax_topk(160, 16).0, &[F32]);
    compile(specs::moe_router_sigmoid_topk(8, 160, 16).0, &[F32, F32, F32]);
    compile(specs::moe_combine_shared(8, 16, false).0, &[BF16, F32, BF16, BF16]);
    compile(specs::moe_combine_shared(8, 8, true).0, &[BF16, BF16, BF16, BF16]);
    compile(specs::qsa_attention_pass1(16, 2, 128, false).0, &[BF16, BF16, BF16, F32]);
    compile(specs::qsa_attention_pass1(16, 2, 512, false).0, &[BF16, BF16, BF16, F32]);
    compile(specs::qsa_attention_pass1(16, 2, 128, true).0, &[BF16, BF16, BF16, F32, DType::Bool]);
    compile(specs::qsa_attention_pass2(16, 128).0, &[BF16, F32, F32, BF16]);
    compile(specs::qsa_prep_qk(4, 16, 2).0, &[BF16, BF16, F32, F32, U32, F32, F32]);
    compile(specs::qsa_decode_scores(1025).0, &[BF16, BF16, F32, U32, F32, F32]);
    compile(specs::qsa_block_mask(7, 1031, 512, 3).0, &[F32]);
    compile(specs::qsa_block_mask(3, 32768, 512, 2).0, &[F32]);
    compile(specs::qsa_indexer_scores(5, 13, 128).0, &[BF16, BF16, U32]);
    for (spec, dtypes) in [
        (specs::hyper_up_mix_mpp(64).0, [BF16; 3]),
        (specs::qsa_indexer_scores_mpp(256, 64, 128).0, [BF16, BF16, U32]),
    ] {
        let inputs = dtypes.map(|t| alloc(&launcher, &[1], t));
        let outputs: Vec<_> = spec.output_shapes.iter().map(|o| alloc(&launcher, &o.shape, o.dtype)).collect();
        common::check_mpp(&launcher, &spec, &inputs, &outputs);
    }
}
