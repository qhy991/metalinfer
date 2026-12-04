//! Compile-time and binding-contract tests for all Tier-1 Inkling-2 kernels.
//!
//! Uses `wrapper::build` and `Launcher::compile` (CPU-side Metal shader
//! compilation only — zero GPU dispatches), so it is safe to run even while the
//! GPU is busy with other workloads.

use metalinfer::specs;
use metalinfer::wrapper::{self, Binding};
use metalinfer::{DType, Launcher, Tensor};

fn alloc(launcher: &Launcher, shape: &[usize], dtype: DType) -> Tensor {
    Tensor::allocate(launcher.device().device(), shape, dtype).expect("allocate tensor")
}

#[test]
fn wrapper_tracks_strided_and_atomic_bindings_accurately() {
    let launcher = Launcher::system_default().expect("metal device");

    // 1. xattn_pass1_rows uses *_strides on 5 of its 7 inputs; verify every
    //    metadata binding maps back to the owning input index without shifting
    //    any subsequent input or output.
    let spec = specs::xattn_pass1_rows(DType::BF16, 128, 32, 8, 4, 16, 4096, 32);
    let inputs = [
        alloc(&launcher, &[1, 32, 4, 128], DType::BF16), // q
        alloc(&launcher, &[1, 4, 64, 128], DType::BF16), // k
        alloc(&launcher, &[1, 4, 64, 128], DType::BF16), // v
        alloc(&launcher, &[1, 4, 32, 16], DType::BF16),  // rel
        alloc(&launcher, &[1, 4, 32], DType::BF16),      // sinks
        alloc(&launcher, &[1], DType::F32),              // scale
        alloc(&launcher, &[1], DType::I32),              // dims
    ];
    let outputs = [
        alloc(&launcher, &[128, 32, 128], DType::BF16),
        alloc(&launcher, &[128, 32], DType::F32),
        alloc(&launcher, &[128, 32], DType::F32),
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
    let collect_spec = specs::sample_topkp_collect(4, 131_072, 512);
    assert!(collect_spec.atomic_outputs);
    assert_eq!(collect_spec.init_value, Some(0.0));
    let c_in = [
        alloc(&launcher, &[4, 131_072], DType::F32),
        alloc(&launcher, &[8], DType::F32),
        alloc(&launcher, &[2], DType::F32),
    ];
    let c_out = [
        alloc(&launcher, &[4], DType::U32),
        alloc(&launcher, &[4, 512], DType::U32),
        alloc(&launcher, &[4, 512], DType::U32),
    ];
    let c_built = wrapper::build(&collect_spec, &c_in, &c_out).expect("build sample_topkp_collect");
    assert!(c_built.source.contains("device atomic<uint>* counts"));
    assert!(c_built.source.contains("device atomic<uint>* c_ids"));
    assert!(c_built.source.contains("device atomic<uint>* c_vals"));
}

#[test]
fn all_tier1_inkling2_kernels_compile_to_metal_pipelines() {
    let launcher = Launcher::system_default().expect("metal device");

    // 1. moe_slot_plan_m4
    {
        let spec = specs::moe_slot_plan_m4(64, 32, 32, 32);
        let inputs = [alloc(&launcher, &[32], DType::U32)];
        let outputs = [alloc(&launcher, &[32, 5], DType::U32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile moe_slot_plan_m4");
    }

    // 2. moe_slot_m4_qmv (FP4 g16)
    {
        let spec = specs::moe_slot_m4_qmv(DType::BF16, 4, 16, 512, 256, 4, 8, 8, 16);
        let inputs = [
            alloc(&launcher, &[64, 256, 64], DType::U32),
            alloc(&launcher, &[64, 256, 32], DType::U8),
            alloc(&launcher, &[32, 512], DType::BF16),
            alloc(&launcher, &[16, 5], DType::U32),
        ];
        let outputs = [alloc(&launcher, &[32, 256], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile moe_slot_m4_qmv");
    }

    // 3. moe_slot_m4_qmv_swiglu (FP4 g16, with expert scale)
    {
        let spec = specs::moe_slot_m4_qmv_swiglu(DType::BF16, 4, 16, 512, 512, 4, 8, 16, true);
        let inputs = [
            alloc(&launcher, &[64, 512, 64], DType::U32),
            alloc(&launcher, &[64, 512, 32], DType::U8),
            alloc(&launcher, &[4, 512], DType::BF16),
            alloc(&launcher, &[16, 5], DType::U32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[32, 256], DType::BF16)];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile moe_slot_m4_qmv_swiglu");
    }

    // 4. multirow_gemv_bf16
    {
        let (spec, _, _) = specs::multirow_gemv_bf16(DType::BF16, 4, 2048, 4096);
        let inputs = [
            alloc(&launcher, &[4096, 2048], DType::BF16),
            alloc(&launcher, &[4, 2048], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[4, 4096], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile multirow_gemv_bf16");
    }

    // 5. multirow_gemv_qkv3
    {
        let (spec, _, _) = specs::multirow_gemv_qkv3(DType::BF16, 4, 2048, 6144, 4096, 5120, 6144);
        let inputs = [
            alloc(&launcher, &[6144, 2048], DType::BF16),
            alloc(&launcher, &[3, 4, 2048], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[4, 6144], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile multirow_gemv_qkv3");
    }

    // 6. q8_screen_lm_head (R=6 exercises TM=1 path, R=4 exercises TM=2 path)
    for rows in [4usize, 6usize] {
        let (spec, _, _) = specs::q8_screen_lm_head(DType::BF16, rows, 2048, 4096, 4000);
        let tm = if rows > 4 { 1 } else { 2 };
        let ntg = 4096usize.div_ceil(tm * 8);
        let inputs = [
            alloc(&launcher, &[4096, 512], DType::U32),
            alloc(&launcher, &[4096, 32], DType::F32),
            alloc(&launcher, &[4096, 32], DType::F32),
            alloc(&launcher, &[4096, 32], DType::F32),
            alloc(&launcher, &[rows, 2048], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[rows, 4096], DType::F32),
            alloc(&launcher, &[rows, ntg], DType::F32),
        ];
        launcher
            .compile(&spec, &inputs, &outputs)
            .expect("compile q8_screen_lm_head");
    }

    // 7. q8_screen_select
    {
        let spec = specs::q8_screen_select(4, 4096, 256);
        let inputs = [
            alloc(&launcher, &[4, 4096], DType::F32),
            alloc(&launcher, &[4], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1], DType::U32),
            alloc(&launcher, &[256], DType::U32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile q8_screen_select");
    }

    // 8. xattn_pass1_rows + xattn_pass2
    {
        let p1 = specs::xattn_pass1_rows(DType::BF16, 128, 32, 8, 4, 16, 4096, 32);
        let p1_in = [
            alloc(&launcher, &[1, 32, 4, 128], DType::BF16),
            alloc(&launcher, &[1, 4, 64, 128], DType::BF16),
            alloc(&launcher, &[1, 4, 64, 128], DType::BF16),
            alloc(&launcher, &[1, 4, 32, 16], DType::BF16),
            alloc(&launcher, &[1, 4, 32], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::I32),
        ];
        let p1_out = [
            alloc(&launcher, &[128, 32, 128], DType::BF16),
            alloc(&launcher, &[128, 32], DType::F32),
            alloc(&launcher, &[128, 32], DType::BF16),
        ];
        launcher.compile(&p1, &p1_in, &p1_out).expect("compile xattn_pass1_rows");

        let p2 = specs::xattn_pass2(DType::BF16, 128, 32, 4, 32);
        let p2_out = [alloc(&launcher, &[128, 128], DType::BF16)];
        launcher.compile(&p2, &p1_out, &p2_out).expect("compile xattn_pass2");
    }

    // 9. sample_gumbel_p1 + argmax_p2
    {
        let p1 = specs::sample_gumbel_p1(4, 131_072, 2048, 256);
        let nc = 131_072usize.div_ceil(2048);
        let p1_in = [
            alloc(&launcher, &[4, 131_072], DType::F32),
            alloc(&launcher, &[3], DType::U32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let p1_out = [
            alloc(&launcher, &[4, nc], DType::F32),
            alloc(&launcher, &[4, nc], DType::U32),
        ];
        launcher.compile(&p1, &p1_in, &p1_out).expect("compile sample_gumbel_p1");

        let p2 = specs::argmax_p2(4, nc, 256);
        let p2_out = [alloc(&launcher, &[4], DType::U32)];
        launcher.compile(&p2, &p1_out, &p2_out).expect("compile argmax_p2");
    }

    // 10. sample_topkp_stats + sample_topkp_collect
    {
        let st = specs::sample_topkp_stats(4, 131_072, 256);
        let st_in = [
            alloc(&launcher, &[4, 131_072], DType::F32),
            alloc(&launcher, &[2], DType::F32),
        ];
        let st_out = [alloc(&launcher, &[8], DType::F32)];
        launcher.compile(&st, &st_in, &st_out).expect("compile sample_topkp_stats");

        let col = specs::sample_topkp_collect(4, 131_072, 512);
        let col_in = [st_in[0].clone(), st_out[0].clone(), st_in[1].clone()];
        let col_out = [
            alloc(&launcher, &[4], DType::U32),
            alloc(&launcher, &[4, 512], DType::U32),
            alloc(&launcher, &[4, 512], DType::U32),
        ];
        launcher.compile(&col, &col_in, &col_out).expect("compile sample_topkp_collect");
    }

    // 11. markov_sample_p1 + markov_sample_p2
    {
        let nc = 131_072usize.div_ceil(2048);
        let p1 = specs::markov_sample_p1(131_072, 2048, 256, true);
        let p1_in = [
            alloc(&launcher, &[131_072], DType::BF16),
            alloc(&launcher, &[131_072], DType::BF16),
            alloc(&launcher, &[131_072], DType::BF16),
            alloc(&launcher, &[131_072], DType::BF16),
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
        let spec = specs::accept_len(7);
        let inputs = [
            alloc(&launcher, &[7], DType::I32),
            alloc(&launcher, &[7], DType::I32),
        ];
        let outputs = [alloc(&launcher, &[1], DType::I32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile accept_len");
    }

    // 13. wide_gemv
    {
        let (spec, _, _) = specs::wide_gemv(DType::BF16, 2, 2048, 4096, 4, 1);
        let inputs = [
            alloc(&launcher, &[4096, 2048], DType::BF16),
            alloc(&launcher, &[2, 2048], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[2, 4096], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile wide_gemv");
    }

    // 14. moe_combine_sorted + moe_combine_rows
    {
        let sorted = specs::moe_combine_sorted(DType::BF16, 4, 128, 8, true);
        let s_in = [
            alloc(&launcher, &[32, 128], DType::BF16),
            alloc(&launcher, &[32], DType::U32),
            alloc(&launcher, &[32], DType::F32),
            alloc(&launcher, &[32], DType::F32),
        ];
        let s_out = [alloc(&launcher, &[4, 128], DType::BF16)];
        launcher.compile(&sorted, &s_in, &s_out).expect("compile moe_combine_sorted");

        let rows_spec = specs::moe_combine_rows(DType::BF16, 4, 128, 8, true);
        let r_in = [
            alloc(&launcher, &[32, 128], DType::BF16),
            alloc(&launcher, &[32], DType::F32),
            alloc(&launcher, &[32], DType::U32),
            alloc(&launcher, &[8], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let r_out = [alloc(&launcher, &[4, 128], DType::BF16)];
        launcher.compile(&rows_spec, &r_in, &r_out).expect("compile moe_combine_rows");
    }

    // 15. screen_lstar + gather_gemv + screen_final
    {
        let ntg = 16usize;
        let lstar = specs::screen_lstar(4, ntg, 1024);
        let l_in = [
            alloc(&launcher, &[4, ntg], DType::F32),
            alloc(&launcher, &[65536], DType::F32),
        ];
        let l_out = [alloc(&launcher, &[4], DType::F32)];
        launcher.compile(&lstar, &l_in, &l_out).expect("compile screen_lstar");

        let (gather, _, _) = specs::gather_gemv(DType::BF16, 4, 2048, 256);
        let g_in = [
            alloc(&launcher, &[4096, 2048], DType::BF16),
            alloc(&launcher, &[4, 2048], DType::BF16),
            alloc(&launcher, &[256], DType::U32),
            alloc(&launcher, &[1], DType::U32),
        ];
        let g_out = [alloc(&launcher, &[4, 256], DType::BF16)];
        launcher.compile(&gather, &g_in, &g_out).expect("compile gather_gemv");

        let final_spec = specs::screen_final(4, 256, 256);
        let f_in = [
            alloc(&launcher, &[4, 256], DType::BF16),
            alloc(&launcher, &[256], DType::U32),
            alloc(&launcher, &[1], DType::U32),
            alloc(&launcher, &[4096], DType::F32),
            alloc(&launcher, &[4096], DType::F32),
            alloc(&launcher, &[4], DType::F32),
        ];
        let f_out = [alloc(&launcher, &[4], DType::I32)];
        launcher.compile(&final_spec, &f_in, &f_out).expect("compile screen_final");
    }

    // 16. prefill_residual_rms + prefill_residual_out
    {
        let rms = specs::prefill_residual_rms(128, 3, false);
        let h = alloc(&launcher, &[3, 128], DType::F32);
        let a = alloc(&launcher, &[3, 128], DType::F32);
        let eps = alloc(&launcher, &[1], DType::F32);
        let rms_out = [
            alloc(&launcher, &[3, 128], DType::F32),
            alloc(&launcher, &[3, 128], DType::F32),
        ];
        launcher
            .compile(&rms, &[h, a, eps], &rms_out)
            .expect("compile prefill_residual_rms");

        let out_spec = specs::prefill_residual_out(DType::BF16, 384);
        let o_in = [
            alloc(&launcher, &[384], DType::F32),
            alloc(&launcher, &[384], DType::F32),
        ];
        let o_out = [alloc(&launcher, &[384], DType::BF16)];
        launcher
            .compile(&out_spec, &o_in, &o_out)
            .expect("compile prefill_residual_out");
    }

    // 17. markov_argmax_p1 + markov_argmax_p2
    {
        let nc = 131_072usize.div_ceil(2048);
        let p1 = specs::markov_argmax_p1(131_072, 2048, 256, true);
        let p1_in = [
            alloc(&launcher, &[131_072], DType::BF16),
            alloc(&launcher, &[131_072], DType::BF16),
            alloc(&launcher, &[131_072], DType::BF16),
            alloc(&launcher, &[131_072], DType::BF16),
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
        let (gt, _, _) = specs::loopmix_gemv_t(4, 2048, 1024, 8, 1, 4, 256);
        let gt_in = [
            alloc(&launcher, &[1, 2048, 1024], DType::BF16),
            alloc(&launcher, &[1, 4, 2048], DType::F32),
        ];
        let gt_out = [alloc(&launcher, &[4, 1024], DType::F32)];
        launcher.compile(&gt, &gt_in, &gt_out).expect("compile loopmix_gemv_t");

        // down: paired halves, same params
        let (dn, _, _) = specs::loopmix_down(4, 2048, 1024, 8, 1, 4, 256);
        let dn_in = [
            alloc(&launcher, &[2, 2048, 1024], DType::BF16),
            alloc(&launcher, &[2, 4, 2048], DType::F32),
        ];
        let dn_out = [alloc(&launcher, &[4, 1024], DType::F32)];
        launcher.compile(&dn, &dn_in, &dn_out).expect("compile loopmix_down");

        // down_perm: U=6 SGS=2
        let (dp, _, _) = specs::loopmix_down_perm(4, 2048, 1024, 256);
        let dp_in = [
            alloc(&launcher, &[2, 256, 1024], DType::U32),
            alloc(&launcher, &[2, 4, 2048], DType::F32),
        ];
        let dp_out = [alloc(&launcher, &[4, 1024], DType::F32)];
        launcher.compile(&dp, &dp_in, &dp_out).expect("compile loopmix_down_perm");

        // gates: strided, HH=128
        let (gg, _, _) = specs::loopmix_gates(4, 2048, 128, 8, 1, 4, 32);
        let gg_in = [
            alloc(&launcher, &[1, 2048, 128], DType::BF16),
            alloc(&launcher, &[1, 4, 2048], DType::F32),
            alloc(&launcher, &[1, 4, 1, 128], DType::F32),
            alloc(&launcher, &[1, 4, 1, 128], DType::F32),
        ];
        let gg_out = [alloc(&launcher, &[4, 128], DType::F32)];
        launcher.compile(&gg, &gg_in, &gg_out).expect("compile loopmix_gates");
    }

    // 18b. multirow_gemv_router16 + gather_qmv_tile_swiglu
    {
        let (r16, _, _) = specs::multirow_gemv_router16(4, 256, 128);
        let r16_in = [
            alloc(&launcher, &[128, 256], DType::BF16),
            alloc(&launcher, &[4, 256], DType::F32),
        ];
        let r16_out = [alloc(&launcher, &[4, 128], DType::F32)];
        launcher.compile(&r16, &r16_in, &r16_out).expect("compile multirow_gemv_router16");

        let gqs = specs::gather_qmv_tile_swiglu(DType::BF16, 4, 2, 256, 512, 4, 16, true);
        let gqs_in = [
            alloc(&launcher, &[64, 256, 64], DType::U32),
            alloc(&launcher, &[64, 256, 32], DType::U8),
            alloc(&launcher, &[4, 512], DType::BF16),
            alloc(&launcher, &[4, 2], DType::U32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let gqs_out = [alloc(&launcher, &[8, 1, 128], DType::BF16)];
        launcher.compile(&gqs, &gqs_in, &gqs_out).expect("compile gather_qmv_tile_swiglu");
    }

    // 19. conv_window + prefill_static_conv
    {
        let (cw, _, _) = specs::conv_window(5, 64);
        let cw_in = [
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
        ];
        let cw_out = [alloc(&launcher, &[1, 8, 64], DType::F32)];
        launcher.compile(&cw, &cw_in, &cw_out).expect("compile conv_window");

        let (sc, _, _) = specs::prefill_static_conv(DType::F32, 5, 64, 4);
        let sc_in = [
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[64, 4], DType::F32),
            alloc(&launcher, &[1, 3, 64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let sc_out = [
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 3, 64], DType::F32),
        ];
        launcher.compile(&sc, &sc_in, &sc_out).expect("compile prefill_static_conv");
    }

    // 20. gather_qmv_tile + prefill_moe_swiglu_v4 + moe_swiglu_scaled
    {
        let gq = specs::gather_qmv_tile(DType::BF16, 4, 2, 256, 512, 4, 16, false);
        let gq_in = [
            alloc(&launcher, &[64, 256, 64], DType::U32),
            alloc(&launcher, &[64, 256, 32], DType::U8),
            alloc(&launcher, &[4, 512], DType::BF16),
            alloc(&launcher, &[4, 2], DType::U32),
        ];
        let gq_out = [alloc(&launcher, &[8, 1, 256], DType::BF16)];
        launcher.compile(&gq, &gq_in, &gq_out).expect("compile gather_qmv_tile");

        let (v4, _, _) = specs::prefill_moe_swiglu_v4(DType::BF16, 8, 512, true);
        let v4_in = [
            alloc(&launcher, &[8, 1024], DType::BF16),
            alloc(&launcher, &[8], DType::U32),
            alloc(&launcher, &[8], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let v4_out = [alloc(&launcher, &[8, 512], DType::BF16)];
        launcher.compile(&v4, &v4_in, &v4_out).expect("compile prefill_moe_swiglu_v4");

        let (ms, _, _) = specs::moe_swiglu_scaled(DType::BF16, 8, 512, true);
        launcher.compile(&ms, &v4_in, &v4_out).expect("compile moe_swiglu_scaled");
    }
}

#[test]
fn all_remaining_apxinf_loop_glue_and_attn_kernels_compile() {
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
        let spec = specs::xattn_pass2_gate(DType::BF16, 128, 4, 3, 32);
        let inputs = [
            alloc(&launcher, &[12, 32, 128], DType::BF16),
            alloc(&launcher, &[12, 32], DType::F32),
            alloc(&launcher, &[12, 32], DType::BF16),
            alloc(&launcher, &[1, 4, 128], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, 512], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile xattn_pass2_gate");
    }

    // 3. nax_full_attention: NAX_KERNEL_FN calls the steel kernel from the
    //    namespace, so the MSL body must sit *inside* the [[kernel]] wrapper
    //    (the namespace body already lives in the header). Also pull in
    //    limits.h for Limits<AccumType>. Two compile-time arms: GQA=1 (one
    //    simdgroup per head, R=1) and GQA=4 (four simdgroups per head, R=4).
    {
        for (hq, hk, gqa, rel_width) in [(4usize, 4usize, 1usize, 1usize), (32, 4, 8, 4)] {
            let spec = specs::nax_full_attention(DType::BF16, 128, hq, hk, 1, 64, rel_width, 64, 32);
            let inputs = [
                alloc(&launcher, &[1, 64, hq, 128], DType::BF16),
                alloc(&launcher, &[1, 64, hk, 128], DType::BF16),
                alloc(&launcher, &[1, 64, hk, 128], DType::BF16),
                alloc(&launcher, &[1, 64, hq, rel_width], DType::BF16),
                alloc(&launcher, &[1, hq], DType::BF16),
                alloc(&launcher, &[64], DType::I32),
                alloc(&launcher, &[64], DType::F32),
            ];
            let outputs = [alloc(&launcher, &[1, 64, hq, 128], DType::BF16)];
            launcher.compile(&spec, &inputs, &outputs)
                .unwrap_or_else(|e| panic!("compile nax_full_attention hq={hq} hk={hk} gqa={gqa}: {e:?}"));
        }
    }

    // 4. l2_clip_fused
    {
        let spec = specs::l2_clip_fused(4096, 8, 32, 2, true, true);
        let inputs = [
            alloc(&launcher, &[1, 2, 32, 4096], DType::F32),
            alloc(&launcher, &[32], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[2], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[1, 2, 32, 4096], DType::F32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile l2_clip_fused");
    }

    // 5. rms_fused
    {
        let spec = specs::rms_fused(DType::BF16, DType::BF16, DType::BF16, 4096, true);
        let inputs = [
            alloc(&launcher, &[4, 4096], DType::BF16),
            alloc(&launcher, &[4096], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[4, 4096], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile rms_fused");
    }

    // 6. conv_fused: static/none, dyn/residual-start, and dyn/residual-out
    {
        // mode 0 static
        let (spec, _, _) = specs::conv_fused(DType::F32, DType::F32, 5, 64, 4, false, 0);
        let inputs = [
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[64, 4], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 8, 64], DType::F32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile conv_fused static none");

        // mode 1 dyn, BOUNDARY false -> uses h input and strides
        let (spec1, _, _) = specs::conv_fused(DType::F32, DType::F32, 5, 64, 4, true, 1);
        let inputs1 = [
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[4, 64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
        ];
        let outputs1 = [
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 8, 64], DType::F32),
        ];
        launcher.compile(&spec1, &inputs1, &outputs1).expect("compile conv_fused dyn residual-start");

        // mode 2 dyn, TH=BF16
        let (spec2, _, _) = specs::conv_fused(DType::F32, DType::F32, 5, 64, 4, true, 2);
        let inputs2 = [
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[64], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[4, 64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
        ];
        let outputs2 = [
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 8, 64], DType::F32),
        ];
        launcher.compile(&spec2, &inputs2, &outputs2).expect("compile conv_fused dyn residual-out");
    }

    // 7. prefill_dynamic_conv
    {
        let spec = specs::prefill_dynamic_conv(5, 64, 4, 8);
        let inputs = [
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[4, 64], DType::F32),
            alloc(&launcher, &[1, 3, 64], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [
            alloc(&launcher, &[1, 5, 64], DType::F32),
            alloc(&launcher, &[1, 3, 64], DType::F32),
        ];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_dynamic_conv");
    }

    // 8. prefill_mix_head + prefill_mix_head_opt
    {
        let spec = specs::prefill_mix_head(2, 5, 128);
        let inputs = [
            alloc(&launcher, &[2, 4, 5, 128], DType::F32),
            alloc(&launcher, &[2, 4, 5, 128], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[4, 20, 128], DType::F32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_mix_head");

        let spec_opt = specs::prefill_mix_head_opt(2, 5, 128, true);
        launcher.compile(&spec_opt, &inputs, &outputs).expect("compile prefill_mix_head_opt");
    }

    // 9. prefill_mix_tail + prefill_mix_tail_rms
    {
        let spec = specs::prefill_mix_tail(2, 5, 128);
        let inputs = [
            alloc(&launcher, &[2, 4, 5, 256], DType::F32),
            alloc(&launcher, &[2, 4, 5, 128], DType::F32),
            alloc(&launcher, &[2, 4, 5, 128], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[2, 4, 5, 128], DType::F32)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_mix_tail");

        let spec_rms = specs::prefill_mix_tail_rms(DType::BF16, 2, 5, 128, true);
        let inputs_rms = [
            alloc(&launcher, &[2, 4, 5, 256], DType::F32),
            alloc(&launcher, &[2, 4, 5, 128], DType::F32),
            alloc(&launcher, &[2, 4, 5, 128], DType::F32),
            alloc(&launcher, &[128], DType::BF16),
            alloc(&launcher, &[128], DType::BF16),
            alloc(&launcher, &[128], DType::BF16),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs_rms = [alloc(&launcher, &[2, 4, 5, 128], DType::BF16)];
        launcher.compile(&spec_rms, &inputs_rms, &outputs_rms).expect("compile prefill_mix_tail_rms");
    }

    // 10. prefill_gate_out
    {
        let spec = specs::prefill_gate_out(DType::BF16, 4, 5, 128);
        let inputs = [
            alloc(&launcher, &[1, 4, 5, 128], DType::BF16),
            alloc(&launcher, &[1, 5, 512], DType::BF16),
        ];
        let outputs = [alloc(&launcher, &[1, 5, 512], DType::BF16)];
        launcher.compile(&spec, &inputs, &outputs).expect("compile prefill_gate_out");
    }

    // 11. attn_res (regs=false, blocks=2, queries=32)
    {
        let spec = specs::attn_res(2, 32, 4096, 3, 256, false);
        let inputs = [
            alloc(&launcher, &[3, 4096], DType::F32),
            alloc(&launcher, &[3, 4096], DType::F32),
            alloc(&launcher, &[3, 4096], DType::F32),
            alloc(&launcher, &[32, 4096], DType::F32),
            alloc(&launcher, &[1], DType::F32),
        ];
        let outputs = [alloc(&launcher, &[3, 32, 4096], DType::F32)];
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
