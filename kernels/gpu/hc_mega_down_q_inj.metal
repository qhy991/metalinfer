
    constexpr int BN = 8;
    constexpr int SN = 32;
    constexpr int TN = 4;
    constexpr int blockN = BN * SN * TN;
    constexpr int NPER = 32 / BITS_Q;
    constexpr uint MASK = (BITS_Q == 8) ? 0xFFu : 0xFu;

    const uint tg = threadgroup_position_in_grid.x;
    const uint sg_phys = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float tgp_results[BN * TM];

    int out_row = int(tg) * TM;
    if (out_row >= OUT_N) return;
    out_row = (out_row + TM <= OUT_N) ? out_row : (OUT_N - TM);

    const device uint* mq = w_q + (size_t)out_row * (IN_K / NPER);
    const device bfloat16_t* ms = w_s + (size_t)out_row * (IN_K / GS_Q);
    const device bfloat16_t* mb = w_b + (size_t)out_row * (IN_K / GS_Q);
    float result[TM] = {0.0f};
    float inter[TN];
    float v_coeff[TN];

    int bn = (int(sg_phys) * 32 + int(lane)) * TN;
    for (int iter = 0; iter < IN_K / blockN; ++iter) {
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) v_coeff[tn] = float(normed[bn + tn]);
        int mat_offset = 0;
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int e0 = bn + mat_offset;
            // TN consecutive elements; NPER >= TN so they share one word, and
            // GS_Q >= TN so they share one scale/bias group.
            const uint word = mq[e0 / NPER];
            const int g = e0 / GS_Q;
            const float sc = float(ms[g]);
            const float bi = float(mb[g]);
            const uint j0 = uint(e0) - uint(e0 / NPER) * NPER;
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                inter[tn] = hc_deq(word, j0 + uint(tn), BITS_Q, MASK, sc, bi);
            }
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) result[tm] += inter[tn] * v_coeff[tn];
            mat_offset += IN_K;
        }
        bn += blockN;
    }

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
    }
    if (lane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) tgp_results[sg_phys * TM + tm] = result[tm];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_phys == 0 && lane == 0) {
        #pragma unroll
        for (int sgn = 1; sgn < BN; ++sgn) {
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) result[tm] += tgp_results[sgn * TM + tm];
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int r = out_row + tm;
            const bfloat16_t v = bfloat16_t(result[tm]);
            if (r < LOWRANK) mix_act[r] = hc_exact_silu_div4_bf16(v);
            else inj[r - LOWRANK] = hc_exact_inj_div4_bf16(v);
        }
    }
