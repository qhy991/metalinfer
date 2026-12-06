// MetalInfer (Apache-2.0): GQA PagedAttention decode with 8-SIMD-group online softmax.
// Reads query [BATCH, HQ, HEAD_DIM] and paged k_cache/v_cache [NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM]
// via block_tables [BATCH, MAX_BLOCKS_PER_SEQ] and context_lens [BATCH].
// Grid: (256 * HQ, BATCH, 1), Threadgroup: (256, 1, 1) (8 SIMD groups per (batch, head_q)).
// Pure read-only KV cache access: works identically on Rust native Metal, PyTorch MPS, and MLX.
    constexpr uint D_PER_LANE = uint(HEAD_DIM) / 32u;
    constexpr uint NUM_SG = 8u;
    const uint hq = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hkv = hq / (uint(HQ) / uint(HKV));
    const int ctx_len = context_lens[b];
    const float sc = scale[0];

    const size_t q_base = (size_t(b) * uint(HQ) + hq) * uint(HEAD_DIM) + lane * D_PER_LANE;
    float q_reg[D_PER_LANE];
    #pragma unroll
    for (uint i = 0; i < D_PER_LANE; ++i) {
        q_reg[i] = static_cast<float>(query[q_base + i]) * sc;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[D_PER_LANE];
    #pragma unroll
    for (uint i = 0; i < D_PER_LANE; ++i) acc[i] = 0.0f;

    const size_t bt_base = size_t(b) * uint(MAX_BLOCKS_PER_SEQ);
    for (int t = int(sg); t < ctx_len; t += int(NUM_SG)) {
        const uint logical_blk = uint(t) / uint(BLOCK_SIZE);
        const uint blk_off = uint(t) % uint(BLOCK_SIZE);
        const int phys_blk = block_tables[bt_base + logical_blk];
        const size_t kv_base = ((size_t(phys_blk) * uint(BLOCK_SIZE) + blk_off) * uint(HKV) + hkv) * uint(HEAD_DIM) + lane * D_PER_LANE;

        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0; i < D_PER_LANE; ++i) {
            dot = fma(q_reg[i], static_cast<float>(k_cache[kv_base + i]), dot);
        }
        dot = simd_sum(dot);

        const float m_new = max(m_i, dot);
        const float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
        const float p = metal::exp(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (uint i = 0; i < D_PER_LANE; ++i) {
            acc[i] = fma(p, static_cast<float>(v_cache[kv_base + i]), acc[i] * alpha);
        }
        m_i = m_new;
    }

    threadgroup float sg_max[NUM_SG];
    threadgroup float sg_sum[NUM_SG];
    threadgroup float sg_acc[NUM_SG * uint(HEAD_DIM)];

    if (lane == 0u) {
        sg_max[sg] = m_i;
        sg_sum[sg] = l_i;
    }
    #pragma unroll
    for (uint i = 0; i < D_PER_LANE; ++i) {
        sg_acc[sg * uint(HEAD_DIM) + lane * D_PER_LANE + i] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_global = -INFINITY;
        for (uint s = 0u; s < NUM_SG; ++s) {
            m_global = max(m_global, sg_max[s]);
        }
        float l_global = 0.0f;
        float out_reg[D_PER_LANE];
        #pragma unroll
        for (uint i = 0; i < D_PER_LANE; ++i) out_reg[i] = 0.0f;
        for (uint s = 0u; s < NUM_SG; ++s) {
            if (sg_max[s] != -INFINITY) {
                const float w = metal::exp(sg_max[s] - m_global);
                l_global += sg_sum[s] * w;
                #pragma unroll
                for (uint i = 0; i < D_PER_LANE; ++i) {
                    out_reg[i] = fma(sg_acc[s * uint(HEAD_DIM) + lane * D_PER_LANE + i], w, out_reg[i]);
                }
            }
        }
        const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        #pragma unroll
        for (uint i = 0; i < D_PER_LANE; ++i) {
            out[q_base + i] = static_cast<T>(out_reg[i] * inv_l);
        }
    }
