// Direct mode consumes logits and sorted IDs in one SIMD group.
// Merge mode consumes the negative scores and IDs from sample_topk_blocks.
// One 256-thread group selects the global top k, then SIMD group 0 samples.
    const uint r = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const size_t row = size_t(r) * N;
    const float inv_t = params_f[0];
    const float p = params_f[1];
    threadgroup float compact[MERGE ? K : 1];
    threadgroup uint tokens[MERGE ? K : 1];
    threadgroup uint perm[MERGE ? K : 1];
    threadgroup MITopkScratch scratch;
#ifdef MI_TOPK_MASS
    threadgroup float sums[8];
    threadgroup uint refine;
    float maximum = 0.0f, cutoff = 0.0f;
#endif
    if constexpr (MERGE) {
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        constexpr uint items = (N + 255u) / 256u;
        const uint first = tid * items;
        float values[items];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < items; ++i) {
            values[i] = first + i < N ? -x[row + first + i] : -INFINITY;
        }
        const uint2 slots = mi_topk_slots<items>(values, K, sg, lane, scratch);
        uint dst = slots.x;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < items; ++i) {
            if (slots.y & (1u << i)) {
                compact[dst] = values[i];
                tokens[dst++] = order[row + first + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compaction preserves token order. Count predecessors to assign
        // stable ranks only when a probability prefix is actually needed.
        if (p < 1.0f || RETURN_ORDER) {
            if (tid < K) {
                const float v = compact[tid];
                uint rank = 0;
                for (uint j = 0; j < K; ++j) {
                    rank += uint(compact[j] > v || (compact[j] == v && j < tid));
                }
                perm[rank] = tid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (RETURN_ORDER) {
            if (tid < K) out[size_t(r) * K + tid] = int(tokens[perm[tid]]);
            return;
        }
#ifdef MI_TOPK_MASS
        if (p < 1.0f) {
            // Every block keeps its maximum. Scale the partial denominators
            // to the global maximum, including all logits discarded by top-k.
            maximum = compact[perm[0]];
            constexpr uint count = ((V + 2047u) / 2048u) * 8;
            float local = 0.0f;
            for (uint i = tid; i < count; i += 256) {
                const size_t off = 2 * (size_t(r) * count + i);
                const float subtotal = stats[off + 1];
                if (subtotal > 0)
                    local += subtotal * metal::fast::exp((stats[off] - maximum) * inv_t);
            }
            const float total = mi_topk_sum(local, sg, lane, sums);
            cutoff = p * total;

            // At most 1024 positive terms per reference lane. Allow 16x
            // their first-order FP32 summation error (1024 * 2^-24), then
            // recompute close calls in the original order on the device.
            if (sg == 0) {
                float prefix = 0.0f;
                bool near = false;
                for (uint base = 0; base < K; base += 32) {
                    const uint rank = base + lane;
                    const float z = rank < K ? compact[perm[rank]] : -INFINITY;
                    const float w = metal::isfinite(z) ? metal::precise::exp((z - maximum) * inv_t) : 0.0f;
                    const float before = prefix + simd_prefix_exclusive_sum(w);
                    near |= rank > 0 && rank < K && metal::abs(before - cutoff) <= cutoff / 1024.0f;
                    prefix += simd_sum(w);
                }
                const bool redo = simd_any(near);
                if (lane == 0) refine = uint(redo);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (refine != 0) {
                cutoff = p * mi_topk_row_mass<V>(logits + size_t(r) * V, maximum, inv_t,
                                                 tid, sg, lane, sums);
            }
        }
#endif
        if (sg != 0) return;
    }
#ifndef MI_TOPK_MASS
    const float maximum = p < 1.0f ? stats[2 * r] : 0.0f;
    const float cutoff = p < 1.0f ? p * stats[2 * r + 1] : 0.0f;
#endif
    float mass = 0.0f;
    float best = -INFINITY;
    uint winner = 0xffffffffu;
    for (uint base = 0; base < K; base += 32) {
        const uint rank = base + lane;
        uint token = 0u;
        float z = -INFINITY;
        if (rank < K) {
            if constexpr (MERGE) {
                const uint idx = p < 1.0f ? perm[rank] : rank;
                token = tokens[idx];
                z = compact[idx];
            } else {
                token = order[size_t(r) * order_shape[1] + rank];
                z = float(x[row + token]);
            }
        }
        const bool valid = rank < K && metal::isfinite(z);
        bool keep = valid;
        if (p < 1.0f) {
            const float weight = valid ? metal::precise::exp((z - maximum) * inv_t) : 0.0f;
            // Include the token that crosses p. The denominator covers the
            // entire vocabulary even when K is smaller than N.
            const float before = mass + simd_prefix_exclusive_sum(weight);
            keep = valid && (rank == 0 || before < cutoff);
            mass += simd_sum(weight);
        }
        if (keep) {
            const float score = z * inv_t + et_gumbel(meta_u[0], meta_u[1], meta_u[2] + r, token);
            if (et_argmax_better(score, token, best, winner)) {
                best = score;
                winner = token;
            }
        }
        if (p < 1.0f && mass >= cutoff) break;
    }
    const float high = simd_max(best);
    const uint selected = simd_min(best == high ? winner : 0xffffffffu);
    if (lane == 0) out[r] = selected == 0xffffffffu ? 0 : int(selected);
