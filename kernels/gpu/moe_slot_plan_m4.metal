// One thread per expert. Keep the first hit, then rescan only experts with
// multiple hits. No per-thread array proportional to the number of tokens.
    const uint e = thread_position_in_threadgroup.x;
    constexpr uint groups = (E + 31u) / 32u;
    threadgroup uint group_slots[groups];
    uint first = NP;
    uint hits = 0;
    for (uint p = 0; p < NP; ++p) {
        if (idx[p] == e) {
            first = min(first, p);
            ++hits;
        }
    }
    const uint slots = (hits + 3u) >> 2;
    uint base = simd_prefix_exclusive_sum(slots);
    uint total = simd_sum(slots);
    if constexpr (groups > 1) {
        const uint group = simdgroup_index_in_threadgroup;
        if (thread_index_in_simdgroup == 0) group_slots[group] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = 0;
        for (uint g = 0; g < groups; ++g) {
            const uint count = group_slots[g];
            if (g < group) base += count;
            total += count;
        }
    }
    if (hits && base < SCAP) {
        uint p = first;
        for (uint s = 0; s < slots && base + s < SCAP; ++s) {
            const uint off = (base + s) * 5u;
            plan[off] = e;
            for (uint j = 1; j <= 4; ++j) {
                plan[off+j] = hits ? p : 0xFFFFFFFFu;
                if (hits && --hits) {
                    do { ++p; } while (p < NP && idx[p] != e);
                }
            }
        }
    }
    for (uint s = total + e; s < SCAP; s += E) {
        for (uint j = 0; j < 5; ++j) plan[s * 5u + j] = 0xFFFFFFFFu;
    }
