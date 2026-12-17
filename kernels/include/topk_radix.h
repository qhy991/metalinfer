// Stable radix selection across 1..32 SIMD groups. Each thread owns a
// contiguous run of at most 32 logits. Return its output start and keep mask.
template <uint GROUPS>
struct MIRadixScratch {
    uint counts[2][GROUPS];
    uint2 totals[GROUPS];
};

using MITopkScratch = MIRadixScratch<8>;

template <uint ITEMS, uint GROUPS>
static inline uint2 mi_topk_slots(thread const float *values, uint k, uint sg,
                                  uint lane, threadgroup MIRadixScratch<GROUPS> &scratch) {
    uint keys[ITEMS];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ITEMS; ++i) {
        // Map IEEE floats to ascending unsigned keys, canonicalizing signed zero.
        const uint bits = values[i] == 0.f ? 0u : as_type<uint>(values[i]);
        keys[i] = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    }

    // Alternate count buffers. The next barrier also protects the previous
    // iteration's reads before its storage is reused two iterations later.
    uint bank = 0;
    uint cutoff_key = 0u;
    for (uint bit = 0x80000000u; bit; bit >>= 1) {
        const uint probe = cutoff_key | bit;
        uint n = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < ITEMS; ++i) n += uint(keys[i] >= probe);
        const uint group_n = simd_sum(n);
        if (lane == 0) scratch.counts[bank][sg] = group_n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total = simd_sum(lane < GROUPS ? scratch.counts[bank][lane] : 0u);
        if (total >= k) cutoff_key = probe;
        if (total == k) break;
        bank ^= 1u;
    }

    // Reserve space for all strictly greater keys. Fill the remaining slots
    // with the earliest equal keys, including padding only in a short tail.
    uint2 hits = uint2(0);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ITEMS; ++i) hits += uint2(keys[i] > cutoff_key, keys[i] == cutoff_key);
    const uint2 sg_hits = simd_sum(hits);
    if (lane == 0) scratch.totals[sg] = sg_hits;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 by_group = lane < GROUPS ? scratch.totals[lane] : uint2(0);
    const uint ties = k - simd_sum(by_group.x);
    const uint2 before = simd_shuffle(simd_prefix_exclusive_sum(by_group), sg)
                       + simd_prefix_exclusive_sum(hits);
    const uint offset = before.x + metal::min(before.y, ties);
    uint mask = 0;
    uint equal = before.y;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ITEMS; ++i) {
        const bool tie = keys[i] == cutoff_key;
        if (keys[i] > cutoff_key || (tie && equal < ties)) {
            mask |= 1u << i;
        }
        equal += uint(tie);
    }
    return uint2(offset, mask);
}
