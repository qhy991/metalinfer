// Stable radix selection across 1..32 SIMD groups, in contiguous lane order.
template <uint GROUPS>
struct MIRadixScratch {
    uint counts[2][GROUPS];
    uint2 totals[GROUPS];
};

using MITopkScratch = MIRadixScratch<8>;

static inline uint mi_topk_key(float value) {
    // Map IEEE floats to ascending unsigned keys, canonicalizing signed zero.
    const uint bits = value == 0.f ? 0u : as_type<uint>(value);
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

struct MIRadixRank {
    uint cutoff;
    uint offset;
    uint ties_left;
};

// Read long QSA rows on demand instead of spilling a per-lane key array.
// Zero sorts below every finite score and never survives the output filter.
template <typename Pointer>
struct MIBlockKeys {
    Pointer scores;

    uint operator[](uint i) const thread {
        const float value = scores[i];
        return metal::isfinite(value) && value > -FLT_MAX ? mi_topk_key(value) : 0u;
    }
};

template <typename Keys, uint GROUPS>
static inline MIRadixRank mi_topk_rank(thread const Keys &keys, uint items, uint k, uint sg,
                                      uint lane, threadgroup MIRadixScratch<GROUPS> &scratch) {
    // Alternate count buffers. The next barrier also protects the previous
    // iteration's reads before its storage is reused two iterations later.
    uint bank = 0;
    uint cutoff_key = 0u;
    for (uint bit = 0x80000000u; bit; bit >>= 1) {
        const uint probe = cutoff_key | bit;
        uint n = 0;
        for (uint i = 0; i < items; ++i) n += uint(keys[i] >= probe);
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
    for (uint i = 0; i < items; ++i) hits += uint2(keys[i] > cutoff_key, keys[i] == cutoff_key);
    const uint2 sg_hits = simd_sum(hits);
    if (lane == 0) scratch.totals[sg] = sg_hits;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 by_group = lane < GROUPS ? scratch.totals[lane] : uint2(0);
    const uint ties = k - simd_sum(by_group.x);
    const uint2 before = simd_shuffle(simd_prefix_exclusive_sum(by_group), sg)
                       + simd_prefix_exclusive_sum(hits);
    const uint reserved = metal::min(before.y, ties);
    return {cutoff_key, before.x + reserved, ties - reserved};
}

template <uint ITEMS, uint GROUPS>
static inline uint2 mi_topk_slots(thread const float *values, uint k, uint sg,
                                  uint lane, threadgroup MIRadixScratch<GROUPS> &scratch) {
    static_assert(ITEMS <= 32, "each keep bit represents one item");
    uint keys[ITEMS];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ITEMS; ++i) keys[i] = mi_topk_key(values[i]);
    const auto rank = mi_topk_rank(keys, ITEMS, k, sg, lane, scratch);
    uint mask = 0;
    uint equal = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ITEMS; ++i) {
        const bool tie = keys[i] == rank.cutoff;
        if (keys[i] > rank.cutoff || (tie && equal < rank.ties_left)) {
            mask |= 1u << i;
        }
        equal += uint(tie);
    }
    return uint2(rank.offset, mask);
}
