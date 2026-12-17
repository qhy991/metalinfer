// A SIMD group encodes 128 consecutive BF16 weights. Paired projections
// alternate gate and up rows in both the packed and raw group indices.
template<int G>
static inline uint mi_bf16_source_group(uint group) {
    return (group / (2 * G)) * G + group % G;
}

template <typename Descriptor>
static inline void mi_bf16_encode(
        uint i, uint lane, uint4 u, device uint* payload,
        device uint* exponent, device Descriptor* descriptors) {
    const uint group = i / 32;
    const uint4 e = (u >> 7) & 255u;
    const uint lo = simd_min(min(min(e.x, e.y), min(e.z, e.w)));
    const uint hi = simd_max(max(max(e.x, e.y), max(e.z, e.w)));
    const uint4 d = e - lo;
    payload[i] = as_type<uint>(uchar4((u & 127u) | ((u >> 8) & 128u)));
    const uint bits = d.x | (d.y << 4) | (d.z << 8) | (d.w << 12);
    const uint next = simd_shuffle_down(bits, 1);
    if ((lane & 1) == 0) exponent[i / 2] = bits | (next << 16);
    // Byte descriptors refer back to the retained source on overflow.
    // A group containing only exponent 255 also takes this exact path.
    constexpr uint raw = sizeof(Descriptor) == 1 ? 255u : 256u;
    if (lane == 0) descriptors[group] = Descriptor(hi - lo <= 15 ? lo : raw);
}
