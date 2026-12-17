// Ascending unsigned keys for descending finite BF16, FP16 and FP32.
// Match MLX's FP32 comparison on Metal. Both zero encodings and FP32
// subnormals tie. FP16 subnormals become normal FP32 scores.
template <typename T>
static inline uint mi_radix_key(T v) {
    constexpr uint sign = sizeof(T) == 4 ? 0x80000000u : 0x8000u;
    uint raw;
    if constexpr (sizeof(T) == 4) raw = as_type<uint>(v);
    else raw = as_type<ushort>(v);
    const uint exponent = as_type<uint>(float(v)) & 0x7f800000u;
    if (exponent == 0x7f800000u) return 0xffffffffu;
    const uint bits = exponent == 0u ? 0u : raw;
    return bits ^ ((bits & sign) ? 0u : sign - 1u);
}

// Exclusive offsets for 256 lanes. All callers dispatch full threadgroups.
static inline uint mi_sample_scan(uint count, uint sg, uint lane, threadgroup uint* scratch) {
    const uint total = simd_sum(count);
    const uint offset = simd_prefix_exclusive_sum(count);
    if (lane == 0) scratch[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint group = simd_prefix_exclusive_sum(lane < 8 ? scratch[lane] : 0u);
    return offset + simd_shuffle(group, sg);
}
