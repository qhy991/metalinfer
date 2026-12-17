// Dynamic symmetric INT8 row scales. Adapted from h3-metal (MIT, see NOTICE).
static inline float mi_h3_quant_scale(float local_max, threadgroup float* scratch,
                                      uint lane, uint sg, device float* scale) {
    const float group_max = simd_max(local_max);
    if (lane == 0) scratch[sg] = group_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every SIMD group reads the same eight maxima. No scratch rewrite or
    // second barrier is needed to distribute the result to every lane.
    const float row_max = simd_max(lane < 8 ? scratch[lane] : 0.0f);
    const float extent = row_max > 0.0f ? row_max : 1.0f;
    if (sg == 0 && lane == 0) *scale = extent / 127.0f;
    return 127.0f / extent;
}

static inline int8_t mi_h3_quantize(bfloat x, float scale) {
    return int8_t(clamp(int(rint(float(x) * scale)), -127, 127));
}
