// Shared FP32 nucleus denominator. The reference order sums one strided
// column per thread and then the eight SIMD-group totals (ApxInf #271).
#define MI_TOPK_MASS 1

static inline float mi_topk_sum(float x, uint sg, uint lane, threadgroup float* sums) {
    const float subtotal = simd_sum(x);
    if (lane == 0) sums[sg] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < 8 ? sums[lane] : 0.0f);
}

template <uint WIDTH, typename Pointer>
static inline float mi_topk_row_mass(Pointer row, float maximum, float inv_t,
                                     uint tid, uint sg, uint lane, threadgroup float* sums) {
    float sum = 0.0f;
    if (metal::isfinite(maximum)) {
        for (uint i = tid; i < WIDTH; i += 256) {
            const float v = float(row[i]);
            if (metal::isfinite(v)) sum += metal::fast::exp((v - maximum) * inv_t);
        }
    }
    return mi_topk_sum(sum, sg, lane, sums);
}
