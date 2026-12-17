// MLX 0.32.5 logaddexp/log1p convention and MLX-LM 0.32.2 GDN tree.
// Copyright (c) 2023-2025 Apple Inc. MIT. See NOTICE.
#define MI_GDN_MLX 1

// The log1p argument is in [0, 1]. Preserve the operand precision
// between log1p and the addition of the positive part.
template <typename F>
static inline F mi_gdn_softplus(F x) {
    const F z = F(metal::exp(-metal::abs(float(x))));
    const float u = 1.0f + float(z);
    const F correction = u == 1.0f ? z : F(float(z) * (metal::log(u) / (u - 1.0f)));
    return F(metal::max(float(x), 0.0f)) + correction;
}

// The packed reference sums 4-key partials in a fixed butterfly tree.
// simd_sum alone can use a different order for FP32.
static inline float4 mi_gdn_sum(float4 v) {
    #pragma unroll
    for (ushort shift = 1; shift < 32; shift <<= 1) v += simd_shuffle_xor(v, shift);
    return v;
}

template <ushort lanes>
static inline float mi_gdn_reduce(thread float* v) {
    float sum = v[0];
    if constexpr (lanes <= 16) sum += v[1];
    if constexpr (lanes <= 8) sum += v[2] + v[3];
    if constexpr (lanes <= 4) sum += (v[4] + v[5]) + (v[6] + v[7]);
    #pragma unroll
    for (ushort shift = 1; shift < lanes; shift <<= 1) sum += simd_shuffle_xor(sum, shift);
    return sum;
}

template <typename F>
static inline float mi_gdn_decay(bfloat a, bfloat bias, float log_rate) {
    const F softplus = mi_gdn_softplus(F(float(a) + float(bias)));
    return metal::precise::exp(-metal::precise::exp(log_rate) * float(softplus));
}

template <typename F>
static inline void mi_gdn_normalize(thread F* x, float squares, bool query) {
    const float inv = metal::precise::rsqrt(simd_sum(squares) / 128.0f + 1e-6f / 128.0f);
    const F scale = query ? F(1.0f / 128.0f) : F(metal::precise::rsqrt(128.0f));
    for (uint i = 0; i < 4; ++i) x[i] = F(float(x[i]) * inv) * scale;
}

// Decode reads one head from threadgroup memory. Prefill reads the same
// four contiguous channels per lane from the packed recurrence output.
template <typename W, typename X, typename Z, typename Weight>
static inline void mi_gdn_output(X x, Z z, Weight weight, float eps, bool sigmoid, device bfloat* out) {
    float xs[4];
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        xs[i] = float(x[i]);
        sumsq += xs[i] * xs[i];
    }
    const float inv = metal::precise::rsqrt(simd_sum(sumsq) / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        const float v = float(z[i]);
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(v)));
        const float sig = v < 0.0f ? y : 1.0f - y;
        const W normed = weight[i] * W(xs[i] * inv);
        out[i] = bfloat(float(normed) * (sigmoid ? sig : v * sig));
    }
}
