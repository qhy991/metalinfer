#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline float apxinf_gdn_log1p(float x) {
    float xp1 = 1.0f + x;
    if (xp1 == metal::numeric_limits<float>::max()) {
        return metal::numeric_limits<float>::max();
    }
    if (xp1 == 1.0f) {
        return x;
    }
    return x * (metal::log(xp1) / (xp1 - 1.0f));
}

template <typename T>
inline T apxinf_gdn_softplus(T x) {
    const T neg_abs = -metal::abs(x);
    const T positive = metal::max(x, T(0));
    if constexpr (metal::is_same_v<T, half>) {
        return T(float(positive) + apxinf_gdn_log1p(float(metal::exp(neg_abs))));
    } else {
        const T exp_term = T(metal::precise::exp(float(neg_abs)));
        const T log_term = T(apxinf_gdn_log1p(float(exp_term)));
        return T(float(positive) + float(log_term));
    }
}

template <typename T>
inline float apxinf_gdn_l2_row_sum(T partial) {
    if constexpr (metal::is_same_v<T, half>) {
        return float(simd_sum(partial));
    } else {
        float tv = float(partial);
        tv += simd_shuffle_xor(tv, short(16));
        tv += simd_shuffle_xor(tv, short(8));
        tv += simd_shuffle_xor(tv, short(4));
        tv += simd_shuffle_xor(tv, short(2));
        tv += simd_shuffle_xor(tv, short(1));
        return tv;
    }
}
