
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline uint qsa_fused_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}
