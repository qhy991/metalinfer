// Use the same 32-rank blocks and FP32 exponential as sample_topkp_select.
#define MI_NUCLEUS 1

static inline float mi_nucleus_weight(float z, float maximum, float inv_t) {
    return metal::isfinite(z) ? metal::precise::exp((z - maximum) * inv_t) : 0.0f;
}
