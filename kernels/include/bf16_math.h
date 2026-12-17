// Preserve the MLX BF16 sigmoid rounding boundary. See NOTICE.
static inline bfloat mi_bf16_sigmoid(bfloat x) {
    const auto y = 1 / (1 + bfloat(metal::precise::exp(metal::abs(float(x)))));
    return bfloat((x < bfloat(0)) ? y : 1 - y);
}
