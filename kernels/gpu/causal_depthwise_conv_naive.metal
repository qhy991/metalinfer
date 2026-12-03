// Naive reference for the paired bench. Same math as causal_depthwise_conv,
// one thread per output, no tiling assumptions. Used only as the bench
// baseline arm. Not a promoted kernel.
    const int c = thread_position_in_grid.x;
    const int t = thread_position_in_grid.y;
    if (t >= length) return;
    const device InT* w = weight + c * kernel_size;
    float acc = 0.0;
    for (int i = 0; i < kernel_size; ++i) {
        const int row = t + i - (kernel_size - 1);
        const InT value = row >= 0 ? x[row * C + c] : InT(0);
        acc += static_cast<float>(value) * static_cast<float>(w[i]);
    }
    out[t * C + c] = static_cast<InT>(acc);
