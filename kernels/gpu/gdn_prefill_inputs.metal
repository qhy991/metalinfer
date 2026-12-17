// One SIMD group per (batch, token, projected head). Read the preceding
// three tokens directly from the history at a chunk boundary. Each key
// head has exactly one writer, including when multiple value heads share it.
    const uint t = thread_position_in_grid.y;
    const uint h = thread_position_in_grid.z % (2 * HK + HV);
    const uint b = thread_position_in_grid.z / (2 * HK + HV);
    const uint length = qkv_shape[1];
    const uint col = thread_index_in_simdgroup * 4;
    const size_t token = size_t(b) * length + t;
    const size_t channel = h * 128 + col;
    const size_t base = size_t(b) * length * C + channel;
    const size_t past = size_t(b) * 3 * C + channel;
    QK x[4];
    float squares = 0;
    for (uint i = 0; i < 4; ++i) {
        float acc = 0;
        for (uint tap = 0; tap < 4; ++tap) {
            const size_t row = t + tap;
            const bfloat sample = row < 3 ? history[past + row * C + i]
                                          : qkv[base + (row - 3) * C + i];
            acc += float(sample) * float(conv_w[(channel + i) * 4 + tap]);
        }
        const bfloat conv = bfloat(acc);
        x[i] = QK(conv * mi_bf16_sigmoid(conv));
        squares += float(x[i]) * float(x[i]);
    }
    if (h < 2 * HK) {
        mi_gdn_normalize(x, squares, h < HK);
        const size_t offset = (token * HK + h % HK) * 128 + col;
        for (uint i = 0; i < 4; ++i) {
            if (h < HK) q[offset + i] = x[i];
            else k[offset + i] = x[i];
        }
    } else {
        const uint hv = h - 2 * HK;
        const size_t head = token * HV + hv;
        for (uint i = 0; i < 4; ++i) v[head * 128 + col + i] = bfloat(x[i]);
        if (col == 0) {
            g[head] = mi_gdn_decay<QK>(a_in[head], dt_bias[hv], float(A_log[hv]));
            beta[head] = mi_bf16_sigmoid(b_in[head]);
        }
    }
    if (t == 0) {
        for (size_t r = 0; r < 3; ++r) {
            const size_t row = length + r;
            for (uint i = 0; i < 4; ++i) {
                next_history[past + r * C + i] = row < 3 ? history[past + row * C + i]
                                                        : qkv[base + (row - 3) * C + i];
            }
        }
    }
