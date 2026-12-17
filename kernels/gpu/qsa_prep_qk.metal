// Q and gate are interleaved per head. Leave gates in their original
// projection and transpose only normalized Q and K into attention layout.
    const uint lane = thread_index_in_simdgroup;
    const uint h = thread_position_in_grid.y;
    const uint t = thread_position_in_grid.z;
    const uint length = uint(q_proj_shape[0]);
    const bool is_q = h < QH;
    const uint head = is_q ? h : h - QH;
    bfloat y[8];
    if (is_q) {
        const size_t start = (size_t(t) * QH + head) * 512;
        mi_qsa_rotate<256>(q_proj + start, q_scale, positions[t], inv_freq, eps[0], lane, y);
    } else {
        const size_t start = (size_t(t) * KH + head) * 256;
        mi_qsa_rotate<256>(k_proj + start, k_scale, positions[t], inv_freq, eps[0], lane, y);
    }
    device bfloat* out = (is_q ? queries : keys) + (size_t(head) * length + t) * 256;
    for (uint b = 0; b < 2; ++b)
        for (uint j = 0; j < 4; ++j)
            out[b * 128 + lane * 4 + j] = y[b * 4 + j];
