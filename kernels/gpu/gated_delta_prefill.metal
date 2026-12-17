// Unmasked BF16 Gated DeltaNet with FP32 state. See NOTICE for the MLX-LM
// reduction convention. LANES adjacent threads own one row of the state.
// Keep each chain of four products and all five butterfly levels in order,
// including the lower levels that fit inside a lane.
    constexpr uint chunks = 32 / LANES;
    const uint lane = thread_index_in_simdgroup % LANES;
    const uint row = thread_position_in_grid.y * (32 / LANES)
                   + thread_index_in_simdgroup / LANES;
    const uint n = thread_position_in_grid.z;
    const uint hv = n % HV;
    const uint hk = hv / (HV / HK);
    const uint length = q_shape[1];
    const size_t t0 = size_t(n / HV) * length;
    const uint col = lane * (128 / LANES);
    const size_t offset = (size_t(n) * 128 + row) * 128 + col;
    float s[chunks * 4];
    for (uint i = 0; i < chunks; ++i) {
        for (uint j = 0; j < 4; ++j) s[4*i + j] = state[offset + 4*i + j];
    }

    const size_t q0 = (t0 * HK + hk) * 128 + col;
    const size_t h0 = t0 * HV + hv;
    const size_t v0 = h0 * 128 + row;
    q += q0;
    k += q0;
    g += h0;
    beta += h0;
    v += v0;
    y += v0;
    for (uint t = 0; t < length; ++t) {
        const float decay = *g;
        float partial[chunks];
        for (uint i = 0; i < chunks; ++i) {
            float sum = 0;
            for (uint j = 0; j < 4; ++j) {
                s[4*i + j] *= decay;
                sum += s[4*i + j] * float(k[4*i + j]);
            }
            partial[i] = sum;
        }
        const float delta = (float(*v) - mi_gdn_reduce<LANES>(partial)) * float(*beta);
        for (uint i = 0; i < chunks; ++i) {
            float sum = 0;
            for (uint j = 0; j < 4; ++j) {
                s[4*i + j] += float(k[4*i + j]) * delta;
                sum += s[4*i + j] * float(q[4*i + j]);
            }
            partial[i] = sum;
        }
        const float result = mi_gdn_reduce<LANES>(partial);
        if (lane == 0) *y = bfloat(result);
        q += HK * 128;
        k += HK * 128;
        v += HV * 128;
        y += HV * 128;
        beta += HV;
        g += HV;
    }
    for (uint i = 0; i < chunks; ++i) {
        for (uint j = 0; j < 4; ++j) next_state[offset + 4*i + j] = s[4*i + j];
    }
