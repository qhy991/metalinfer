// Half-split RoPE following BF16 Q/K RMSNorm. One SIMD group per head.
// Inputs are strided [B, L, H, D], including a view of gated Q. Each
// coefficient row contains the cosines followed by the sines.
    constexpr uint BLOCKS = DIM / 128;
    const uint lane = thread_index_in_simdgroup;
    const uint row = thread_position_in_grid.x / 32;
    const uint head = row % (HQ + HKV);
    const uint pos = (row / (HQ + HKV)) % LENGTH;
    const uint batch = row / (HQ + HKV) / LENGTH;
    const bool is_query = head < HQ;
    const uint h = is_query ? head : head - HQ;
    const auto src = is_query ? q : k;
    const auto stride = is_query ? q_strides : k_strides;
    const size_t base = batch * stride[0] + pos * stride[1] + h * stride[2];
    const size_t dst = ((size_t(batch) * (is_query ? HQ : HKV) + h) * LENGTH + pos) * DIM;
    device bfloat* output = is_query ? out_q : out_k;

    float x[BLOCKS][4];
    float square = 0.0f;
    for (uint b = 0; b < BLOCKS; ++b) {
        float local = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint c = b * 128 + lane * 4 + i;
            x[b][i] = float(src[base + c * stride[3]]);
            local += x[b][i] * x[b][i];
        }
        square += simd_sum(local);
    }
    const float inv = metal::precise::rsqrt(square / float(DIM) + eps[0]);
    for (uint b = 0; b < BLOCKS; ++b) {
        for (uint i = 0; i < 4; ++i) {
            const uint c = b * 128 + lane * 4 + i;
            const bfloat weight = is_query ? wq[c * wq_strides[0]] : wk[c * wk_strides[0]];
            const float value = float(bfloat(x[b][i] * inv) * weight);
            output[dst + c] = b == 0
                ? mi_bf16_rope<ROT>(value, c, coeff + pos * coeff_strides[0], coeff_strides[1])
                : bfloat(value);
        }
    }
