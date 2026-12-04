    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (c >= uint(C)) return;
    const int64_t L = gate_shape[1];
    const int64_t ri = int64_t(r);
    const int64_t bi = ri / L;
    const int64_t li = ri - bi * L;
    const int64_t ci = int64_t(c);
    const int64_t hi = ci / HD;
    const int64_t di = ci - hi * HD;
    const float ov = static_cast<float>(attn[bi * attn_strides[0] + hi * attn_strides[1]
                                             + li * attn_strides[2] + di * attn_strides[3]]);
    const float gv = static_cast<float>(gate[bi * gate_strides[0] + li * gate_strides[1]
                                             + ci * gate_strides[2]]);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
    const float sg = (gv < 0) ? y : 1.0f - y;
    out[size_t(r) * C + c] = static_cast<T>(ov * sg);
