    const uint c = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0;
    const uint base = c * CH;
    for (uint k = 0; k < CH / TG; k++) {
      const uint i = base + k * TG + t;
      if (i < N) {
        float v = ({ const float _z = x[r * N + i]; metal::isfinite(_z) ? (_z * inv_t[0] + et_gumbel(meta_u[0], meta_u[1], meta_u[2] + r, i)) : -INFINITY; });
        if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
      }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (et_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0;
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (et_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
      if (lane == 0) { pv[r * NC + c] = bv; pi[r * NC + c] = bi; }
    }
