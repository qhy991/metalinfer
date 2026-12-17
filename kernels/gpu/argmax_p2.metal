    const uint r = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    // A valid filtered score can be -infinity after temperature scaling.
    // Do not let an unused lane win a tie against that token.
    uint bi = 0xffffffffu;
    for (uint c = t; c < NC; c += TG) {
      float v = pv[r * NC + c];
      uint i = pi[r * NC + c];
      if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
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
      bi = lane < TG / 32 ? si[lane] : 0xffffffffu;
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (et_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
      if (lane == 0) { out[r] = bi == 0xffffffffu ? 0 : bi; }
    }
