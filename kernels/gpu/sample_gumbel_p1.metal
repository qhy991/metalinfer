    const uint c = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
#ifdef MI_NUCLEUS
    constexpr uint empty = 0xffffffffu;
    const float cutoff = inv_t[1] < 1.0f ? inv_t[1] * stats[2 * r + 1] : INFINITY;
    const size_t row = size_t(r) * N;
#else
    constexpr uint empty = 0;
#endif
    uint bi = empty;
    const uint base = c * CH;
    for (uint k = 0; k < CH / TG; k++) {
      const uint i = base + k * TG + t;
#ifdef MI_NUCLEUS
      // Each SIMD group covers one consecutive block of sorted tokens.
      // Skip complete blocks past p, then evaluate the crossing block
      // with exactly the same within-block scan as sample_topkp_select.
      if (i - lane >= N) break;
      const float mass = prefix[size_t(r) * ((N + 31) / 32) + i / 32];
      if (i - lane != 0 && mass >= cutoff) break;
      const uint token = i < N ? order[row + i] : 0u;
      const float z = i < N ? float(x[row + token]) : -INFINITY;
      const float weight = mi_nucleus_weight(z, stats[2 * r], inv_t[0]);
      const float before = mass + simd_prefix_exclusive_sum(weight);
      if (metal::isfinite(z) && (i == 0 || before < cutoff)) {
        const float score = z * inv_t[0] + et_gumbel(meta_u[0], meta_u[1], meta_u[2] + r, token);
        if (et_argmax_better(score, token, bv, bi)) { bv = score; bi = token; }
      }
#else
      if (i < N) {
        float v = ({ const float _z = x[r * N + i]; metal::isfinite(_z) ? (_z * inv_t[0] + et_gumbel(meta_u[0], meta_u[1], meta_u[2] + r, i)) : -INFINITY; });
        if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
      }
#endif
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
      bi = lane < TG / 32 ? si[lane] : empty;
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (et_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
      if (lane == 0) { pv[r * NC + c] = bv; pi[r * NC + c] = bi; }
    }
