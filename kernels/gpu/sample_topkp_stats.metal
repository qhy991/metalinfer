    const uint r = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float inv_t = params_f[0];
    const device float* rowp = x + size_t(r) * N;

    float lm = -INFINITY;
    for (uint i = tid; i < N; i += TG) {
      float v = rowp[i];
      if (metal::isfinite(v)) lm = metal::max(lm, v);
    }
    threadgroup float tg_m[8];
    threadgroup float tg_gm[1];
    threadgroup float tg_s[8];
    float sm = simd_max(lm);
    if (lane == 0) tg_m[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float m = simd_max((lane < 8) ? tg_m[lane] : -INFINITY);
      if (lane == 0) tg_gm[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gm = tg_gm[0];
    float ls = 0.0f;
    if (metal::isfinite(gm)) {
      for (uint i = tid; i < N; i += TG) {
        float v = rowp[i];
        if (metal::isfinite(v)) ls += metal::fast::exp((v - gm) * inv_t);
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) tg_s[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float tot = simd_sum((lane < 8) ? tg_s[lane] : 0.0f);
      if (lane == 0) {
        stats[r * 2u + 0u] = gm;
        stats[r * 2u + 1u] = tot;
      }
    }
