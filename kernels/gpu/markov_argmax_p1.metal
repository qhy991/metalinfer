    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint start = tg * CH;
    const float cap = cap_arr[0];
    const bool use_cap = cap > 0.0f;

    float zs[8];
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint t = 0; t < 8; ++t) {
      const uint idx = start + tid + t * TG;
      if (idx < N) {
        float v = static_cast<float>(base[idx]) + static_cast<float>(delta[idx]) + static_cast<float>(fbias[idx]);
        if (use_cap) {
          v = cap * metal::precise::tanh(v / cap);
        }
        if (HAS_VB) {
          v += static_cast<float>(vb[idx]);
        }
        zs[t] = v;
        if (v > bv || (v == bv && idx < bi)) {
          bv = v;
          bi = idx;
        }
      } else {
        zs[t] = -INFINITY;
      }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup float tg_m[1];
    threadgroup float tg_s[8];

    float sm = simd_max(bv);
    uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
    if (lane == 0) {
      tg_v[sg] = sm;
      tg_i[sg] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < 8) ? tg_v[lane] : -INFINITY;
      uint i = (lane < 8) ? tg_i[lane] : 0xFFFFFFFFu;
      float gm = simd_max(v);
      uint gi = simd_min((v == gm) ? i : 0xFFFFFFFFu);
      if (lane == 0) {
        tg_m[0] = gm;
        chunks[tg * 3u + 0u] = as_type<uint>(gm);
        chunks[tg * 3u + 1u] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = tg_m[0];
    float ls = 0.0f;
    if (metal::isfinite(gm)) {
      for (uint t = 0; t < 8; ++t) {
        const uint idx = start + tid + t * TG;
        if (idx < N && metal::isfinite(zs[t])) {
          ls += metal::fast::exp(zs[t] - gm);
        }
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_s[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_s[lane] : 0.0f;
      float gs = simd_sum(s);
      if (lane == 0) {
        chunks[tg * 3u + 2u] = as_type<uint>(gs);
      }
    }
