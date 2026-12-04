    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint start = tg * CH;
    const float cap = params_f[0];
    const float inv_t = params_f[1];
    const bool use_cap = cap > 0.0f;
    const uint seed_lo = seed_u[0];
    const uint seed_hi = seed_u[1];
    const uint pos = pos_u[0];

    float zs[8];
    float bs = -INFINITY;
    float bz = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float max_z = -INFINITY;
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
        if (metal::isfinite(v)) {
          max_z = metal::max(max_z, v);
          const float sc = v * inv_t + et_gumbel(seed_lo, seed_hi, pos, idx);
          if (sc > bs || (sc == bs && idx < bi)) {
            bs = sc;
            bz = v;
            bi = idx;
          }
        }
      } else {
        zs[t] = -INFINITY;
      }
    }

    threadgroup float tg_bs[8];
    threadgroup float tg_bz[8];
    threadgroup uint tg_bi[8];
    threadgroup float tg_mz[8];
    threadgroup float tg_gmz[1];
    threadgroup float tg_sum[8];

    float sms = simd_max(bs);
    uint smi = simd_min((bs == sms) ? bi : 0xFFFFFFFFu);
    float smz = simd_max((bi == smi && bs == sms) ? bz : -INFINITY);
    float sm_maxz = simd_max(max_z);
    if (lane == 0) {
      tg_bs[sg] = sms;
      tg_bz[sg] = smz;
      tg_bi[sg] = smi;
      tg_mz[sg] = sm_maxz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_bs[lane] : -INFINITY;
      uint i = (lane < 8) ? tg_bi[lane] : 0xFFFFFFFFu;
      float z = (lane < 8) ? tg_bz[lane] : -INFINITY;
      float mz = (lane < 8) ? tg_mz[lane] : -INFINITY;
      float gs = simd_max(s);
      uint gi = simd_min((s == gs) ? i : 0xFFFFFFFFu);
      float gz = simd_max((i == gi && s == gs) ? z : -INFINITY);
      float gmz = simd_max(mz);
      if (lane == 0) {
        tg_gmz[0] = gmz;
        chunks[tg * 5u + 0u] = as_type<uint>(gs);
        chunks[tg * 5u + 1u] = gi;
        chunks[tg * 5u + 2u] = as_type<uint>(gz);
        chunks[tg * 5u + 3u] = as_type<uint>(gmz);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmz = tg_gmz[0];
    float ls = 0.0f;
    if (metal::isfinite(gmz)) {
      for (uint t = 0; t < 8; ++t) {
        const uint idx = start + tid + t * TG;
        if (idx < N && metal::isfinite(zs[t])) {
          ls += metal::fast::exp((zs[t] - gmz) * inv_t);
        }
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_sum[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_sum[lane] : 0.0f;
      float tot = simd_sum(s);
      if (lane == 0) {
        chunks[tg * 5u + 4u] = as_type<uint>(tot);
      }
    }
