    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float inv_t = params_f[1];

    float bs = -INFINITY;
    float bz = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float max_z = -INFINITY;
    for (uint c = tid; c < NC; c += TG) {
      float s = as_type<float>(chunks[c * 5u + 0u]);
      uint i = chunks[c * 5u + 1u];
      float z = as_type<float>(chunks[c * 5u + 2u]);
      float mz = as_type<float>(chunks[c * 5u + 3u]);
      if (metal::isfinite(mz)) {
        max_z = metal::max(max_z, mz);
      }
      if (s > bs || (s == bs && i < bi)) {
        bs = s;
        bz = z;
        bi = i;
      }
    }

    threadgroup float tg_bs[8];
    threadgroup float tg_bz[8];
    threadgroup uint tg_bi[8];
    threadgroup float tg_mz[8];
    threadgroup float tg_gmz[1];
    threadgroup float tg_gbz[1];
    threadgroup uint tg_gbi[1];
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
        tg_gbz[0] = gz;
        tg_gbi[0] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmz = tg_gmz[0];
    float ls = 0.0f;
    if (metal::isfinite(gmz)) {
      for (uint c = tid; c < NC; c += TG) {
        float mz = as_type<float>(chunks[c * 5u + 3u]);
        float cs = as_type<float>(chunks[c * 5u + 4u]);
        if (metal::isfinite(mz)) {
          ls += cs * metal::fast::exp((mz - gmz) * inv_t);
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
        float p = (tot > 0.0f && metal::isfinite(tg_gbz[0]) && metal::isfinite(gmz))
            ? (metal::fast::exp((tg_gbz[0] - gmz) * inv_t) / tot)
            : 0.0f;
        out[0] = tg_gbi[0];
        out[1] = as_type<uint>(p);
      }
    }
