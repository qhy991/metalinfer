    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint c = tid; c < NC; c += TG) {
      float v = as_type<float>(chunks[c * 3u + 0u]);
      uint i = chunks[c * 3u + 1u];
      if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
      }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup float tg_m[1];
    threadgroup uint tg_bi[1];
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
        tg_bi[0] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = tg_m[0];
    float ls = 0.0f;
    if (metal::isfinite(gm)) {
      for (uint c = tid; c < NC; c += TG) {
        float cv = as_type<float>(chunks[c * 3u + 0u]);
        float cs = as_type<float>(chunks[c * 3u + 2u]);
        if (metal::isfinite(cv)) {
          ls += cs * metal::fast::exp(cv - gm);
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
        out[0] = tg_bi[0];
        out[1] = as_type<uint>(gs > 0.0f ? (1.0f / gs) : 0.0f);
      }
    }
