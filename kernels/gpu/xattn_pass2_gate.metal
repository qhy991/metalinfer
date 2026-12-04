    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;
    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];
    const int q_offset = threadgroup_position_in_grid.x;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const device T* pp = partials + q_offset * BLOCKS * D + simd_gid * D + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device T* mp = maxs + q_offset * BLOCKS;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;
    for (int b = 0; b < BLOCKS / BN; ++b) {
      max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
      U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
      sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
      U factor = fast::exp(mp[simd_gid] - max_score);
      for (int i = 0; i < elem_per_thread; i++) {
        o[i] += factor * static_cast<U>(pp[i]);
      }
      mp += BN;
      sp += BN;
      pp += BN * D;
    }
    for (int i = 0; i < elem_per_thread; i++) {
      outputs[simd_lid * BD + simd_gid] = o[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
      o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
      const int hh = q_offset / L;
      const int rr = q_offset - hh * L;
      for (int i = 0; i < elem_per_thread; i++) {
        const int c = hh * D + simd_gid * elem_per_thread + i;
        const float ov = static_cast<float>(static_cast<T>(o[i]));
        const float gv = static_cast<float>(gate[rr * gate_strides[1] + c * gate_strides[2]]);
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
        const float sg = (gv < 0) ? y : 1.0f - y;
        out[rr * (HQ * D) + c] = static_cast<GT>(ov * sg);
      }
    }
