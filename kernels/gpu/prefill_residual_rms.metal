    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const float eps_v = static_cast<float>(eps[0]);
    const size_t base = size_t(gid) * D + lid * NR;
    float xv[NR];
    float acc = 0;
    if (lid * NR + NR <= D) {
      for (int i = 0; i < NR; i++) {
        float xi = BOUNDARY ? static_cast<float>(a[base + i])
                            : static_cast<float>(h[base + i]) + static_cast<float>(a[base + i]);
        xv[i] = xi;
        acc += xi * xi;
      }
    } else {
      for (int i = 0; i < NR; i++) {
        if ((lid * NR + i) < D) {
          float xi = BOUNDARY ? static_cast<float>(a[base + i])
                              : static_cast<float>(h[base + i]) + static_cast<float>(a[base + i]);
          xv[i] = xi;
          acc += xi * xi;
        }
      }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
      local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
      local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
      acc = simd_sum(local_sums[simd_lane_id]);
      if (simd_lane_id == 0) {
        local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps_v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NR; i++) {
      if ((lid * NR + i) < D) {
        res[base + i] = xv[i];
        const float t = xv[i] * local_inv_mean[0];
        nrm[base + i] = 1.0f * t;
      }
    }
