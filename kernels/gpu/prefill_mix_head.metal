    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int s = int(gid) / rows;
    const int r = int(gid) - s * rows;
    const int ii = s >> 1;
    const int bi = r / L;
    const int li = r - bi * L;
    const device float* src;
    int es;
    if ((s & 1) != 0) {
      src = msg + ii * int(msg_strides[0]) + bi * int(msg_strides[1]) + li * int(msg_strides[2]);
      es = int(msg_strides[3]);
    } else {
      src = x + ii * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2]);
      es = int(x_strides[3]);
    }
    const int c0 = int(lid) * NR;
    float xv[NR];
    float acc = 0;
    if (c0 + NR <= D) {
      for (int i = 0; i < NR; i++) {
        float xi = src[(c0 + i) * es];
        xv[i] = xi;
        acc += xi * xi;
      }
    } else {
      for (int i = 0; i < NR; i++) {
        if ((c0 + i) < D) {
          float xi = src[(c0 + i) * es];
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
        local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps[0]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* outr = out + size_t(gid) * D + c0;
    for (int i = 0; i < NR; i++) {
      if ((c0 + i) < D) {
        const float t = xv[i] * local_inv_mean[0];
        outr[i] = static_cast<float>(static_cast<TB>(t));
      }
    }
