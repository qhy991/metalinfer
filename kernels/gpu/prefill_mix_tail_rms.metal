    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int ib = int(gid) / rows;
    const int ri = int(gid) - ib * rows;
    const int bi = ri / L;
    const int li = ri - bi * L;
    const int c0 = int(lid) * NR;

    const device float* gp = gates + int64_t(ib) * gates_strides[0]
                           + int64_t(ri) * gates_strides[1];
    const int gc = int(gates_strides[2]);
    const device float* xp = x + int64_t(ib) * x_strides[0]
                           + int64_t(bi) * x_strides[1]
                           + int64_t(li) * x_strides[2];
    const int xc = int(x_strides[3]);
    const device float* mp = msg + int64_t(ib) * msg_strides[0]
                           + int64_t(bi) * msg_strides[1]
                           + int64_t(li) * msg_strides[2];
    const int mc = int(msg_strides[3]);

    const bool vec4 = (D % 4 == 0)
        && gc == 1 && xc == 1 && mc == 1
        && ((gates_strides[0] & 3) == 0) && ((gates_strides[1] & 3) == 0)
        && ((x_strides[0] & 3) == 0) && ((x_strides[1] & 3) == 0) && ((x_strides[2] & 3) == 0)
        && ((msg_strides[0] & 3) == 0) && ((msg_strides[1] & 3) == 0) && ((msg_strides[2] & 3) == 0);

    float xv[NR];
    float acc = 0.0f;
    if (c0 + NR <= D) {
        if (vec4) {
            const float4 g4 = *(const device float4*)(gp + c0);
            const float4 f4 = *(const device float4*)(gp + D + c0);
            const float4 x4 = *(const device float4*)(xp + c0);
            const float4 m4 = *(const device float4*)(mp + c0);
            for (int i = 0; i < NR; ++i) {
                float xi = et_mix_elem_no_fma(g4[i], f4[i], x4[i], m4[i]);
                xv[i] = xi;
                acc += xi * xi;
            }
        } else {
            for (int i = 0; i < NR; ++i) {
                const int ji = c0 + i;
                float xi = et_mix_elem_no_fma(gp[ji * gc], gp[(D + ji) * gc],
                                              xp[ji * xc], mp[ji * mc]);
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            const int ji = c0 + i;
            if (ji < D) {
                float xi = et_mix_elem_no_fma(gp[ji * gc], gp[(D + ji) * gc],
                                              xp[ji * xc], mp[ji * mc]);
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + static_cast<float>(eps[0]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device TW* wp = MULTI_W ? (ib == 0 ? w0 : (ib == 1 ? w1 : w2)) : w0;
    const int ws = MULTI_W
        ? (ib == 0 ? int(w0_strides[0]) : (ib == 1 ? int(w1_strides[0]) : int(w2_strides[0])))
        : int(w0_strides[0]);
    device TO* outr = out + size_t(gid) * D + c0;
    if (c0 + NR <= D) {
        for (int i = 0; i < NR; ++i) {
            const float wi = static_cast<float>(wp[(c0 + i) * ws]);
            const float t = xv[i] * local_inv_mean[0];
            outr[i] = static_cast<TO>(wi * t);
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                const float wi = static_cast<float>(wp[(c0 + i) * ws]);
                const float t = xv[i] * local_inv_mean[0];
                outr[i] = static_cast<TO>(wi * t);
            }
        }
    }
