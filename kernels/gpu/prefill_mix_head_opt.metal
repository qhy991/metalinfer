    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int N = int(x_shape[0]);
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int c0 = int(lid) * NR;

    int is_msg, ii, r;
    if (DEDUP_X) {
        const int slot = int(gid) / rows;
        r = int(gid) - slot * rows;
        if (slot < N) {
            is_msg = 1;
            ii = slot;
        } else {
            is_msg = 0;
            ii = 0;
        }
    } else {
        const int s = int(gid) / rows;
        r = int(gid) - s * rows;
        is_msg = s & 1;
        ii = s >> 1;
    }
    const int bi = r / L;
    const int li = r - bi * L;
    const device float* src;
    int es;
    bool src_vec4;
    if (is_msg) {
        src = msg + int64_t(ii) * msg_strides[0] + int64_t(bi) * msg_strides[1]
              + int64_t(li) * msg_strides[2];
        es = int(msg_strides[3]);
        src_vec4 = (D % 4 == 0) && (es == 1)
            && ((msg_strides[0] & 3) == 0) && ((msg_strides[1] & 3) == 0)
            && ((msg_strides[2] & 3) == 0);
    } else {
        src = x + int64_t(ii) * x_strides[0] + int64_t(bi) * x_strides[1]
              + int64_t(li) * x_strides[2];
        es = int(x_strides[3]);
        src_vec4 = (D % 4 == 0) && (es == 1)
            && ((x_strides[0] & 3) == 0) && ((x_strides[1] & 3) == 0)
            && ((x_strides[2] & 3) == 0);
    }
    float xv[NR];
    float acc = 0.0f;
    if (c0 + NR <= D) {
        if (src_vec4) {
            const float4 v4 = *(const device float4*)(src + c0);
            for (int i = 0; i < NR; ++i) {
                float xi = v4[i];
                xv[i] = xi;
                acc += xi * xi;
            }
        } else {
            for (int i = 0; i < NR; ++i) {
                float xi = src[(c0 + i) * es];
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                float xi = src[(c0 + i) * es];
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
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv_mean[0];
    if (D % 4 == 0 && c0 + NR <= D) {
        float4 ov;
        for (int i = 0; i < NR; ++i) {
            ov[i] = static_cast<float>(static_cast<TB>(xv[i] * inv));
        }
        if (DEDUP_X && !is_msg) {
            for (int k = 0; k < N; ++k) {
                const size_t s_out = size_t(2 * k) * size_t(rows) + size_t(r);
                *(device float4*)(out + s_out * D + c0) = ov;
            }
        } else {
            const size_t s_out = size_t(2 * ii + is_msg) * size_t(rows) + size_t(r);
            *(device float4*)(out + s_out * D + c0) = ov;
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                const float o = static_cast<float>(static_cast<TB>(xv[i] * inv));
                if (DEDUP_X && !is_msg) {
                    for (int k = 0; k < N; ++k) {
                        const size_t s_out = size_t(2 * k) * size_t(rows) + size_t(r);
                        out[s_out * D + c0 + i] = o;
                    }
                } else {
                    const size_t s_out = size_t(2 * ii + is_msg) * size_t(rows) + size_t(r);
                    out[s_out * D + c0 + i] = o;
                }
            }
        }
    }
