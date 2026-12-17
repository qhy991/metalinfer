// One total per consecutive group of 32 sorted ranks.
    const uint r = threadgroup_position_in_grid.y;
    const uint i = thread_position_in_grid.x;
    const size_t row = size_t(r) * N;
    const float z = i < N ? float(x[row + order[row + i]]) : -INFINITY;
    const float maximum = float(x[row + order[row]]);
    const float total = simd_sum(mi_nucleus_weight(z, maximum, params_f[0]));
    if (thread_index_in_simdgroup == 0 && i < N)
        sums[size_t(r) * ((N + 31) / 32) + i / 32] = total;
