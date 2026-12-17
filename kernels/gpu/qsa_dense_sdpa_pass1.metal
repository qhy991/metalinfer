// Single query over all keys. No mask allocation or reads.
    const uint kv = threadgroup_position_in_grid.x;
    const uint head = HPT * (kv * threads_per_threadgroup.y + thread_position_in_threadgroup.y);
    mi_qsa_partial<BLOCKS, false, HPT>(
        kv, head, threadgroup_position_in_grid.z, thread_index_in_simdgroup,
        uint(keys_shape[2]), scale[0], queries, keys, values,
        queries_strides, keys_strides, values_strides, static_cast<const device bool*>(nullptr), 0,
        partials, sums, maxs);
