    inkling2_nax::banded_attention<T, BQ, BK, 128, 128, 4, 1, HQ, HKV, R>(
        q, k, v, rel, sink, out, q_strides, k_strides, v_strides,
        rel_strides, sink_strides, dims[0], dims[1], scale[0],
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
        threadgroup_position_in_grid);
