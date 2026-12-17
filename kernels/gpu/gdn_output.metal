// One SIMD group per 128-wide value head. No intermediate norm tensor.
    const size_t base = size_t(thread_position_in_grid.x) * 4;
    mi_gdn_output<W>(x + base, z + base, norm_w + thread_index_in_simdgroup * 4,
                     params_f[0], SIGMOID, out + base);
