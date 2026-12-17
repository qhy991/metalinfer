// Read gate and up directly, alternating source matrices at each row.
    const uint i = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint group = i / 32;
    const device bfloat* source = ((group / G) & 1) ? up : weight;
    const uint j = mi_bf16_source_group<G>(group) * 32 + lane;
    mi_bf16_encode(i, lane, uint4(((const device ushort4*)source)[j]),
                   payload, exponent, descriptors);
