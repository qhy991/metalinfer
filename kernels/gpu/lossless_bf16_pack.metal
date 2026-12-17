// Each SIMD group encodes 128 BF16 values. The caller gathers groups
// marked 256 in a compact, uncompressed buffer before the first GEMV.
    const uint i = thread_position_in_grid.x;
    mi_bf16_encode(i, thread_index_in_simdgroup, uint4(((const device ushort4*)weight)[i]),
                   payload, exponent, descriptors);
