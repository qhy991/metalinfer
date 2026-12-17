// Two BF16 projections share a left slice. Apply SwiGLU to corresponding
// accumulator elements before storing, preserving MLX's BF16 rounding.
// MPP layout derived from EngineTailor's BF16 GEMM. See NOTICE.
    using Extent = metal::dextents<int32_t, 2>;
    using Matrix = metal::tensor<device bfloat, Extent, metal::tensor_inline>;
    // Adjacent workgroups reuse a gate/up column tile across several
    // input row tiles before advancing to another part of the weights.
    const uint slot = threadgroup_position_in_grid.x;
    const int row = (threadgroup_position_in_grid.y * STRIPE + slot % STRIPE) * BM;
    const int col = (slot / STRIPE) * BN;
    Matrix a((device bfloat*) x, Extent(K, M));
    Matrix g((device bfloat*) gate, Extent(K, N));
    Matrix u((device bfloat*) up, Extent(K, N));
    Matrix output(y, Extent(N, M));

    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroups<SG>> op;
    using Slice = metal::remove_addrspace_t<decltype(a.slice(0, row))>;
    auto gate_tile = op.template get_destination_cooperative_tensor<Slice, Slice, float>();
    auto up_tile = op.template get_destination_cooperative_tensor<Slice, Slice, float>();
    #pragma unroll
    for (uint i = 0; i < gate_tile.get_capacity(); ++i) {
        gate_tile[i] = 0.0f;
        up_tile[i] = 0.0f;
    }
    for (int k = 0; k < K; k += BK) {
        auto left = a.slice(k, row);
        auto right_gate = g.slice(k, col);
        auto right_up = u.slice(k, col);
        op.run(left, right_gate, gate_tile);
        op.run(left, right_up, up_tile);
    }
    auto result = op.template get_destination_cooperative_tensor<Slice, Slice, bfloat>();
    #pragma unroll
    for (uint i = 0; i < gate_tile.get_capacity(); ++i) {
        const bfloat value = bfloat(gate_tile[i]);
        result[i] = (value * mi_bf16_sigmoid(value)) * bfloat(up_tile[i]);
    }
    auto target = output.slice(col, row);
    result.store(target);
