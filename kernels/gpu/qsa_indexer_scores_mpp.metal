// Metal 4 full tiles. Use one cooperative FP32 accumulator for the sum
// of four rectified head products. The causal mask uses absolute positions.
// Tensor setup follows the EngineTailor BF16 GEMM in this directory.
    using Extent = metal::dextents<int32_t, 2>;
    using Input = metal::tensor<device bfloat, Extent, metal::tensor_inline>;
    using Output = metal::tensor<device float, Extent, metal::tensor_inline>;
    using namespace mpp::tensor_ops;
    const uint m = params[0], n = params[1];
    const uint ratio = params[2], offset = params[3];
    const uint row = threadgroup_position_in_grid.y * BM;
    const uint col = threadgroup_position_in_grid.x * BN;
    const uint first = (offset + row + 1) / ratio;
    const uint last = (offset + row + BM) / ratio;
    if (col >= last) {
        for (uint i = thread_index_in_threadgroup; i < BM * BN; i += SG * 32)
            out[size_t(row + i / BN) * n + col + i % BN] = -FLT_MAX;
        return;
    }

    Input queries((device bfloat*) q, Extent(128, m * 4));
    Input keys((device bfloat*) k, Extent(128, n));
    Output result(out, Extent(n, m));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroups<SG>> op;
    using Slice = metal::remove_addrspace_t<decltype(queries.slice(0, row))>;
    auto sum = op.template get_destination_cooperative_tensor<Slice, Slice, float>();
    #pragma unroll
    for (uint i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        auto dot = op.template get_destination_cooperative_tensor<Slice, Slice, float>();
        #pragma unroll
        for (uint i = 0; i < dot.get_capacity(); ++i) dot[i] = 0.0f;
        for (uint d = 0; d < 128; d += BK) {
            auto lhs = queries.slice(d, h * m + row);
            auto rhs = keys.slice(d, col);
            op.run(lhs, rhs, dot);
        }
        #pragma unroll
        for (uint i = 0; i < sum.get_capacity(); ++i) sum[i] += max(dot[i], 0.0f);
    }
    #pragma unroll
    for (uint i = 0; i < sum.get_capacity(); ++i) {
        const auto xy = sum.get_multidimensional_index(i);
        const bool valid = col + BN <= first || col + xy[0] < (offset + row + xy[1] + 1) / ratio;
        sum[i] = valid ? sum[i] / sqrt(128.0f) : -FLT_MAX;
    }
    auto target = result.slice(col, row);
    sum.store(target);
