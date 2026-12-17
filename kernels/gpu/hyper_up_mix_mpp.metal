// Metal 4 BF16 prefill. Accumulate one stream at a time so the four
// projected blocks never have to be materialized in device memory.
// The tensor setup uses the EngineTailor GEMM layout. See NOTICE.
    using Extent = metal::dextents<int32_t, 2>;
    using Matrix = metal::tensor<device bfloat, Extent, metal::tensor_inline>;
    const uint row = threadgroup_position_in_grid.y * BM;
    const uint col = threadgroup_position_in_grid.x * BN;
    Matrix input((device bfloat*) a, Extent(256, M));
    Matrix weight((device bfloat*) up, Extent(256, 8192));
    Matrix streams((device bfloat*) normed, Extent(8192, M));
    Matrix output(mixed, Extent(2048, M));
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroups<SG>> op;
    using Slice = metal::remove_addrspace_t<decltype(input.slice(0, row))>;
    auto result = op.template get_destination_cooperative_tensor<Slice, Slice, bfloat>();
    #pragma unroll
    for (uint i = 0; i < result.get_capacity(); ++i) result[i] = bfloat(0);
    for (uint s = 0; s < 4; ++s) {
        const uint channel = s * 2048 + col;
        auto dots = op.template get_destination_cooperative_tensor<Slice, Slice, float>();
        #pragma unroll
        for (uint i = 0; i < dots.get_capacity(); ++i) dots[i] = 0.0f;
        for (uint k = 0; k < 256; k += BK) {
            auto lhs = input.slice(k, row);
            auto rhs = weight.slice(k, channel);
            op.run(lhs, rhs, dots);
        }
        auto values = op.template get_destination_cooperative_tensor<Slice, Slice, bfloat>();
        auto source = streams.slice(channel, row);
        values.load(source);
        #pragma unroll
        for (uint i = 0; i < dots.get_capacity(); ++i) {
            #pragma clang fp contract(off)
            const bfloat v = mi_bf16_sigmoid(bfloat(dots[i])) * values[i];
            result[i] = bfloat(result[i] + v);
        }
    }
    #pragma unroll
    for (uint i = 0; i < result.get_capacity(); ++i) result[i] *= bfloat(0.25f);
    auto target = output.slice(col, row);
    result.store(target);
