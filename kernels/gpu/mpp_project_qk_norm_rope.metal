// One BF16 head at a time, including projection, RMSNorm and half-split
// RoPE. MPP layout adapted from EngineTailor's BF16 GEMM. See NOTICE.
    using Extent = metal::dextents<int32_t, 2>;
    using Matrix = metal::tensor<device bfloat, Extent, metal::tensor_inline>;
    constexpr int BM = 64;
    constexpr int BK = K % 256 == 0 ? 256 : 64;
    constexpr int SG = 4;
    const uint head = threadgroup_position_in_grid.y;
    const uint first = threadgroup_position_in_grid.x * BM;
    const bool query = head < HQ;
    const uint h = query ? head : head - HQ;
    Matrix a((device bfloat*) x, Extent(K, M));
    Matrix w((device bfloat*) (query ? proj_q : proj_k), Extent(K, (query ? HQ : HKV) * 128));

    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(
        BM, 128, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroups<SG>> op;
    using Slice = metal::remove_addrspace_t<decltype(a.slice(0, 0))>;
    auto acc = op.template get_destination_cooperative_tensor<Slice, Slice, float>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int k = 0; k < K; k += BK) {
        auto left = a.slice(k, first);
        auto right = w.slice(k, h * 128);
        op.run(left, right, acc);
    }

    alignas(16) threadgroup bfloat tile[BM * 128];
    metal::tensor<threadgroup bfloat, Extent, metal::tensor_inline> view(tile, Extent(128, BM));
    auto projected = op.template get_destination_cooperative_tensor<Slice, Slice, bfloat>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) projected[i] = bfloat(acc[i]);
    projected.store(view);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint channel = thread_index_in_simdgroup * 4;
    const device bfloat* weight = query ? wq : wk;
    device bfloat* dst = query ? out_q : out_k;
    for (uint row = simdgroup_index_in_threadgroup; row < BM; row += SG) {
        const uint pos = first + row;
        float v[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            v[i] = float(tile[row * 128 + channel + i]);
            sum += v[i] * v[i];
        }
        const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + eps[0]);
        for (uint i = 0; i < 4; ++i) {
            const uint c = channel + i;
            const float value = float(bfloat(v[i] * inv) * weight[c]);
            dst[(size_t(h) * M + pos) * 128 + c] = mi_bf16_rope<128>(value, c, coeff + pos * 128, 1);
        }
    }
