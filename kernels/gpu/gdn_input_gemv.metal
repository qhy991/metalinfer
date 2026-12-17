// Four BF16 projections of one decode input, without packing the matrices.
// Each group handles exactly one weight. Tiny A and B projections use the
// same eight-way split K as independent MLX GEMV, including their tails.
    constexpr int C = (2 * HK + HV) * 128;
    constexpr int Z = HV * 128;
    using Wide = MIGemv<bfloat, 1, IN, C, 8, 1, 1, 32, TM, 4>;
    using Small = MIGemv<bfloat, 1, IN, HV, 1, 8, 1, 32, 4, 4>;
    threadgroup float scratch[Small::scratch_size];
    const int group = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int q_groups = C / Wide::block_m;
    constexpr int wide_groups = (C + Z) / Wide::block_m;
    constexpr int gate_groups = (HV + 3) / 4;

    if (group < wide_groups) {
        const bool is_qkv = group < q_groups;
        const int first = Wide::first_row(is_qkv ? group : group - q_groups, sg, lane);
        uint rows[TM];
        for (int i = 0; i < TM; ++i) rows[i] = first + i;
        Wide::run(is_qkv ? w_qkv : w_z, x, is_qkv ? qkv : z, scratch,
                  sg, lane, first, is_qkv ? C : Z, rows);
    } else {
        const int g = group - wide_groups;
        const bool is_a = g < gate_groups;
        const int first = Small::first_row(is_a ? g : g - gate_groups, sg, lane);
        uint rows[4];
        for (int i = 0; i < 4; ++i) rows[i] = min(first + i, HV - 1);
        Small::run(is_a ? w_a : w_b, x, is_a ? a_out : b_out, scratch,
                   sg, lane, first, HV, rows);
    }
