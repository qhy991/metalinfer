    using Tile = MIGemv<T, R, IN, OUT, BM, BN, SM, SN, TM, TN>;
    threadgroup float scratch[Tile::scratch_size];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int first = Tile::first_row(threadgroup_position_in_grid.x, sg, lane);
    if (BN == 1 && first >= OUT) return;
    uint rows[TM];
    for (int m = 0; m < TM; ++m) rows[m] = min(first + m, OUT - 1);
    Tile::run(mat, vec, out, scratch, sg, lane, first, OUT, rows);
