// One SIMD group computes TM interleaved gate/up dot pairs with a
// common BF16 input. The two original weight matrices remain separate.
// Keep the MLX GEMV reduction order and BF16 activation boundaries.
    const uint lane = thread_index_in_simdgroup;
    const uint first = thread_position_in_grid.y * TM;
    const uint r = thread_position_in_grid.z;
    const device bfloat* src = x + size_t(r) * IN;
    float2 sums[TM] = {};
    for (uint col = 4*lane; col < IN; col += 128) {
        float xv[4];
        for (uint i = 0; i < 4; ++i) xv[i] = float(src[col+i]);
        for (uint m = 0; m < TM; ++m) {
            const uint row = first + m;
            if (row >= OUT) continue;
            const size_t at = size_t(row) * IN + col;
            for (uint i = 0; i < 4; ++i) {
                sums[m].x += float(gate[at+i]) * xv[i];
                sums[m].y += float(up[at+i]) * xv[i];
            }
        }
    }
    for (uint m = 0; m < TM; ++m) {
        for (ushort d = 16; d; d >>= 1) sums[m] += simd_shuffle_down(sums[m], d);
        if (lane == 0 && first + m < OUT) {
            const bfloat g = bfloat(sums[m].x);
            y[size_t(r) * OUT + first + m] = (g * mi_bf16_sigmoid(g)) * bfloat(sums[m].y);
        }
    }
