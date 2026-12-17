// Shared apxinf multi-row and gathered GEMV tile. See NOTICE.
// All projections keep the same per-lane F32 accumulation and reduction tree.
template<typename T, int R, int IN, int OUT, int BM, int BN, int SM, int SN, int TM, int TN>
struct MIGemv {
    static constant constexpr int block_m = BM * SM * TM;
    static constant constexpr int block_n = BN * SN * TN;
    static constant constexpr int stride = block_m + TM;
    static constant constexpr int scratch_size = BN > 1 ? R * BN * stride : 1;

    static inline int first_row(uint group, uint sg, uint lane) {
        return group * block_m + (SM * (sg / BN) + lane / SN) * TM;
    }

    template<typename Matrix, typename Vectors>
    static inline void run(Matrix mat, Vectors vec, device T *out,
                           threadgroup float *scratch, uint sg, uint lane,
                           int first, int limit, const thread uint *rows) {
        const int part = sg % BN;
        const int col = lane % SN;
        const int start = (part * SN + col) * TN;
        float result[R][TM] = {};
        // Load a vector tile once for all TM outputs. The last column tile
        // can be short, including cases where a whole SIMD group is padding.
        for (int base = 0; base < IN; base += block_n) {
            const int j = base + start;
            float coeff[R][TN];
            for (int r = 0; r < R; ++r) {
                for (int t = 0; t < TN; ++t) {
                    coeff[r][t] = IN % block_n == 0 || j + t < IN
                        ? float(vec[r * IN + j + t]) : 0.0f;
                }
            }
            for (int m = 0; m < TM; ++m) {
                float w[TN];
                const size_t offset = size_t(rows[m]) * IN + j;
                for (int t = 0; t < TN; ++t) {
                    w[t] = IN % block_n == 0 || j + t < IN ? float(mat[offset + t]) : 0.0f;
                }
                for (int r = 0; r < R; ++r) {
                    for (int t = 0; t < TN; ++t) result[r][m] += w[t] * coeff[r][t];
                }
            }
        }

        for (int r = 0; r < R; ++r) {
            for (int m = 0; m < TM; ++m) {
                for (ushort d = SN / 2; d > 0; d >>= 1) {
                    result[r][m] += simd_shuffle_down(result[r][m], d);
                }
            }
        }
        if constexpr (BN > 1) {
            const int local = first % block_m;
            if (col == 0 && part != 0) {
                for (int r = 0; r < R; ++r) {
                    for (int m = 0; m < TM; ++m) {
                        scratch[(r * BN + part) * stride + local + m] = result[r][m];
                    }
                }
            }
            // Every lane participates, even when its input tile was empty.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (col == 0 && part == 0) {
                for (int s = 1; s < BN; ++s) {
                    for (int r = 0; r < R; ++r) {
                        for (int m = 0; m < TM; ++m) {
                            result[r][m] += scratch[(r * BN + s) * stride + local + m];
                        }
                    }
                }
            }
        }
        if (part == 0 && col == 0) {
            for (int r = 0; r < R; ++r) {
                for (int m = 0; m < TM; ++m) {
                    if (first + m < limit) out[r * OUT + first + m] = T(result[r][m]);
                }
            }
        }
    }
};
