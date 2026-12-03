// Graft (2026-10-21): BF16 q/k RMSNorm and RoPE for one decode row, at the stock path's rounding boundaries.
//
// The stock path is mlx-audio's `q_norm`/`k_norm` (`nn.RMSNorm` -> `mx.fast.rms_norm`) followed by
// `apply_rotary_pos_emb`, both on BF16. MLX's `rms_single_row` (RMS_N_READS 4, one 32-thread threadgroup for a
// 128-wide row) accumulates in F32 in the order lane l over columns 4l..4l+3, `simd_sum` over the 32 lanes,
// `precise::rsqrt(acc / 128 + eps)`, and writes `w * T(x * inv)`: the normalized value is rounded to BF16 first,
// then multiplied by the BF16 weight and rounded again. RoPE then rounds the two products and their sum. This kernel
// keeps every one of those boundaries: the reduction order is the stock order (one 32-lane simdgroup, four reads per
// lane), the norm has the same two BF16 roundings, and the rotation has the same three. `EPSILON` is replaced by the
// wrapper with the checkpoint's eps as an f32 literal.
uint lid = thread_position_in_threadgroup.x;          // 0..31
uint head = threadgroup_position_in_grid.x;           // 0..23: 16 q heads, then 8 kv heads
bool is_q = head < 16u;
uint row_offset = (is_q ? head : head - 16u) * 128u;

float total = 0.0f;
#pragma unroll
for (uint j = 0; j < 4u; ++j) {
    uint column = lid * 4u + j;
    float value = static_cast<float>(is_q ? q_input[row_offset + column] : k_input[row_offset + column]);
    total = total + value * value;
}
total = simd_sum(total);
float inverse_rms = metal::precise::rsqrt(total / 128.0f + EPSILON);

threadgroup T normalized_row[128];
#pragma unroll
for (uint j = 0; j < 4u; ++j) {
    uint column = lid * 4u + j;
    float value = static_cast<float>(is_q ? q_input[row_offset + column] : k_input[row_offset + column]);
    T normalized = static_cast<T>(value * inverse_rms);                       // stock rounding 1: the normalized value
    float weight = is_q ? q_weight[column] : k_weight[column];
    normalized_row[column] = static_cast<T>(float(normalized) * weight);      // stock rounding 2: the BF16 weight
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
for (uint j = 0; j < 4u; ++j) {
    uint column = lid * 4u + j;
    uint partner = column < 64u ? column + 64u : column - 64u;
    T normalized = normalized_row[column];
    T rotate_half = column < 64u ? static_cast<T>(-normalized_row[partner]) : normalized_row[partner];
    T cos_value = static_cast<T>(cos_row[column]);
    T sin_value = static_cast<T>(sin_row[column]);
    T left = static_cast<T>(normalized * cos_value);                          // stock rounding 3
    T right = static_cast<T>(rotate_half * sin_value);                        // stock rounding 4
    T rotated = static_cast<T>(left + right);                                 // stock rounding 5
    if (is_q) {
        q_output[row_offset + column] = rotated;
    } else {
        k_output[row_offset + column] = rotated;
    }
}
