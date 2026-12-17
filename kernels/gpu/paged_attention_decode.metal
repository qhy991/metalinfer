// GQA paged decode. One group updates Q_TILE heads sharing a KV head.
// Grid (256 * HQ / Q_TILE, batch, PARTS), group (256, 1, 1).
// Single-pass output is [B, HQ, D]. Split passes write FP32 scratch
// [B, HQ, PARTS * (D + 2)] for paged_attention_reduce.
    constexpr uint WIDTH = HEAD_DIM / 32;
    constexpr uint GROUPS = 8;
    const uint hq = threadgroup_position_in_grid.x * Q_TILE;
    const uint b = threadgroup_position_in_grid.y;
    const uint part = threadgroup_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hkv = hq / (HQ / HKV);
    const uint length = min(uint(max(context_lens[b], 0)), uint(BLOCK_SIZE) * MAX_BLOCKS_PER_SEQ);
    const size_t head = size_t(b) * HQ + hq;
    const size_t q_base = head * HEAD_DIM + lane * WIDTH;

    float q[Q_TILE][WIDTH];
    float acc[Q_TILE][WIDTH] = {};
    float peak[Q_TILE];
    float mass[Q_TILE] = {};
    for (uint r = 0; r < Q_TILE; ++r) {
        peak[r] = -INFINITY;
        for (uint i = 0; i < WIDTH; ++i) {
            q[r][i] = float(query[q_base + r * HEAD_DIM + i]) * scale[0];
        }
    }

    const size_t table = size_t(b) * MAX_BLOCKS_PER_SEQ;
    // Stripe whole groups of eight tokens. Empty stripes never read a page.
    for (uint t = part * GROUPS + sg; t < length; t += GROUPS * PARTS) {
        const uint page = uint(block_tables[table + t / BLOCK_SIZE]);
        if (page >= uint(k_cache_shape[0])) continue;
        const size_t token = size_t(page) * BLOCK_SIZE + t % BLOCK_SIZE;
        const size_t base = (token * HKV + hkv) * HEAD_DIM + lane * WIDTH;
        float k[WIDTH], v[WIDTH];
        for (uint i = 0; i < WIDTH; ++i) {
            k[i] = float(k_cache[base + i]);
            v[i] = float(v_cache[base + i]);
        }
        for (uint r = 0; r < Q_TILE; ++r) {
            float dot = 0.0f;
            for (uint i = 0; i < WIDTH; ++i) dot = fma(q[r][i], k[i], dot);
            dot = simd_sum(dot);
            const float next = max(peak[r], dot);
            const float alpha = metal::exp(peak[r] - next);
            const float p = metal::exp(dot - next);
            mass[r] = mass[r] * alpha + p;
            for (uint i = 0; i < WIDTH; ++i) {
                acc[r][i] = fma(p, v[i], acc[r][i] * alpha);
            }
            peak[r] = next;
        }
    }

    threadgroup float maxima[Q_TILE][GROUPS];
    threadgroup float masses[Q_TILE][GROUPS];
    threadgroup float sums[Q_TILE][GROUPS][HEAD_DIM];
    for (uint r = 0; r < Q_TILE; ++r) {
        if (lane == 0) {
            maxima[r][sg] = peak[r];
            masses[r][sg] = mass[r];
        }
        for (uint i = 0; i < WIDTH; ++i) sums[r][sg][lane * WIDTH + i] = acc[r][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce each query head in a separate SIMD group.
    if (sg >= Q_TILE) return;
    float m = -INFINITY;
    for (uint s = 0; s < GROUPS; ++s) m = max(m, maxima[sg][s]);
    float denom = 0.0f;
    float sum[WIDTH] = {};
    for (uint s = 0; s < GROUPS; ++s) {
        if (masses[sg][s] == 0.0f) continue;
        const float w = metal::exp(maxima[sg][s] - m);
        denom += masses[sg][s] * w;
        for (uint i = 0; i < WIDTH; ++i) {
            sum[i] = fma(sums[sg][s][lane * WIDTH + i], w, sum[i]);
        }
    }
    if constexpr (PARTS == 1) {
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        for (uint i = 0; i < WIDTH; ++i) out[q_base + i] = T(sum[i] * inv);
    } else {
        // Store contiguous maxima and masses, then aligned FP32 vectors.
        const size_t row = (head + sg) * PARTS * (HEAD_DIM + 2);
        device float* scratch = reinterpret_cast<device float*>(out);
        if (lane == 0) {
            scratch[row + part] = m;
            scratch[row + PARTS + part] = denom;
        }
        const size_t at = row + 2 * PARTS + part * HEAD_DIM + lane * WIDTH;
        for (uint i = 0; i < WIDTH; ++i) scratch[at + i] = sum[i];
    }
