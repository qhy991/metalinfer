// Online softmax over interleaved key partitions. The masked path reads
// each 32-token mask tile once per SIMD group and skips all hidden K/V
// loads. The accumulator uses the MLX vector attention convention. See NOTICE.
struct MIQsaPartial {
    float q[8];
    float o[8] = {};
    float maximum = Limits<float>::finite_min;
    float total = 0.0f;

    template <typename K>
    inline float dot_key(K key, size_t ks) const {
        float score = 0.0f;
        for (uint i = 0; i < 8; ++i) score += q[i] * float(key[i * ks]);
        return simd_sum(score);
    }

    template <typename V>
    inline void accumulate(float score, V value, size_t vs) {
        const float next = max(maximum, score);
        const float factor = fast::exp(maximum - next);
        const float weight = fast::exp(score - next);
        maximum = next;
        total = total * factor + weight;
        for (uint i = 0; i < 8; ++i) o[i] = o[i] * factor + weight * float(value[i * vs]);
    }
};

template <uint SPLITS, bool MASKED, uint HEADS, typename Q, typename K, typename V, typename Strides, typename Mask>
static inline void mi_qsa_partial(
        uint kv, uint head, uint split, uint lane, uint n, float scale,
        Q q, K k, V v, Strides qs, Strides ks, Strides vs, Mask mask, size_t ms,
        device bfloat* partials, device float* sums, device float* maxs) {
    MIQsaPartial state[HEADS];
    q += head * qs[1] + lane * 8 * qs[3];
    k += kv * ks[1] + lane * 8 * ks[3];
    v += kv * vs[1] + lane * 8 * vs[3];
    for (uint h = 0; h < HEADS; ++h)
        for (uint i = 0; i < 8; ++i) state[h].q[i] = scale * float(q[h * qs[1] + i * qs[3]]);
    const bool unit = ks[3] == 1 && vs[3] == 1;
    if constexpr (MASKED) {
        for (uint base = split; base < n; base += 32 * SPLITS) {
            const uint token = base + lane * SPLITS;
            uint bits = uint(uint64_t(simd_ballot(token < n && mask[token * ms])));
            while (bits) {
                const uint t = base + ctz(bits) * SPLITS;
                bits &= bits - 1;
                const auto key = k + t * ks[2];
                const auto value = v + t * vs[2];
                for (uint h = 0; h < HEADS; ++h) {
                    if (unit) state[h].accumulate(state[h].dot_key(key, 1), value, 1);
                    else state[h].accumulate(state[h].dot_key(key, ks[3]), value, vs[3]);
                }
            }
        }
    } else {
        uint t = split;
        if (unit) {
            // Issue independent dot products before the sequential softmax
            // update. Preserve the same reduction order within each key.
            constexpr uint TK = 4 / HEADS;
            for (; t + (TK - 1) * SPLITS < n; t += TK * SPLITS) {
                float dots[TK][HEADS];
                for (uint j = 0; j < TK; ++j)
                    for (uint h = 0; h < HEADS; ++h)
                        dots[j][h] = state[h].dot_key(k + (t + j * SPLITS) * ks[2], 1);
                for (uint j = 0; j < TK; ++j)
                    for (uint h = 0; h < HEADS; ++h)
                        state[h].accumulate(dots[j][h], v + (t + j * SPLITS) * vs[2], 1);
            }
        }
        for (; t < n; t += SPLITS)
            for (uint h = 0; h < HEADS; ++h)
                state[h].accumulate(state[h].dot_key(k + t * ks[2], ks[3]), v + t * vs[2], vs[3]);
    }
    for (uint h = 0; h < HEADS; ++h) {
        const size_t at = size_t(head + h) * SPLITS + split;
        if (lane == 0) {
            sums[at] = state[h].total;
            maxs[at] = state[h].maximum;
        }
        for (uint i = 0; i < 8; ++i)
            partials[at * 256 + lane * 8 + i] = bfloat(state[h].o[i]);
    }
}
