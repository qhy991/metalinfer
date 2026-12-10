
#define LOAD_K(slot, idx)                                                   \
    if ((idx) < N) {                                                        \
        const device T* kq = kp + ((idx) - first) / STRIDE * k_inner;        \
        for (int e = 0; e < PT; e++) {                                      \
            ks##slot[e] = kq[e];                                            \
        }                                                                   \
    }
#define LOAD_V(slot, idx)                                                   \
    if ((idx) < N) {                                                        \
        const device T* vq = vp + ((idx) - first) / STRIDE * v_inner;        \
        for (int e = 0; e < PT; e++) {                                      \
            vs##slot[e] = vq[e];                                            \
        }                                                                   \
    }
#define SCORE(slot)                                                         \
    for (int j = 0; j < HPT; j++) {                                         \
        U score = 0;                                                        \
        for (int e = 0; e < PT; e++) {                                      \
            score += q[j][e] * static_cast<U>(ks##slot[e]);                 \
        }                                                                   \
        scores[j][slot] = simd_sum(score);                                  \
    }
#define UPDATE(slot)                                                        \
    for (int j = 0; j < HPT; j++) {                                         \
        U score = scores[j][slot];                                          \
        U new_max = max(max_score[j], score);                               \
        U factor = fast::exp(max_score[j] - new_max);                       \
        U exp_score = fast::exp(score - new_max);                           \
        max_score[j] = new_max;                                             \
        sum_exp_score[j] = sum_exp_score[j] * factor + exp_score;           \
        for (int e = 0; e < PT; e++) {                                      \
            o[j][e] = o[j][e] * factor + exp_score * static_cast<U>(vs##slot[e]); \
        }                                                                   \
    }
#define CHAIN(first_key)                                                    \
    T ks0[PT], vs0[PT], ks1[PT], vs1[PT], ks2[PT], vs2[PT], ks3[PT], vs3[PT]; \
    LOAD_K(0, first_key) LOAD_V(0, first_key)                               \
    LOAD_K(1, first_key + STRIDE) LOAD_V(1, first_key + STRIDE)             \
    LOAD_K(2, first_key + 2 * STRIDE) LOAD_V(2, first_key + 2 * STRIDE)     \
    LOAD_K(3, first_key + 3 * STRIDE) LOAD_V(3, first_key + 3 * STRIDE)     \
    for (int i = first_key; i < N; i += 4 * STRIDE) {                       \
        U scores[HPT][4];                                                   \
        SCORE(0)                                                            \
        if (i + STRIDE < N) { SCORE(1) }                                    \
        if (i + 2 * STRIDE < N) { SCORE(2) }                                \
        if (i + 3 * STRIDE < N) { SCORE(3) }                                \
        LOAD_K(0, i + 4 * STRIDE)                                           \
        LOAD_K(1, i + 5 * STRIDE)                                           \
        LOAD_K(2, i + 6 * STRIDE)                                           \
        LOAD_K(3, i + 7 * STRIDE)                                           \
        UPDATE(0)                                                           \
        LOAD_V(0, i + 4 * STRIDE)                                           \
        if (i + STRIDE >= N) break;                                         \
        UPDATE(1)                                                           \
        LOAD_V(1, i + 5 * STRIDE)                                           \
        if (i + 2 * STRIDE >= N) break;                                     \
        UPDATE(2)                                                           \
        LOAD_V(2, i + 6 * STRIDE)                                           \
        if (i + 3 * STRIDE >= N) break;                                     \
        UPDATE(3)                                                           \
        LOAD_V(3, i + 7 * STRIDE)                                           \
    }
