#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

template <typename T, int NE>
METAL_FUNC void apxinf_router_softmax_row(
    const device T* logits, uint lane, thread float* vals) {
  constexpr int S = NE / 128;
  float ld[S][4];
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
    }
  }
  float lane_max = -metal::numeric_limits<float>::infinity();
  for (int s = 0; s < S; s++) {
    float m = -metal::numeric_limits<float>::max();
    for (int i = 0; i < 4; i++) {
      m = (m < ld[s][i]) ? ld[s][i] : m;
    }
    m = simd_max(m);
    lane_max = int(lane) == s ? m : lane_max;
  }
  const float maxval = simd_max(lane_max);
  float lane_sum = 0;
  for (int s = 0; s < S; s++) {
    float n = 0;
    for (int i = 0; i < 4; i++) {
      const float e = metal::fast::exp(ld[s][i] - maxval);
      ld[s][i] = e;
      n += e;
    }
    n = simd_sum(n);
    lane_sum = int(lane) == s ? n : lane_sum;
  }
  const float normalizer = 1 / simd_sum(lane_sum);
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
    }
  }
}

template <typename T, int K>
METAL_FUNC void apxinf_router_topk_store(
    thread const float* sel_p, thread const uint* sel_i, uint lane,
    device uint32_t* indices, device T* scores) {
  if (lane == 0) {
    float total = 0.0f;
    for (uint j = 0; j < K; ++j) {
      total += sel_p[j];
    }
    for (uint j = 0; j < K; ++j) {
      indices[j] = sel_i[j];
      scores[j] = T(metal::precise::divide(sel_p[j], total));
    }
  }
}

template <typename T, int NE>
struct apxinf_router_topk;

template <int NE>
struct apxinf_router_topk<bfloat16_t, NE> {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void keys(const device bfloat16_t* logits, uint lane, thread uint* key) {
    float vals[PER];
    apxinf_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
    for (uint k = 0; k < PER; ++k) {
      const uint expert = ((k / 4) * 32 + lane) * 4 + (k % 4);
      key[k] = metal::isnan(vals[k])
          ? 0u
          : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
    }
  }

  static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* head) {
    uint a = 0u, b = 0u, c = 0u;
    for (uint k = 0; k < PER; ++k) {
      const uint v = key[k] < below ? key[k] : 0u;
      const bool ga = v > a, gb = v > b, gc = v > c;
      c = gb ? b : (gc ? v : c);
      b = ga ? a : (gb ? v : b);
      a = ga ? v : a;
    }
    head[0] = a;
    head[1] = b;
    head[2] = c;
  }

  static METAL_FUNC uint step(thread const uint* key, thread uint* head, thread int& left) {
    const uint sel = simd_max(head[0]);
    if (sel != 0u && head[0] == sel) {
      head[0] = head[1];
      head[1] = head[2];
      head[2] = 0u;
      if (--left == 0) {
        top3(key, sel, head);
        left = 3;
      }
    }
    return sel;
  }

  template <int K>
  static METAL_FUNC void write(
      const device bfloat16_t* logits, uint lane, device uint32_t* indices,
      device bfloat16_t* scores) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    apxinf_router_topk_store<bfloat16_t, K>(sel_p, sel_i, lane, indices, scores);
  }

  template <int K>
  static METAL_FUNC void write_fused(
      const device bfloat16_t* logits, uint lane, threadgroup uint* tg_rhs,
      device uint32_t* indices, device bfloat16_t* scores, bool write_global) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    if (lane == 0u) {
      for (uint j = 0; j < K; ++j) {
        tg_rhs[j] = sel_i[j];
      }
      if (write_global) {
        float total = 0.0f;
        for (uint j = 0; j < K; ++j) {
          total += sel_p[j];
        }
        for (uint j = 0; j < K; ++j) {
          indices[j] = sel_i[j];
          scores[j] = bfloat16_t(metal::precise::divide(sel_p[j], total));
        }
      }
    }
  }
};
