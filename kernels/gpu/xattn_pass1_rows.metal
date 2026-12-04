    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;
    constexpr int TK = 4;
    typedef float U;
    thread U qv[qk_per_thread];
    thread U o[v_per_thread] = {0};

    const int kv_head_idx = threadgroup_position_in_grid.x;
    const int r = thread_position_in_threadgroup.y / GQA;
    const int block_idx = threadgroup_position_in_grid.z;
    const int g = thread_position_in_threadgroup.y % GQA;
    const uint simd_lid = thread_index_in_simdgroup;
    const int h = GQA * kv_head_idx + g;
    const int s_r = dims[0] + r + 1;
    const int lo = WINDOW > 0 ? max(0, s_r - WINDOW) : 0;
    const int N = s_r - lo;
    const int o_offset = h * L + r;

    const device T* queries = q + h * q_strides[1] + r * q_strides[2] + simd_lid * qk_per_thread;
    const device T* keys = k + kv_head_idx * k_strides[1] + (lo + block_idx) * k_strides[2]
        + simd_lid * qk_per_thread;
    const device T* values = v + kv_head_idx * v_strides[1] + (lo + block_idx) * v_strides[2]
        + simd_lid * v_per_thread;
    const device T* relp = rel + r * rel_strides[1] + h * rel_strides[2];
    device T* outp = partials + o_offset * BLOCKS * D + block_idx * D + simd_lid * v_per_thread;

    for (int i = 0; i < qk_per_thread; i++) {
      qv[i] = static_cast<U>(scale[0]) * queries[i];
    }
    U max_score = Limits<U>::finite_min;
    U sum_exp_score = 0;
    if (block_idx == 0) {
      max_score = static_cast<U>(sinks[r * sinks_strides[1] + h * sinks_strides[2]]);
      sum_exp_score = 1;
    }
    const int stride_k_tok = BLOCKS * int(k_strides[2]);
    const int stride_v_tok = BLOCKS * int(v_strides[2]);

    int i = block_idx;
    for (; i + (TK - 1) * BLOCKS < N; i += BLOCKS * TK) {
      T k_reg[TK][qk_per_thread];
      T v_reg[TK][v_per_thread];
      for (int t = 0; t < TK; t++) {
        const device T* kp = keys + t * stride_k_tok;
        for (int j = 0; j < qk_per_thread; j++) {
          k_reg[t][j] = kp[j];
        }
      }
      for (int t = 0; t < TK; t++) {
        const device T* vp = values + t * stride_v_tok;
        for (int j = 0; j < v_per_thread; j++) {
          v_reg[t][j] = vp[j];
        }
      }
      for (int t = 0; t < TK; t++) {
        int ii = i + t * BLOCKS;
        int dd = N - 1 - ii;
        T fm = dd < R ? relp[dd] : T(0);
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) {
          score += qv[j] * static_cast<U>(k_reg[t][j]);
        }
        score = simd_sum(score);
        score += static_cast<U>(fm);
        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < v_per_thread; j++) {
          o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
        }
      }
      keys += TK * stride_k_tok;
      values += TK * stride_v_tok;
    }
    for (; i < N; i += BLOCKS) {
      int dd = N - 1 - i;
      T fm = dd < R ? relp[dd] : T(0);
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += qv[j] * keys[j];
      }
      score = simd_sum(score);
      score += fm;
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * values[j];
      }
      keys += stride_k_tok;
      values += stride_v_tok;
    }
    if (simd_lid == 0) {
      sums[o_offset * BLOCKS + block_idx] = sum_exp_score;
      maxs[o_offset * BLOCKS + block_idx] = static_cast<T>(max_score);
    }
    for (int j = 0; j < v_per_thread; j++) {
      outp[j] = static_cast<T>(o[j]);
    }
