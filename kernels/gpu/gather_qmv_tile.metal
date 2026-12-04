    constexpr int PACKS = FAST ? 2 : 1;
    constexpr int PF = 32 / BITS;
    constexpr int VPT = PF * PACKS;
    constexpr int BLOCK = VPT * 32;
    constexpr int SSTEP = GS / VPT;
    constexpr int INW = IN * 4 / PF;
    constexpr int ING = IN / GS;
    constexpr int NP = LR * TOPK;
    typedef float U;

    const uint3 tid = threadgroup_position_in_grid;
    const int simd_gid = int(simdgroup_index_in_threadgroup);
    const int simd_lid = int(thread_index_in_simdgroup);
    const int tile = int(tid.y) / NP;
    const int p = int(tid.y) % NP;
    const uint e = idx[p];
    const int xr = XPER == 1 ? p / TOPK : p;
    const int out_row = tile * 8 + simd_gid * 4;

    const device uint8_t* ws = (const device uint8_t*)w
        + (size_t(e) * OUT + out_row) * INW + simd_lid * PACKS * 4;
    const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * ING + simd_lid / SSTEP;
    const device T* xp = x + size_t(xr) * IN + simd_lid * VPT;
    device T* yp = y + size_t(p) * OUT + out_row;

    thread U x_thread[VPT];
    thread U result[4] = {0};

    int k = 0;
    const int kend = FAST ? IN : IN - BLOCK;
    for (; k < kend; k += BLOCK) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < 4; row++) {
        auto wl = (const device uint8_t*)(ws + row * INW);
        const device auto* sl = sc + row * ING;
        U s = et_dequantize_scale<U, GS>(sl[0]);
        result[row] += et_qdot_dev<U, VPT, BITS>(wl, x_thread, s);
      }
      ws += BLOCK * 4 / PF;
      sc += BLOCK / GS;
      xp += BLOCK;
    }
    if (!FAST) {
      const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
      if (remaining > 0) {
        for (int i = 0; i < remaining; i++) {
          x_thread[i] = xp[i];
        }
        for (int i = remaining; i < VPT; i++) {
          x_thread[i] = 0;
        }
        for (int row = 0; row < 4; row++) {
          auto wl = (const device uint8_t*)(ws + row * INW);
          const device auto* sl = sc + row * ING;
          U s = et_dequantize_scale<U, GS>(sl[0]);
          result[row] += et_qdot_safe_dev<U, VPT, BITS>(wl, x_thread, s, remaining);
        }
      }
    }
    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        yp[row] = static_cast<T>(result[row]);
      }
    }
