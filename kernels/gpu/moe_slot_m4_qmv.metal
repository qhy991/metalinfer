    constexpr int PACKS = FAST ? 2 : 1;
    constexpr int PF = 32 / BITS;
    constexpr int VPT = PF * PACKS;
    constexpr int BLOCK = VPT * 32;
    constexpr int SSTEP = GS / VPT;
    constexpr int INW = IN * 4 / PF;
    constexpr int ING = IN / GS;
    constexpr int TILES = OUT / 8;
    typedef float U;

    const uint3 tid = threadgroup_position_in_grid;
    const int simd_gid = int(simdgroup_index_in_threadgroup);
    const int simd_lid = int(thread_index_in_simdgroup);
    const int slot = int(tid.y) / TILES;
    const int tile = int(tid.y) % TILES;
    const uint off5 = uint(slot) * 5u;
    const uint e = plan[off5 + 0u];
    if (e == 0xFFFFFFFFu) {
      return;
    }
    const uint p0 = plan[off5 + 1u];
    const uint p1 = plan[off5 + 2u];
    const uint p2 = plan[off5 + 3u];
    const uint p3 = plan[off5 + 4u];
    const int out_row = tile * 8 + simd_gid * 2;

    const device uint8_t* ws = (const device uint8_t*)w
        + (size_t(e) * OUT + out_row) * INW + simd_lid * PACKS * 4;
    const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * ING + simd_lid / SSTEP;

    if (p1 == 0xFFFFFFFFu) {
      thread U result[1][2];
      result[0][0] = 0; result[0][1] = 0;
      const device T* xp0 = x + size_t(XPER == 1 ? (p0 / TOPK) : p0) * IN + simd_lid * VPT;
      int k = 0;
      constexpr bool ALIGNED = (IN % BLOCK == 0);
      const int kend = ALIGNED ? IN : (IN - BLOCK);
      for (; k < kend; k += BLOCK) {
        for (int row = 0; row < 2; row++) {
          auto wl = (const device uint8_t*)(ws + row * INW);
          const device auto* sl = sc + row * ING;
          U scale_v = (GS == 16) ? ET_E4M3[sl[0]] : et_dequantize_scale<U, GS>(sl[0]);
          if constexpr (BITS == 4) {
            const device uint32_t* w32 = (const device uint32_t*)wl;
            U wv[VPT];
            for (int i = 0; i < (VPT / 8); i++) {
              const uint32_t pk = w32[i];
              const float2 a01 = ET_E2M1B[pk & 255u];
              const float2 a23 = ET_E2M1B[(pk >> 8) & 255u];
              const float2 a45 = ET_E2M1B[(pk >> 16) & 255u];
              const float2 a67 = ET_E2M1B[pk >> 24];
              wv[8*i+0] = a01.x; wv[8*i+1] = a01.y; wv[8*i+2] = a23.x; wv[8*i+3] = a23.y;
              wv[8*i+4] = a45.x; wv[8*i+5] = a45.y; wv[8*i+6] = a67.x; wv[8*i+7] = a67.y;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp0;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[0][row] += scale_v * acc;
            }
          } else {
            U wv[VPT];
            for (int i = 0; i < VPT; i++) wv[i] = ET_E4M3[wl[i]];
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp0[i]) * wv[i];
              result[0][row] += scale_v * acc;
            }
          }
        }
        ws += BLOCK * 4 / PF;
        sc += BLOCK / GS;
        xp0 += BLOCK;
      }
      if constexpr (!ALIGNED) {
        const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
        if (remaining > 0) {
          for (int row = 0; row < 2; row++) {
            auto wl = (const device uint8_t*)(ws + row * INW);
            const device auto* sl = sc + row * ING;
            U scale_v = et_dequantize_scale<U, GS>(sl[0]);
            if constexpr (BITS == 4) {
              const device uint16_t* w16 = (const device uint16_t*)wl;
              U wv[VPT];
              for (int i = 0; i < (remaining / 4); i++) {
                const uint16_t pk = w16[i];
                const float2 a01 = ET_E2M1B[pk & 255u];
                const float2 a23 = ET_E2M1B[pk >> 8];
                wv[4*i+0] = a01.x; wv[4*i+1] = a01.y; wv[4*i+2] = a23.x; wv[4*i+3] = a23.y;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp0[4*i+0]) * wv[4*i+0] + U(xp0[4*i+1]) * wv[4*i+1] + U(xp0[4*i+2]) * wv[4*i+2] + U(xp0[4*i+3]) * wv[4*i+3]);
                }
                result[0][row] += scale_v * acc;
              }
            } else {
              U wv[VPT];
              for (int i = 0; i < remaining; i++) wv[i] = EtDequantize<8>{}(wl[i]);
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp0[i]) * wv[i];
                result[0][row] += scale_v * acc;
              }
            }
          }
        }
      }
      result[0][0] = simd_sum(result[0][0]);
      result[0][1] = simd_sum(result[0][1]);
      if (simd_lid == 0) {
        device T* yp0 = y + size_t(p0) * OUT + out_row;
        yp0[0] = static_cast<T>(result[0][0]);
        yp0[1] = static_cast<T>(result[0][1]);
      }
    } else if (p2 == 0xFFFFFFFFu) {
      thread U result[2][2];
      result[0][0] = 0; result[0][1] = 0;
      const device T* xp0 = x + size_t(XPER == 1 ? (p0 / TOPK) : p0) * IN + simd_lid * VPT;
      result[1][0] = 0; result[1][1] = 0;
      const device T* xp1 = x + size_t(XPER == 1 ? (p1 / TOPK) : p1) * IN + simd_lid * VPT;
      int k = 0;
      constexpr bool ALIGNED = (IN % BLOCK == 0);
      const int kend = ALIGNED ? IN : (IN - BLOCK);
      for (; k < kend; k += BLOCK) {
        for (int row = 0; row < 2; row++) {
          auto wl = (const device uint8_t*)(ws + row * INW);
          const device auto* sl = sc + row * ING;
          U scale_v = (GS == 16) ? ET_E4M3[sl[0]] : et_dequantize_scale<U, GS>(sl[0]);
          if constexpr (BITS == 4) {
            const device uint32_t* w32 = (const device uint32_t*)wl;
            U wv[VPT];
            for (int i = 0; i < (VPT / 8); i++) {
              const uint32_t pk = w32[i];
              const float2 a01 = ET_E2M1B[pk & 255u];
              const float2 a23 = ET_E2M1B[(pk >> 8) & 255u];
              const float2 a45 = ET_E2M1B[(pk >> 16) & 255u];
              const float2 a67 = ET_E2M1B[pk >> 24];
              wv[8*i+0] = a01.x; wv[8*i+1] = a01.y; wv[8*i+2] = a23.x; wv[8*i+3] = a23.y;
              wv[8*i+4] = a45.x; wv[8*i+5] = a45.y; wv[8*i+6] = a67.x; wv[8*i+7] = a67.y;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp0;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[0][row] += scale_v * acc;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp1;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[1][row] += scale_v * acc;
            }
          } else {
            U wv[VPT];
            for (int i = 0; i < VPT; i++) wv[i] = ET_E4M3[wl[i]];
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp0[i]) * wv[i];
              result[0][row] += scale_v * acc;
            }
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp1[i]) * wv[i];
              result[1][row] += scale_v * acc;
            }
          }
        }
        ws += BLOCK * 4 / PF;
        sc += BLOCK / GS;
        xp0 += BLOCK;
        xp1 += BLOCK;
      }
      if constexpr (!ALIGNED) {
        const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
        if (remaining > 0) {
          for (int row = 0; row < 2; row++) {
            auto wl = (const device uint8_t*)(ws + row * INW);
            const device auto* sl = sc + row * ING;
            U scale_v = et_dequantize_scale<U, GS>(sl[0]);
            if constexpr (BITS == 4) {
              const device uint16_t* w16 = (const device uint16_t*)wl;
              U wv[VPT];
              for (int i = 0; i < (remaining / 4); i++) {
                const uint16_t pk = w16[i];
                const float2 a01 = ET_E2M1B[pk & 255u];
                const float2 a23 = ET_E2M1B[pk >> 8];
                wv[4*i+0] = a01.x; wv[4*i+1] = a01.y; wv[4*i+2] = a23.x; wv[4*i+3] = a23.y;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp0[4*i+0]) * wv[4*i+0] + U(xp0[4*i+1]) * wv[4*i+1] + U(xp0[4*i+2]) * wv[4*i+2] + U(xp0[4*i+3]) * wv[4*i+3]);
                }
                result[0][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp1[4*i+0]) * wv[4*i+0] + U(xp1[4*i+1]) * wv[4*i+1] + U(xp1[4*i+2]) * wv[4*i+2] + U(xp1[4*i+3]) * wv[4*i+3]);
                }
                result[1][row] += scale_v * acc;
              }
            } else {
              U wv[VPT];
              for (int i = 0; i < remaining; i++) wv[i] = EtDequantize<8>{}(wl[i]);
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp0[i]) * wv[i];
                result[0][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp1[i]) * wv[i];
                result[1][row] += scale_v * acc;
              }
            }
          }
        }
      }
      result[0][0] = simd_sum(result[0][0]);
      result[0][1] = simd_sum(result[0][1]);
      result[1][0] = simd_sum(result[1][0]);
      result[1][1] = simd_sum(result[1][1]);
      if (simd_lid == 0) {
        device T* yp0 = y + size_t(p0) * OUT + out_row;
        yp0[0] = static_cast<T>(result[0][0]);
        yp0[1] = static_cast<T>(result[0][1]);
        device T* yp1 = y + size_t(p1) * OUT + out_row;
        yp1[0] = static_cast<T>(result[1][0]);
        yp1[1] = static_cast<T>(result[1][1]);
      }
    } else if (p3 == 0xFFFFFFFFu) {
      thread U result[3][2];
      result[0][0] = 0; result[0][1] = 0;
      const device T* xp0 = x + size_t(XPER == 1 ? (p0 / TOPK) : p0) * IN + simd_lid * VPT;
      result[1][0] = 0; result[1][1] = 0;
      const device T* xp1 = x + size_t(XPER == 1 ? (p1 / TOPK) : p1) * IN + simd_lid * VPT;
      result[2][0] = 0; result[2][1] = 0;
      const device T* xp2 = x + size_t(XPER == 1 ? (p2 / TOPK) : p2) * IN + simd_lid * VPT;
      int k = 0;
      constexpr bool ALIGNED = (IN % BLOCK == 0);
      const int kend = ALIGNED ? IN : (IN - BLOCK);
      for (; k < kend; k += BLOCK) {
        for (int row = 0; row < 2; row++) {
          auto wl = (const device uint8_t*)(ws + row * INW);
          const device auto* sl = sc + row * ING;
          U scale_v = (GS == 16) ? ET_E4M3[sl[0]] : et_dequantize_scale<U, GS>(sl[0]);
          if constexpr (BITS == 4) {
            const device uint32_t* w32 = (const device uint32_t*)wl;
            U wv[VPT];
            for (int i = 0; i < (VPT / 8); i++) {
              const uint32_t pk = w32[i];
              const float2 a01 = ET_E2M1B[pk & 255u];
              const float2 a23 = ET_E2M1B[(pk >> 8) & 255u];
              const float2 a45 = ET_E2M1B[(pk >> 16) & 255u];
              const float2 a67 = ET_E2M1B[pk >> 24];
              wv[8*i+0] = a01.x; wv[8*i+1] = a01.y; wv[8*i+2] = a23.x; wv[8*i+3] = a23.y;
              wv[8*i+4] = a45.x; wv[8*i+5] = a45.y; wv[8*i+6] = a67.x; wv[8*i+7] = a67.y;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp0;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[0][row] += scale_v * acc;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp1;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[1][row] += scale_v * acc;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp2;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[2][row] += scale_v * acc;
            }
          } else {
            U wv[VPT];
            for (int i = 0; i < VPT; i++) wv[i] = ET_E4M3[wl[i]];
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp0[i]) * wv[i];
              result[0][row] += scale_v * acc;
            }
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp1[i]) * wv[i];
              result[1][row] += scale_v * acc;
            }
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp2[i]) * wv[i];
              result[2][row] += scale_v * acc;
            }
          }
        }
        ws += BLOCK * 4 / PF;
        sc += BLOCK / GS;
        xp0 += BLOCK;
        xp1 += BLOCK;
        xp2 += BLOCK;
      }
      if constexpr (!ALIGNED) {
        const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
        if (remaining > 0) {
          for (int row = 0; row < 2; row++) {
            auto wl = (const device uint8_t*)(ws + row * INW);
            const device auto* sl = sc + row * ING;
            U scale_v = et_dequantize_scale<U, GS>(sl[0]);
            if constexpr (BITS == 4) {
              const device uint16_t* w16 = (const device uint16_t*)wl;
              U wv[VPT];
              for (int i = 0; i < (remaining / 4); i++) {
                const uint16_t pk = w16[i];
                const float2 a01 = ET_E2M1B[pk & 255u];
                const float2 a23 = ET_E2M1B[pk >> 8];
                wv[4*i+0] = a01.x; wv[4*i+1] = a01.y; wv[4*i+2] = a23.x; wv[4*i+3] = a23.y;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp0[4*i+0]) * wv[4*i+0] + U(xp0[4*i+1]) * wv[4*i+1] + U(xp0[4*i+2]) * wv[4*i+2] + U(xp0[4*i+3]) * wv[4*i+3]);
                }
                result[0][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp1[4*i+0]) * wv[4*i+0] + U(xp1[4*i+1]) * wv[4*i+1] + U(xp1[4*i+2]) * wv[4*i+2] + U(xp1[4*i+3]) * wv[4*i+3]);
                }
                result[1][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp2[4*i+0]) * wv[4*i+0] + U(xp2[4*i+1]) * wv[4*i+1] + U(xp2[4*i+2]) * wv[4*i+2] + U(xp2[4*i+3]) * wv[4*i+3]);
                }
                result[2][row] += scale_v * acc;
              }
            } else {
              U wv[VPT];
              for (int i = 0; i < remaining; i++) wv[i] = EtDequantize<8>{}(wl[i]);
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp0[i]) * wv[i];
                result[0][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp1[i]) * wv[i];
                result[1][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp2[i]) * wv[i];
                result[2][row] += scale_v * acc;
              }
            }
          }
        }
      }
      result[0][0] = simd_sum(result[0][0]);
      result[0][1] = simd_sum(result[0][1]);
      result[1][0] = simd_sum(result[1][0]);
      result[1][1] = simd_sum(result[1][1]);
      result[2][0] = simd_sum(result[2][0]);
      result[2][1] = simd_sum(result[2][1]);
      if (simd_lid == 0) {
        device T* yp0 = y + size_t(p0) * OUT + out_row;
        yp0[0] = static_cast<T>(result[0][0]);
        yp0[1] = static_cast<T>(result[0][1]);
        device T* yp1 = y + size_t(p1) * OUT + out_row;
        yp1[0] = static_cast<T>(result[1][0]);
        yp1[1] = static_cast<T>(result[1][1]);
        device T* yp2 = y + size_t(p2) * OUT + out_row;
        yp2[0] = static_cast<T>(result[2][0]);
        yp2[1] = static_cast<T>(result[2][1]);
      }
    } else {
      thread U result[4][2];
      result[0][0] = 0; result[0][1] = 0;
      const device T* xp0 = x + size_t(XPER == 1 ? (p0 / TOPK) : p0) * IN + simd_lid * VPT;
      result[1][0] = 0; result[1][1] = 0;
      const device T* xp1 = x + size_t(XPER == 1 ? (p1 / TOPK) : p1) * IN + simd_lid * VPT;
      result[2][0] = 0; result[2][1] = 0;
      const device T* xp2 = x + size_t(XPER == 1 ? (p2 / TOPK) : p2) * IN + simd_lid * VPT;
      result[3][0] = 0; result[3][1] = 0;
      const device T* xp3 = x + size_t(XPER == 1 ? (p3 / TOPK) : p3) * IN + simd_lid * VPT;
      int k = 0;
      constexpr bool ALIGNED = (IN % BLOCK == 0);
      const int kend = ALIGNED ? IN : (IN - BLOCK);
      for (; k < kend; k += BLOCK) {
        for (int row = 0; row < 2; row++) {
          auto wl = (const device uint8_t*)(ws + row * INW);
          const device auto* sl = sc + row * ING;
          U scale_v = (GS == 16) ? ET_E4M3[sl[0]] : et_dequantize_scale<U, GS>(sl[0]);
          if constexpr (BITS == 4) {
            const device uint32_t* w32 = (const device uint32_t*)wl;
            U wv[VPT];
            for (int i = 0; i < (VPT / 8); i++) {
              const uint32_t pk = w32[i];
              const float2 a01 = ET_E2M1B[pk & 255u];
              const float2 a23 = ET_E2M1B[(pk >> 8) & 255u];
              const float2 a45 = ET_E2M1B[(pk >> 16) & 255u];
              const float2 a67 = ET_E2M1B[pk >> 24];
              wv[8*i+0] = a01.x; wv[8*i+1] = a01.y; wv[8*i+2] = a23.x; wv[8*i+3] = a23.y;
              wv[8*i+4] = a45.x; wv[8*i+5] = a45.y; wv[8*i+6] = a67.x; wv[8*i+7] = a67.y;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp0;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[0][row] += scale_v * acc;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp1;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[1][row] += scale_v * acc;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp2;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[2][row] += scale_v * acc;
            }
            {
              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp3;
              U acc = 0;
              for (int i = 0; i < (VPT / 4); i++) {
                const vec<T, 4> xv = x4[i];
                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);
              }
              result[3][row] += scale_v * acc;
            }
          } else {
            U wv[VPT];
            for (int i = 0; i < VPT; i++) wv[i] = ET_E4M3[wl[i]];
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp0[i]) * wv[i];
              result[0][row] += scale_v * acc;
            }
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp1[i]) * wv[i];
              result[1][row] += scale_v * acc;
            }
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp2[i]) * wv[i];
              result[2][row] += scale_v * acc;
            }
            {
              U acc = 0;
              for (int i = 0; i < VPT; i++) acc += U(xp3[i]) * wv[i];
              result[3][row] += scale_v * acc;
            }
          }
        }
        ws += BLOCK * 4 / PF;
        sc += BLOCK / GS;
        xp0 += BLOCK;
        xp1 += BLOCK;
        xp2 += BLOCK;
        xp3 += BLOCK;
      }
      if constexpr (!ALIGNED) {
        const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
        if (remaining > 0) {
          for (int row = 0; row < 2; row++) {
            auto wl = (const device uint8_t*)(ws + row * INW);
            const device auto* sl = sc + row * ING;
            U scale_v = et_dequantize_scale<U, GS>(sl[0]);
            if constexpr (BITS == 4) {
              const device uint16_t* w16 = (const device uint16_t*)wl;
              U wv[VPT];
              for (int i = 0; i < (remaining / 4); i++) {
                const uint16_t pk = w16[i];
                const float2 a01 = ET_E2M1B[pk & 255u];
                const float2 a23 = ET_E2M1B[pk >> 8];
                wv[4*i+0] = a01.x; wv[4*i+1] = a01.y; wv[4*i+2] = a23.x; wv[4*i+3] = a23.y;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp0[4*i+0]) * wv[4*i+0] + U(xp0[4*i+1]) * wv[4*i+1] + U(xp0[4*i+2]) * wv[4*i+2] + U(xp0[4*i+3]) * wv[4*i+3]);
                }
                result[0][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp1[4*i+0]) * wv[4*i+0] + U(xp1[4*i+1]) * wv[4*i+1] + U(xp1[4*i+2]) * wv[4*i+2] + U(xp1[4*i+3]) * wv[4*i+3]);
                }
                result[1][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp2[4*i+0]) * wv[4*i+0] + U(xp2[4*i+1]) * wv[4*i+1] + U(xp2[4*i+2]) * wv[4*i+2] + U(xp2[4*i+3]) * wv[4*i+3]);
                }
                result[2][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < (remaining / 4); i++) {
                  acc += (U(xp3[4*i+0]) * wv[4*i+0] + U(xp3[4*i+1]) * wv[4*i+1] + U(xp3[4*i+2]) * wv[4*i+2] + U(xp3[4*i+3]) * wv[4*i+3]);
                }
                result[3][row] += scale_v * acc;
              }
            } else {
              U wv[VPT];
              for (int i = 0; i < remaining; i++) wv[i] = EtDequantize<8>{}(wl[i]);
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp0[i]) * wv[i];
                result[0][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp1[i]) * wv[i];
                result[1][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp2[i]) * wv[i];
                result[2][row] += scale_v * acc;
              }
              {
                U acc = 0;
                for (int i = 0; i < remaining; i++) acc += U(xp3[i]) * wv[i];
                result[3][row] += scale_v * acc;
              }
            }
          }
        }
      }
      result[0][0] = simd_sum(result[0][0]);
      result[0][1] = simd_sum(result[0][1]);
      result[1][0] = simd_sum(result[1][0]);
      result[1][1] = simd_sum(result[1][1]);
      result[2][0] = simd_sum(result[2][0]);
      result[2][1] = simd_sum(result[2][1]);
      result[3][0] = simd_sum(result[3][0]);
      result[3][1] = simd_sum(result[3][1]);
      if (simd_lid == 0) {
        device T* yp0 = y + size_t(p0) * OUT + out_row;
        yp0[0] = static_cast<T>(result[0][0]);
        yp0[1] = static_cast<T>(result[0][1]);
        device T* yp1 = y + size_t(p1) * OUT + out_row;
        yp1[0] = static_cast<T>(result[1][0]);
        yp1[1] = static_cast<T>(result[1][1]);
        device T* yp2 = y + size_t(p2) * OUT + out_row;
        yp2[0] = static_cast<T>(result[2][0]);
        yp2[1] = static_cast<T>(result[2][1]);
        device T* yp3 = y + size_t(p3) * OUT + out_row;
        yp3[0] = static_cast<T>(result[3][0]);
        yp3[1] = static_cast<T>(result[3][1]);
      }
    }
