#ifndef MI_SWIGLU_PAIRS
#define MI_SWIGLU_PAIRS 1
#endif
    const uint first = thread_position_in_grid.x * MI_SWIGLU_PAIRS;
    const uint p = thread_position_in_grid.y;
    if (first >= I) {
        return;
    }
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    const size_t base = size_t(p) * I + first;
    const device T* input = y + 2 * base;
    T multiplier = T(1);
    if (HAS_S) {
        multiplier = static_cast<T>(static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]));
    }
#if MI_SWIGLU_PAIRS == 4
    static_assert(I % 4 == 0 && sizeof(T) == 2, "four pairs require full 16-bit tiles");
    ushort4 output;
#endif
    for (uint pair = 0; pair < MI_SWIGLU_PAIRS; ++pair) {
        T gate = input[2 * pair];
        T up = input[2 * pair + 1];
        if (HAS_S) {
            gate = gate * multiplier;
            up = up * multiplier;
        }
        const float gate_f = static_cast<float>(gate);
        const float up_f = static_cast<float>(up);
        const float capped_gate = metal::precise::tanh(gate_f / gc) * gc;
        const float sigmoid = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate_f)));
        const float activated = capped_gate * (gate_f < 0 ? sigmoid : 1.0f - sigmoid);
        const float capped_up = metal::precise::tanh(up_f / uc) * uc;
        const T result = static_cast<T>(activated * capped_up);
#if MI_SWIGLU_PAIRS == 4
        output[pair] = as_type<ushort>(result);
#else
        act[base] = result;
#endif
    }
#if MI_SWIGLU_PAIRS == 4
    *reinterpret_cast<device ushort4*>(act + base) = output;
#endif
