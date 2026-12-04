    const uint j = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    if (j >= I) {
        return;
    }
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    const device T* yr = y + size_t(p) * (2 * I);
    float g;
    float u;
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        const T sb = static_cast<T>(s13);
        const T yg = yr[2 * j] * sb;
        const T yu = yr[2 * j + 1] * sb;
        g = static_cast<float>(yg);
        u = static_cast<float>(yu);
    } else {
        g = static_cast<float>(yr[2 * j]);
        u = static_cast<float>(yr[2 * j + 1]);
    }
    const float a0 = g / gc;
    const float a1 = metal::precise::tanh(a0);
    const float a2 = a1 * gc;
    const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const float sg = (g < 0) ? sy : 1 - sy;
    const float a3 = a2 * sg;
    const float b0 = u / uc;
    const float b1 = metal::precise::tanh(b0);
    const float b2 = b1 * uc;
    const float o = a3 * b2;
    act[size_t(p) * I + j] = static_cast<T>(o);
