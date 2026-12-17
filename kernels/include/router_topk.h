// One candidate per SIMD lane, then stable reduction across lanes.
// Every real score is finite. The unused tail is initialized to -INFINITY.
template<int NE>
static inline uint mi_router_pop(thread float* values, uint lane, thread float& best) {
    constexpr uint WIDTH = (NE + 31) / 32;
    float local = -INFINITY;
    uint index = NE;
    for (uint j = 0; j < WIDTH; ++j) {
        if (values[j] > local) {
            local = values[j];
            index = j * 32 + lane;
        }
    }
    best = simd_max(local);
    const uint winner = simd_min(local == best ? index : uint(NE));
    for (uint j = 0; j < WIDTH; ++j)
        if (j * 32 + lane == winner) values[j] = -INFINITY;
    return winner;
}
