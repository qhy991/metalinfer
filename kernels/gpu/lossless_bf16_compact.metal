// Inclusive ranks increase exactly once per raw group. Only those
// groups touch the original weights. All others keep their exponent base.
    const uint group = thread_position_in_grid.x;
    uint base = bases[group];
    if (base == 256u) {
        const uint slot = ranks[group] - 1;
        const uint j = SWIGLU ? mi_bf16_source_group<G>(group) : group;
        const device bfloat* source = SWIGLU && ((group / G) & 1) ? up : weight;
        const device ushort4* src = (const device ushort4*)(source + j * 128);
        device ushort4* dst = (device ushort4*)(overflow + slot * 128);
        for (uint i = 0; i < 32; ++i) dst[i] = src[i];
        base += slot;
    }
    descriptors[group] = base;
