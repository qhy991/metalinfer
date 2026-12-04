    const uint i = thread_position_in_grid.x;
    if (i >= uint(N)) return;
    out[i] = static_cast<T>(res[i] + static_cast<float>(m[i]));
