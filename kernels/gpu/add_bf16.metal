// Baseline arm for the paired bench. Elementwise BF16 add, one thread per
// element. Not a promoted kernel.
    const uint i = thread_position_in_grid.x;
    if (i < N) {
        out[i] = static_cast<T>(float(a[i]) + float(b[i]));
    }
