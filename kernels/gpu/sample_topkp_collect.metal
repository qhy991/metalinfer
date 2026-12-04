    const uint i = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (i >= N) return;
    const float gm = stats[r * 2u + 0u];
    const float v = x[size_t(r) * N + i];
    if (metal::isfinite(gm) && metal::isfinite(v) && v >= gm - params_f[1]) {
      uint slot = atomic_fetch_add_explicit(&counts[r], 1u, memory_order_relaxed);
      if (slot < CAP) {
        atomic_store_explicit(&c_ids[r * CAP + slot], i, memory_order_relaxed);
        atomic_store_explicit(&c_vals[r * CAP + slot], as_type<uint>(v), memory_order_relaxed);
      }
    }
