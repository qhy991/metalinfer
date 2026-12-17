// Interleaved affine Q4 gate/up with unscaled capped SwiGLU.
    using Tile = MIMoeTile<bfloat, 4, 64, IN, OUT, TOPK, 1, FAST, DIRECT, true, true, false>;
    auto affine = mi_affine_q4(scales, biases);
    Tile::run(w, affine, x, plan, act, w_shape[0], thread_position_in_grid.y,
              thread_index_in_simdgroup, nullptr, 1.0f, gcap[0], ucap[0]);
