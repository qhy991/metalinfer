// One BF16 input per selected pair, using the same route as the gate/up step.
    using Tile = MIMoeTile<bfloat, 4, 64, IN, OUT, TOPK, TOPK, FAST, DIRECT, true, false, false>;
    auto affine = mi_affine_q4(scales, biases);
    Tile::run(w, affine, act, plan, y, w_shape[0], thread_position_in_grid.y,
              thread_index_in_simdgroup, nullptr, 1.0f, 1.0f, 1.0f);
