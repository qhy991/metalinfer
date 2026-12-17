// Compute gate and up from separate BF16 banks, then apply SwiGLU.
    using Projection = MIExpertGemv<IN, OUT, TOPK, TM, true, false, DIRECT>;
    const uint slot = thread_position_in_grid.z;
    Projection::run(x, gate, nullptr, up, nullptr, act, ids, gate_shape[0],
                    slot, thread_position_in_grid.y * TM, thread_index_in_simdgroup);
