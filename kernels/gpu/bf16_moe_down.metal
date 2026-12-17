// One activation vector per selected expert. Preserve the original route order.
    using Projection = MIExpertGemv<IN, OUT, TOPK, TM, false, false, DIRECT>;
    const uint slot = thread_position_in_grid.z;
    Projection::run(act, down, nullptr, down, nullptr, y, ids, down_shape[0],
                    slot, thread_position_in_grid.y * TM, thread_index_in_simdgroup);
