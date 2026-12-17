// Decode a selected pair of E4M3 expert matrices without expanding them.
    using Projection = MIExpertGemv<IN, OUT, TOPK, TM, true, true, DIRECT, VECTORIZED>;
    const uint slot = thread_position_in_grid.z;
    Projection::run(x, gate, gate_scales, up, up_scales, act, ids, gate_shape[0],
                    slot, thread_position_in_grid.y * TM, thread_index_in_simdgroup);
