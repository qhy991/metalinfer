    const uint j = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint ii = thread_position_in_grid.z;
    if (j >= uint(H)) return;
    const int L = int(x_shape[2]);
    const size_t rows = size_t(x_shape[1]) * size_t(L);
    const int ri = int(r);
    const int bi = ri / L;
    const int li = ri - bi * L;
    const int ji = int(j);
    const int ib = int(ii);
    const int gb = ib * int(gates_strides[0]) + ri * int(gates_strides[1]);
    const int gc = int(gates_strides[2]);
    const float gain = metal::precise::tanh(gates[gb + ji * gc]);
    const float forget = metal::precise::tanh(gates[gb + (H + ji) * gc]);
    const float xv = x[ib * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2])
                       + ji * int(x_strides[3])];
    const float mv = msg[ib * int(msg_strides[0]) + bi * int(msg_strides[1])
                         + li * int(msg_strides[2]) + ji * int(msg_strides[3])];
    const float a = 1.0f - forget;
    const float b = a * xv;
    const float c = gain * mv;
    out[(size_t(ib) * rows + size_t(ri)) * H + j] = b + c;
