
            uint i = thread_position_in_grid.x;
            if (i < N) {
                float x = float(gate[i]);
                T activated = T(x / (1.0f + metal::exp(-x)));
                out[i] = T(float(activated) * float(up[i]));
            }
        