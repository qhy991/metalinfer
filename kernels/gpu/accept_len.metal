    uint a = 0;
    while (a < K && target[a] == props[a]) {
      a += 1u;
    }
    out[0] = int(a);
