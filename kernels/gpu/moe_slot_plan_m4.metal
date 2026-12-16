    const uint e = thread_position_in_threadgroup.x;
    threadgroup uint cnt[128];
    threadgroup uint base_tg[128];
    threadgroup uint total_tg[1];
    uint pairs[NPMAX];
    uint m = 0;
    uint ns = 0;
    if (e < E) {
        for (uint p = 0; p < NP; ++p) {
            if (idx[p] == e && m < NPMAX) {
                pairs[m] = p;
                m += 1u;
            }
        }
        ns = (m + 3u) >> 2;
        cnt[e] = ns;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint off = 0;
        for (uint i = 0; i < E; ++i) {
            base_tg[i] = off;
            off += cnt[i];
        }
        total_tg[0] = off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < E) {
        const uint base = base_tg[e];
        for (uint s = 0; s < ns; ++s) {
            const uint slot = base + s;
            const uint off5 = slot * 5u;
            plan[off5 + 0u] = e;
            const uint pm0 = s * 4u;
            plan[off5 + 1u] = (pm0 + 0u < m) ? pairs[pm0 + 0u] : 0xFFFFFFFFu;
            plan[off5 + 2u] = (pm0 + 1u < m) ? pairs[pm0 + 1u] : 0xFFFFFFFFu;
            plan[off5 + 3u] = (pm0 + 2u < m) ? pairs[pm0 + 2u] : 0xFFFFFFFFu;
            plan[off5 + 4u] = (pm0 + 3u < m) ? pairs[pm0 + 3u] : 0xFFFFFFFFu;
        }
        const uint total = total_tg[0];
        for (uint s = total + e; s < SCAP; s += E) {
            const uint off5 = s * 5u;
            plan[off5 + 0u] = 0xFFFFFFFFu;
            plan[off5 + 1u] = 0xFFFFFFFFu;
            plan[off5 + 2u] = 0xFFFFFFFFu;
            plan[off5 + 3u] = 0xFFFFFFFFu;
            plan[off5 + 4u] = 0xFFFFFFFFu;
        }
    }
