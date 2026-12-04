static inline bool et_argmax_better(float v, uint i, float bv, uint bi) {
  if (metal::isnan(bv)) return metal::isnan(v) && i < bi;
  if (metal::isnan(v)) return true;
  return v > bv || (v == bv && i < bi);
}

static inline float et_gumbel(uint seed_lo, uint seed_hi, uint pos, uint token) {
  ulong x = (ulong(seed_hi) << 32) | ulong(seed_lo);
  x ^= ulong(pos) * 0x9E3779B97F4A7C15ULL;
  x ^= ulong(token) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= x >> 31;
  const float u = (float((x >> 40) & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
  return -metal::precise::log(-metal::precise::log(u));
}
