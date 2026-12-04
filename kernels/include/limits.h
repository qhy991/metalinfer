template <typename T>
struct Limits;

template <>
struct Limits<float> {
  static constexpr constant float finite_min = -FLT_MAX;
};

template <>
struct Limits<half> {
  static constexpr constant half finite_min = -HALF_MAX;
};
