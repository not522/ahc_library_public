// BEGIN shared RomuDuoJr
#include <cassert>
#include <cstdint>

// RomuDuoJr seeded by two successive SplitMix64 outputs.
class RomuDuoJr {
public:
  using result_type = std::uint64_t;

  explicit constexpr RomuDuoJr(result_type seed = 522)
      : x_(mix(seed + stride)), y_(mix(seed + 2 * stride)) {}
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return UINT64_MAX; }

  constexpr result_type operator()() {
    const auto value = x_;
    const auto delta = y_ - value;
    x_ = 15241094284759029579ULL * y_;
    y_ = (delta << 27) | (delta >> 37);
    return value;
  }

  // Multiply-high on the low 32 bits; no rejection.
  constexpr std::uint32_t index(std::uint32_t bound) {
    assert(bound != 0);
    return scale32(static_cast<std::uint32_t>((*this)()), bound);
  }
  constexpr double uniform01() {
    return static_cast<double>((*this)() >> 11) * 0x1p-53;
  }

protected:
  static constexpr std::uint32_t scale32(std::uint32_t x, std::uint32_t bound) {
    return static_cast<std::uint32_t>((result_type{x} * bound) >> 32);
  }

private:
  static constexpr result_type stride = 0x9e3779b97f4a7c15ULL;
  static constexpr result_type mix(result_type z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  result_type x_, y_;
};
// END shared RomuDuoJr
