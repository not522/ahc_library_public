// BEGIN shared FastArray
#include <algorithm>
#include <cstdint>
#include <vector>

// Lazy reset. References to elements are valid only until clear().
template <class T> class FastArray {
  T initial;
  std::vector<T> values;
  std::vector<std::uint32_t> stamp;
  std::uint32_t epoch = 1;

public:
  explicit FastArray(int n, T value = T{})
      : initial(value), values(n), stamp(n) {}
  void clear() {
    if (++epoch == 0) {
      std::fill(stamp.begin(), stamp.end(), 0);
      epoch = 1;
    }
  }
  T get(int i) const { return stamp[i] == epoch ? values[i] : initial; }
  typename std::vector<T>::reference operator[](int i) {
    if (stamp[i] != epoch) {
      values[i] = initial;
      stamp[i] = epoch;
    }
    return values[i];
  }
};
// END shared FastArray
