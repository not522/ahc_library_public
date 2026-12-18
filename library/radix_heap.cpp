// BEGIN shared RadixHeap
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// Monotone min-heap. Every new key must be >= the last popped key.
template <class T> class RadixHeap {
  using Key = std::uint64_t;
  using Entry = std::pair<Key, T>;
  std::vector<Entry> buckets[65];
  Key last = 0;
  std::size_t count = 0;

  auto &bucket(Key key) { return buckets[std::bit_width(key ^ last)]; }

public:
  bool empty() const { return count == 0; }
  std::size_t size() const { return count; }
  void clear() {
    for (auto &b : buckets)
      b.clear();
    last = 0;
    count = 0;
  }
  void push(Key key, T value) {
    assert(key >= last);
    bucket(key).emplace_back(key, std::move(value));
    ++count;
  }
  Entry pop() {
    assert(!empty());
    if (buckets[0].empty()) {
      int i = 1;
      while (buckets[i].empty())
        ++i;
      auto &b = buckets[i];
      last = b.front().first;
      for (const auto &e : b)
        last = std::min(last, e.first);
      // All keys in b now differ from last only in lower bits.
      for (auto &e : b)
        bucket(e.first).push_back(std::move(e));
      b.clear();
    }
    Entry result = std::move(buckets[0].back());
    buckets[0].pop_back();
    --count;
    return result;
  }
};
// END shared RadixHeap
