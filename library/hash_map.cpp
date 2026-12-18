// BEGIN shared HashMap
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

// Linear probing with 64-bit keys. Growth and erase can invalidate pointers.
template <class T> class HashMap {
  using Key = std::uint64_t;
  struct Slot {
    Key key = 0;
    std::optional<T> value;
  };
  std::vector<Slot> table;
  std::size_t count = 0;

  std::size_t mask() const { return table.size() - 1; }
  std::size_t home(Key x) const {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (x ^ (x >> 31)) & mask();
  }
  std::size_t locate(Key key) const {
    auto i = home(key);
    while (table[i].value && table[i].key != key)
      i = (i + 1) & mask();
    return i;
  }

public:
  explicit HashMap(std::size_t expected = 0) {
    if (expected > table.max_size() / 2)
      throw std::length_error("HashMap too large");
    std::size_t n = 8;
    while (n / 2 < expected)
      n *= 2;
    table.resize(n);
  }
  std::size_t size() const { return count; }
  bool contains(Key key) const { return table[locate(key)].value.has_value(); }
  T *find(Key key) {
    auto &v = table[locate(key)].value;
    return v ? &*v : nullptr;
  }
  T &operator[](Key key) {
    auto i = locate(key);
    if (table[i].value)
      return *table[i].value;
    if (count == table.size() / 2) {
      std::vector<Slot> old(table.size() * 2);
      old.swap(table);
      for (auto &s : old)
        if (s.value)
          table[locate(s.key)] = std::move(s);
      i = locate(key);
    }
    table[i].key = key;
    table[i].value.emplace();
    ++count;
    return *table[i].value;
  }
  bool erase(Key key) {
    auto hole = locate(key);
    if (!table[hole].value)
      return false;
    // Move a key back only if its probe sequence crosses the hole.
    for (auto i = (hole + 1) & mask(); table[i].value; i = (i + 1) & mask()) {
      auto h = home(table[i].key);
      if (((hole - h) & mask()) < ((i - h) & mask())) {
        table[hole] = std::move(table[i]);
        hole = i;
      }
    }
    table[hole].value.reset();
    --count;
    return true;
  }
  void clear() {
    for (auto &s : table)
      s.value.reset();
    count = 0;
  }
};
// END shared HashMap
