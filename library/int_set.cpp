// BEGIN shared IntSet
#include <vector>

// Keys in [0, n). Erasing an element changes iteration order.
class IntSet {
  std::vector<int> pos, keys;

public:
  explicit IntSet(int n) : pos(n, -1) { keys.reserve(n); }
  int size() const { return keys.size(); }
  bool empty() const { return keys.empty(); }
  bool contains(int x) const { return pos[x] != -1; }
  int operator[](int i) const { return keys[i]; }
  auto begin() const { return keys.begin(); }
  auto end() const { return keys.end(); }

  bool insert(int x) {
    if (contains(x))
      return false;
    pos[x] = size();
    keys.push_back(x);
    return true;
  }
  bool erase(int x) {
    if (!contains(x))
      return false;
    int i = pos[x];
    keys[i] = keys.back();
    pos[keys[i]] = i;
    keys.pop_back();
    pos[x] = -1;
    return true;
  }
  void clear() {
    for (int x : keys)
      pos[x] = -1;
    keys.clear();
  }
};
// END shared IntSet
