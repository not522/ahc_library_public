// BEGIN shared RollbackDSU
#include <cassert>
#include <utility>
#include <vector>

// Union by size without path compression. Snapshots refer to the current
// history.
class RollbackDSU {
  std::vector<int> parent;
  std::vector<std::pair<int, int>> history;

public:
  explicit RollbackDSU(int n) : parent(n, -1) {}
  int leader(int x) const {
    while (parent[x] >= 0)
      x = parent[x];
    return x;
  }
  bool same(int x, int y) const { return leader(x) == leader(y); }
  int size(int x) const { return -parent[leader(x)]; }
  int snapshot() const { return history.size(); }
  bool merge(int x, int y) {
    x = leader(x);
    y = leader(y);
    if (x == y)
      return false;
    if (parent[x] > parent[y])
      std::swap(x, y);
    history.emplace_back(y, parent[y]);
    parent[x] += parent[y];
    parent[y] = x;
    return true;
  }
  void rollback(int mark) {
    assert(0 <= mark && mark <= snapshot());
    while (snapshot() > mark) {
      auto [y, old] = history.back();
      history.pop_back();
      parent[parent[y]] -= old;
      parent[y] = old;
    }
  }
};
// END shared RollbackDSU
