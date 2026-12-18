#include "hungarian.cpp"

// BEGIN shared KBestAssignment
#include <algorithm>
#include <limits>
#include <optional>
#include <queue>
#include <type_traits>
#include <utility>
#include <vector>

// Murty partitions the remaining injections by the first row differing from
// the currently best matching. Forbidden edges use INF. Finite total costs
// must fit Cost, and all rows must have the same number of columns.
template <class Cost> class BasicKBestAssignment {
public:
  static constexpr Cost INF = std::numeric_limits<Cost>::max();
  using Result = std::pair<Cost, std::vector<int>>;

private:
  using Wide =
      std::conditional_t<std::is_integral_v<Cost>, __int128_t, long double>;
  struct Node {
    std::vector<int> prefix, banned;
    Result best;
    bool operator<(const Node &other) const {
      return best.first > other.best.first;
    }
  };
  std::vector<std::vector<Cost>> costs;
  std::priority_queue<Node> heap;
  std::optional<Node> last;

  void enqueue(const std::vector<int> &prefix, const std::vector<int> &banned) {
    int n = costs.size(), m = n ? costs.front().size() : 0,
        begin = prefix.size();
    if (n > m)
      return;
    std::vector<bool> fixed(m), excluded(m);
    for (int c : prefix)
      fixed[c] = true;
    for (int c : banned)
      excluded[c] = true;
    std::vector<int> cols;
    for (int c = 0; c < m; ++c)
      if (!fixed[c])
        cols.push_back(c);
    auto suffix =
        hungarian_assignment<Wide>(n - begin, cols.size(), [&](int i, int j) {
          int c = cols[j];
          return i == 0 && excluded[c] ? INF : costs[begin + i][c];
        }).second;
    if (int(suffix.size()) != n - begin)
      return;
    auto assignment = prefix;
    for (int j : suffix)
      assignment.push_back(cols[j]);
    Wide total = 0;
    for (int i = 0; i < n; ++i)
      total += costs[i][assignment[i]];
    heap.push({prefix, banned, {Cost(total), std::move(assignment)}});
  }

public:
  explicit BasicKBestAssignment(std::vector<std::vector<Cost>> matrix)
      : costs(std::move(matrix)) {
    if (costs.empty() ||
        std::all_of(costs.begin(), costs.end(), [&](const auto &r) {
          return r.size() == costs.front().size();
        }))
      enqueue({}, {});
  }
  std::optional<Result> next() {
    if (last) {
      auto prefix = last->prefix, banned = last->banned;
      for (int i = prefix.size(); i < int(costs.size()); ++i) {
        int chosen = last->best.second[i];
        banned.push_back(chosen);
        enqueue(prefix, banned);
        prefix.push_back(chosen);
        banned.clear();
      }
      last.reset();
    }
    if (heap.empty())
      return std::nullopt;
    last = heap.top();
    heap.pop();
    return last->best;
  }
};
using KBestAssignment = BasicKBestAssignment<long long>;
// END shared KBestAssignment
