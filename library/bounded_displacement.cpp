// BEGIN shared BoundedDisplacement
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ahc {
struct BoundedDisplacement {
  using Cost = std::int64_t;
  struct Result {
    Cost cost;
    std::vector<int> order;
  };
  struct Prefix {
    int first, span, mask;
    bool contains(int event) const {
      return event < first ||
             (event < first + span && ((mask >> (event - first)) & 1));
    }
  };
  // Minimize cost with |order[i] - i| <= radius. step(last, event, prefix)
  // returns nullopt for a forbidden move. -1 denotes the start of the path.
  // Cumulative costs must fit in Cost.
  template <class Step, class Finish>
  static std::optional<Result> solve(int n, int radius, Step step,
                                     Finish finish) {
    if (n < 0 || radius < 0 || radius > 5)
      throw std::invalid_argument("invalid length or radius (expected 0..5)");

    struct State {
      int mask, last;
      Cost cost;
      std::size_t parent;
    };
    radius = std::min(radius, std::max(0, n - 1));
    const int width = 2 * radius + 1;
    // Mark negative event IDs as used. Each layer occupies [begin, end).
    std::vector<State> dp{{(1 << radius) - 1, -1, 0, 0}};
    std::size_t begin = 0;
    // After sliding, the highest bit is always zero.
    std::vector<std::size_t> index((1 << (width - 1)) * width);

    for (int pos = 0; pos < n; ++pos) {
      const int first = pos - radius;
      const auto end = dp.size();
      for (auto j = begin; j < end; ++j) {
        const auto cur = dp[j];
        // Take the leftmost event now if it would otherwise expire.
        int limit = (cur.mask & 1) ? std::min(width, n - first) : 1;
        for (int i = 0; i < limit; ++i) {
          if (cur.mask & (1 << i))
            continue;
          int event = first + i;
          auto extra = step(cur.last, event, Prefix{first, width, cur.mask});
          if (!extra)
            continue;
          Cost cost = cur.cost + *extra;
          int mask = (cur.mask | (1 << i)) >> 1;
          auto &id = index[mask * width + i];
          // An older index means this state is new in the next layer.
          if (id < end) {
            id = dp.size();
            dp.push_back({mask, event, cost, j});
          } else if (cost < dp[id].cost) {
            dp[id] = {mask, event, cost, j};
          }
        }
      }
      if (dp.size() == end)
        return std::nullopt;
      begin = end;
    }

    auto best = begin;
    for (auto i = begin; i < dp.size(); ++i) {
      dp[i].cost += finish(dp[i].last);
      if (dp[i].cost < dp[best].cost)
        best = i;
    }
    Result result{dp[best].cost, std::vector<int>(n)};
    for (int pos = n - 1; pos >= 0; --pos) {
      result.order[pos] = dp[best].last;
      best = dp[best].parent;
    }
    return result;
  }
};
} // namespace ahc
// END shared BoundedDisplacement
