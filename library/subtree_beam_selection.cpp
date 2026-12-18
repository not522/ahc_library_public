// BEGIN shared SubtreeBeamSelection
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ahc {
namespace detail {
// ids are candidate ranks in DFS order; gaps are distances up to the
// common ancestor of consecutive leaves. The first gap is the root depth.
class SubtreeDP {
  struct Node {
    int height, leaves, first, rank;
    std::int64_t edges; // Includes the incoming edge once merged.
    bool protected_leaf;
    double loss;
  };
  std::vector<Node> nodes;
  std::vector<int> stack, separators, prefix;
  std::vector<double> table;

public:
  template <class Score>
  void solve(const std::vector<int> &ids, const std::vector<unsigned> &gaps,
             int depth, int keep, double penalty, Score score,
             std::vector<unsigned char> &removed) {
    if (ids.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max() / 2))
      throw std::length_error("subtree beam candidate pool too large");
    const int count = ids.size(), budget = count - keep, stride = budget + 1;
    const double center = score(keep - 1);
    nodes.clear();
    stack.clear();
    separators.clear();
    auto merge = [&]() {
      int h = separators.back();
      separators.pop_back();
      int r = stack.back();
      stack.pop_back();
      int l = stack.back();
      auto &a = nodes[l], &b = nodes[r];
      a.edges += h - a.height;
      b.edges += h - b.height;
      nodes.push_back({h, a.leaves + b.leaves, a.first, -1, a.edges + b.edges,
                       a.protected_leaf || b.protected_leaf, a.loss + b.loss});
      stack.back() = int(nodes.size()) - 1;
    };
    for (int i = 0; i < count; ++i) {
      if (i) {
        int h = gaps[i];
        while (!separators.empty() && separators.back() <= h)
          merge();
        separators.push_back(h);
      }
      int rank = ids[i], id = nodes.size();
      // Exchanging this leaf for any outsider can add at most depth edges.
      bool protect = rank == 0 || score(rank) - center > penalty * depth;
      nodes.push_back({0, 1, id, rank, 0, protect, score(rank) - center});
      stack.push_back(id);
    }
    while (!separators.empty())
      merge();
    nodes.back().edges += depth - nodes.back().height;
    // Each removable subtree is a postorder interval [first,i]. Its gain
    // includes every edge in that subtree and its compressed incoming edge.
    // Disjoint intervals can both be deleted. Taking the whole parent earns
    // all the savings even when its children alone would be poor deletions.
    prefix.resize(nodes.size() + 1);
    prefix[0] = 0;
    for (size_t i = 0; i < nodes.size(); ++i)
      prefix[i + 1] =
          prefix[i] + (!nodes[i].protected_leaf && nodes[i].leaves <= budget);
    size_t cells = size_t(prefix.back() + 1) * stride;
    table.resize(cells);

    std::fill_n(table.begin(), stride,
                -std::numeric_limits<double>::infinity());
    table[0] = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto &n = nodes[i];
      if (prefix[i] == prefix[i + 1])
        continue;
      size_t row = size_t(prefix[i + 1]) * stride,
             before = size_t(prefix[n.first]) * stride;
      const double gain = penalty * n.edges - n.loss;
      double *out = table.data() + row;
      const double *prev = out - stride;
      const double *subtree = table.data() + before;
      std::copy_n(prev, n.leaves, out);
      for (int k = n.leaves; k <= budget; ++k)
        out[k] = std::max(prev[k], subtree[k - n.leaves] + gain);
    }
    removed.assign(count, 0);
    int k = budget;
    for (int i = int(nodes.size()) - 1; i >= 0 && k;) {
      const auto &n = nodes[i];
      if (prefix[i + 1] != prefix[i] &&
          table[size_t(prefix[i + 1]) * stride + k] >
              table[size_t(prefix[i]) * stride + k]) {
        for (int j = n.first; j <= i; ++j)
          if (nodes[j].rank >= 0)
            removed[nodes[j].rank] = 1;
        k -= n.leaves;
        i = n.first - 1;
      } else
        --i;
    }
    assert(!k && !removed[0]);
  }
};

} // namespace detail
// One instance tracks the DFS frontier of one TreeBeam. Numeric scores must
// be finite. The ordinary comparator defines the orientation of the utility.
class SubtreeBeamSelection {
  detail::SubtreeDP dp_;
  std::vector<std::size_t> order_{0}, next_order_, head_, sibling_;
  std::vector<unsigned> gap_{0}, next_gap_, candidate_gap_;
  std::vector<int> ids_;
  std::vector<unsigned char> removed_;
  double weight_;
  std::size_t divisor_;
  static constexpr auto none = std::numeric_limits<std::size_t>::max();

  // Traverse children in DFS order, carrying the largest gap over skipped
  // parents.
  template <class Index>
  void children(const std::vector<std::size_t> &head,
                const std::vector<std::size_t> &sibling,
                std::vector<Index> &order, std::vector<unsigned> &gaps) const {
    order.clear();
    gaps.clear();
    unsigned across = 0;
    for (std::size_t j = 0; j < order_.size(); ++j) {
      across = std::max(across, gap_[j]);
      for (auto i = head[order_[j]]; i != none; i = sibling[i]) {
        order.push_back(static_cast<Index>(i));
        gaps.push_back(across + 1);
        across = 0;
      }
    }
  }

public:
  explicit SubtreeBeamSelection(double weight = 1, std::size_t divisor = 8)
      : weight_(weight), divisor_(divisor) {
    if (!(std::isfinite(weight) && weight >= 0) || !divisor)
      throw std::invalid_argument("invalid subtree beam parameters");
  }

  template <class Candidates, class Precedes, class Compare>
  void select(Candidates &c, std::size_t keep, Precedes precedes, Compare) {
    using Score = decltype(c.front().score);
    constexpr bool maximize = std::is_same_v<Compare, std::greater<Score>> ||
                              std::is_same_v<Compare, std::greater<>>;
    static_assert(maximize || std::is_same_v<Compare, std::less<Score>> ||
                  std::is_same_v<Compare, std::less<>>);
    const auto extra =
        std::min(c.size() - keep, std::max<std::size_t>(1, keep / divisor_));
    const auto pool = keep + extra;
    auto end = c.begin() + pool;
    if (end != c.end())
      std::nth_element(c.begin(), end, c.end(), precedes);
    std::sort(c.begin(), end, precedes);
    if (!extra || !keep || weight_ == 0)
      return;

    head_.assign(order_.size(), none);
    sibling_.resize(pool);
    for (std::size_t i = pool; i-- > 0;) {
      auto parent = c[i].parent;
      sibling_[i] = head_[parent];
      head_[parent] = i;
    }
    children(head_, sibling_, ids_, candidate_gap_);
    auto utility = [&](int i) {
      const double value = static_cast<double>(c[i].score);
      return maximize ? value : -value;
    };
    dp_.solve(ids_, candidate_gap_, candidate_gap_.front(), keep,
              weight_ * std::abs(utility(keep - 1)), utility, removed_);
    std::size_t out = 0;
    for (std::size_t i = 0; i < pool; ++i)
      if (!removed_[i]) {
        if (out != i)
          c[out] = std::move(c[i]);
        ++out;
      }
  }

  void advance(const std::vector<std::size_t> &head,
               const std::vector<std::size_t> &sibling) {
    children(head, sibling, next_order_, next_gap_);
    order_.swap(next_order_);
    gap_.swap(next_gap_);
  }
};
} // namespace ahc
// END shared SubtreeBeamSelection
