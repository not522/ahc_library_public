// BEGIN shared TreeBeam
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
// Layered beam search over reversible moves. Compare ranks better scores first.
template <class Move, class Score, class Compare = std::less<Score>,
          class Selection = std::nullptr_t>
class TreeBeam {
  using Key = std::uint64_t;
  // Opening and return events carry the same move.
  struct Event {
    Move move;
    std::size_t rank; // frontier rank on a leaf, none on an internal edge
    bool returning;
  };
  struct Candidate {
    Move move;
    Score score;
    std::size_t parent, order;
  };
  static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  std::size_t width_, leaves_;
  Compare better_;
  [[no_unique_address]] Selection selection_;
  std::vector<Event> tour_;
  std::optional<Score> best_;

public:
  explicit TreeBeam(std::size_t width, Compare better = Compare{},
                    Selection selection = Selection{})
      : width_(width), leaves_(width ? 1 : 0), better_(std::move(better)),
        selection_(std::move(selection)) {}

  std::size_t size() const { return leaves_; }
  const std::optional<Score> &best_score() const { return best_; }

  // emit(move, score[, key]) keeps the best child per key in this layer.
  template <class Apply, class Undo, class Expand>
  bool step(Apply apply, Undo undo, Expand expand) {
    if (!leaves_)
      return false;
    auto precedes = [&](const Candidate &a, const Candidate &b) {
      if (better_(a.score, b.score))
        return true;
      if (better_(b.score, a.score))
        return false;
      return std::tie(a.parent, a.order) < std::tie(b.parent, b.order);
    };

    std::vector<Candidate> candidates;
    std::unordered_map<Key, std::size_t> seen;
    auto visit = [&](std::size_t parent) {
      std::size_t order = 0;
      expand([&](Move move, Score score, std::optional<Key> key = {}) {
        Candidate child{std::move(move), std::move(score), parent, order++};
        auto id = candidates.size();
        if (key)
          id = seen.try_emplace(*key, id).first->second;
        if (id == candidates.size())
          candidates.push_back(std::move(child));
        else if (precedes(child, candidates[id]))
          candidates[id] = std::move(child);
      });
    };
    if (tour_.empty())
      visit(0);
    for (const auto &event : tour_) {
      if (event.returning)
        undo(event.move);
      else {
        apply(event.move);
        if (event.rank != none)
          visit(event.rank);
      }
    }
    const auto keep = std::min(width_, candidates.size());
    if constexpr (!std::is_same_v<Selection, std::nullptr_t>)
      selection_.select(candidates, keep, precedes, better_);
    else
      std::partial_sort(candidates.begin(), candidates.begin() + keep,
                        candidates.end(), precedes);
    if (!keep) {
      tour_.clear();
      best_.reset();
      leaves_ = 0;
      return false;
    }
    best_ = candidates.front().score;
    rebuild(candidates, keep);
    leaves_ = keep;
    return true;
  }

  std::vector<Move> best_path() const {
    std::vector<Move> path;
    for (const auto &event : tour_) {
      if (event.returning)
        path.pop_back();
      else {
        path.push_back(event.move);
        if (event.rank == 0)
          break;
      }
    }
    return path;
  }

private:
  void rebuild(const std::vector<Candidate> &candidates, std::size_t keep) {
    std::vector<std::size_t> head(leaves_, none), sibling(keep);
    for (std::size_t rank = keep; rank-- > 0;)
      sibling[rank] = std::exchange(head[candidates[rank].parent], rank);
    if constexpr (!std::is_same_v<Selection, std::nullptr_t>)
      selection_.advance(head, sibling);
    std::vector<Event> next;
    auto append_children = [&](std::size_t parent) {
      for (auto i = head[parent]; i != none; i = sibling[i]) {
        next.push_back({candidates[i].move, i, false});
        next.push_back({candidates[i].move, none, true});
      }
    };
    if (tour_.empty())
      append_children(0);
    for (const auto &event : tour_) {
      if (!event.returning) {
        next.push_back({event.move, none, false});
        if (event.rank != none)
          append_children(event.rank);
      } else if (next.back().returning) {
        next.push_back(event);
      } else {
        // No child survived: the opening move is still last.
        next.pop_back();
      }
    }
    tour_.swap(next);
  }
};
// END shared TreeBeam
