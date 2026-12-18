#pragma once
// BEGIN shared Hungarian
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

// Assign each row to a distinct column. Use a cost accessor for submatrices.
template <class Wide, class Edge>
std::pair<Wide, std::vector<int>> hungarian_assignment(int n, int m,
                                                       Edge cost) {
  if (n > m)
    return {};
  std::vector<Wide> u(n + 1), v(m + 1);
  std::vector<int> match(m + 1);
  for (int row = 1; row <= n; ++row) {
    match[0] = row;
    int j = 0;
    std::vector<bool> used(m + 1);
    std::vector<int> parent(m + 1, -1);
    std::vector<Wide> slack(m + 1);
    do {
      used[j] = true;
      int i = match[j], next = -1;
      for (int c = 1; c <= m; ++c) {
        if (used[c])
          continue;
        auto edge = cost(i - 1, c - 1);
        if (edge != std::numeric_limits<decltype(edge)>::max()) {
          Wide value = Wide(edge) - u[i] - v[c];
          if (parent[c] < 0 || value < slack[c]) {
            parent[c] = j;
            slack[c] = value;
          }
        }
        if (parent[c] >= 0 && (next < 0 || slack[c] < slack[next]))
          next = c;
      }
      if (next < 0)
        return {};
      Wide delta = slack[next];
      for (int c = 0; c <= m; ++c) {
        if (used[c]) {
          u[match[c]] += delta;
          v[c] -= delta;
        } else if (parent[c] >= 0)
          slack[c] -= delta;
      }
      j = next;
    } while (match[j]);
    // Augment along the shortest path to the free column.
    while (j) {
      int prev = parent[j];
      match[j] = match[prev];
      j = prev;
    }
  }
  std::vector<int> assignment(n);
  Wide total = 0;
  for (int c = 1; c <= m; ++c)
    if (match[c]) {
      assignment[match[c] - 1] = c - 1;
      total += cost(match[c] - 1, c - 1);
    }
  return {total, std::move(assignment)};
}

// O(n^2 m), n <= m. Use max() for forbidden edges. Total must fit T.
// Returns {minimum cost, column per row}, or {max(), {}} if infeasible.
template <class T>
std::pair<T, std::vector<int>>
hungarian(const std::vector<std::vector<T>> &cost) {
  int n = cost.size(), m = n ? cost[0].size() : 0;
  for (const auto &row : cost)
    if (row.size() != std::size_t(m))
      throw std::invalid_argument("ragged cost matrix");
  using Wide = std::conditional_t<std::is_floating_point_v<T>, T, __int128_t>;
  auto [total, assignment] = hungarian_assignment<Wide>(
      n, m, [&](int i, int j) { return cost[i][j]; });
  if (n && assignment.empty())
    return {std::numeric_limits<T>::max(), {}};
  return {T(total), std::move(assignment)};
}
// END shared Hungarian
