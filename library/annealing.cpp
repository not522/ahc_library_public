// BEGIN shared Annealing
#include <cassert>
#include <cmath>

// Geometric cooling. Minimize cost. Accept if the new cost is <= threshold.
class Annealing {
  double start, finish, log_start, log_finish, temp;

public:
  Annealing(double start_temp, double end_temp)
      : start(start_temp), finish(end_temp), temp(start_temp) {
    assert(start > 0 && finish > 0);
    log_start = std::log(start);
    log_finish = std::log(finish);
  }
  void update(double progress) {
    if (progress <= 0)
      temp = start;
    else if (progress >= 1)
      temp = finish;
    else
      temp = std::exp((1 - progress) * log_start + progress * log_finish);
  }
  double temperature() const { return temp; }
  template <class RNG> double threshold(double current, RNG &rng) const {
    // Map [0, 1) to (0, 1] so log never sees zero.
    return current - temp * std::log(1.0 - rng.uniform01());
  }
};
// END shared Annealing
