// BEGIN shared Timer
#include <algorithm>
#include <cassert>
#include <chrono>

class Timer {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start = Clock::now();
  double limit, fraction = 0;
  int interval, left = 0;

public:
  // interval counts calls to expired() and progress() together.
  explicit Timer(double limit_ms, int interval = 1)
      : limit(limit_ms), interval(interval) {
    assert(limit_ms > 0 && interval > 0);
  }
  double elapsed_ms() const {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
  }
  double progress() {
    if (left == 0) {
      fraction = std::min(1.0, elapsed_ms() / limit);
      left = interval;
    }
    --left;
    return fraction;
  }
  bool expired() { return progress() >= 1; }
};
// END shared Timer
