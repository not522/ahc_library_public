class Bandit {
  vector<pair<int, double>> arms;
  int total = 0;
  double exploration;

public:
  Bandit(int n_arms, double exploration = 0.01)
      : arms(n_arms), exploration(exploration) {}

  int select() const {
    int chosen = 0;
    double best = -numeric_limits<double>::infinity();
    double l1p = log1p(total);
    for (int a = 0; a < int(arms.size()); ++a) {
      const auto &arm = arms[a];
      if (arm.first == 0) {
        return a;
      }
      const double value =
          arm.second / arm.first + sqrt(exploration * l1p / arm.first);
      if (value > best) {
        best = value;
        chosen = a;
      }
    }
    return chosen;
  }

  void add(int arm, double reward) {
    adjust(arm, reward);
    ++arms[arm].first;
    ++total;
  }

  void adjust(int arm, double delta) { arms[arm].second += delta; }
};
