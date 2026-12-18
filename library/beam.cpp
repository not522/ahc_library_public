template <class Key, class Cost = double> class Beam {
  struct Candidate {
    Cost cost;
    size_t arm;
  };
  map<Key, Candidate> best;
  set<pair<Cost, Key>> top;
  size_t width_;

public:
  struct Change {
    bool accepted;
    optional<size_t> removed_arm;
  };

  Beam(size_t width) : width_(width) {}

  Change add(const Key &key, Cost cost, size_t arm) {
    Change change{true, nullopt};
    auto old = best.find(key);
    if (old != best.end()) {
      if (cost >= old->second.cost) {
        return {false, nullopt};
      }
      change.removed_arm = old->second.arm;
      top.erase({-old->second.cost, old->first});
      best.erase(old);
    } else if (top.size() == width_) {
      auto worst = best.find(top.begin()->second);
      if (cost >= worst->second.cost) {
        return {false, nullopt};
      }
      change.removed_arm = worst->second.arm;
      top.erase(top.begin());
      best.erase(worst);
    }
    best[key] = {cost, arm};
    top.insert({-cost, key});
    return change;
  }
};
