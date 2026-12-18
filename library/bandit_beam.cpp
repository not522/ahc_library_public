template <class Key, class Cost = double> class BanditBeam {
  Bandit bandit_;
  Beam<Key, Cost> beam_;

public:
  BanditBeam(size_t parents, size_t width, double exploration = 0.01)
      : bandit_(parents, exploration), beam_(width) {}
  size_t select() const { return bandit_.select(); }
  void add(size_t parent, const Key &key, Cost cost) {
    auto [accepted, removed] = beam_.add(key, cost, parent);
    bandit_.add(parent, accepted);
    if (removed)
      bandit_.adjust(*removed, -1);
  }
};
