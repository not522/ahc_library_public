#pragma once
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tuning {
struct Options {
  bool features = false;
  std::uint64_t seed = 1;
  std::vector<double> theta;
  Options(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (key == "--features") {
        features = true;
        continue;
      }
      if (++i == argc)
        throw std::invalid_argument("missing option value");
      std::string value = argv[i];
      if (key == "--seed") {
        if (value.empty() ||
            value.find_first_not_of("0123456789") != std::string::npos)
          throw std::invalid_argument("invalid seed");
        seed = std::stoull(value);
      } else if (key == "--theta") {
        if (!theta.empty() || value.empty() || value.back() == ',')
          throw std::invalid_argument("invalid theta");
        std::istringstream stream(value);
        std::string token;
        while (std::getline(stream, token, ',')) {
          std::size_t end = 0;
          double v = std::stod(token, &end);
          if (end != token.size() || !std::isfinite(v))
            throw std::invalid_argument("invalid theta");
          theta.push_back(v);
        }
      } else
        throw std::invalid_argument("unknown option");
    }
  }
  std::vector<double> parameters(std::vector<double> defaults,
                                 const std::vector<double> &low,
                                 const std::vector<double> &high) const {
    auto result = theta.empty() ? defaults : theta;
    if (result.size() != low.size() || low.size() != high.size())
      throw std::invalid_argument("theta dimensions");
    for (std::size_t i = 0; i < result.size(); ++i)
      if (!std::isfinite(result[i]) || result[i] < low[i] ||
          result[i] > high[i])
        throw std::invalid_argument("theta outside bounds");
    return result;
  }
  bool print(const std::vector<double> &x) const {
    if (!features)
      return false;
    std::cout << '[' << std::setprecision(17);
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!std::isfinite(x[i]))
        throw std::invalid_argument("invalid feature");
      std::cout << (i ? "," : "") << x[i];
    }
    std::cout << "]\n";
    return true;
  }
};
} // namespace tuning
