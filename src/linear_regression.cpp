// =============================================================================
// linear_regression.cpp — mean-centred closed-form least squares.
// =============================================================================
#include "learnedindex/linear_regression.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace learnedindex {

namespace {

// Shared fitting routine. `x_at(i)` and `y_at(i)` return the i-th sample.
// It is a template so that the "explicit ys" and "y = position" variants
// compile to straight-line loops with no per-sample branch.
template <class XAt, class YAt>
LinearRegression fit_impl(std::size_t n, XAt x_at, YAt y_at) {
  // Case 1: no data. A flat model at 0.
  if (n == 0) return LinearRegression(0.0, 0.0, 0);

  // Case 2: one point. A flat line through it.
  if (n == 1) return LinearRegression(0.0, y_at(0), 1);

  // Pass 1: running (Welford-style) means of x and y. Updating
  // mean += (v - mean) / count never forms a huge sum, so no precision is
  // lost even for keys around 1e18.
  double mean_x = 0.0;
  double mean_y = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double count = static_cast<double>(i + 1);
    mean_x += (x_at(i) - mean_x) / count;
    mean_y += (y_at(i) - mean_y) / count;
  }

  // Pass 2: centred second moments, sum(dx^2) and sum(dx*dy).
  double sum_xx = 0.0;
  double sum_xy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = x_at(i) - mean_x;
    const double dy = y_at(i) - mean_y;
    sum_xx += dx * dx;
    sum_xy += dx * dy;
  }

  // Case 3: every x is identical (vertical data). A slope is undefined, so
  // predict the mean y.
  if (sum_xx == 0.0) return LinearRegression(0.0, mean_y, n);

  // Case 4: the normal equations. slope = cov(x, y) / var(x), and the line
  // passes through the centroid (mean_x, mean_y).
  const double slope = sum_xy / sum_xx;
  const double intercept = mean_y - slope * mean_x;
  return LinearRegression(slope, intercept, n);
}

}  // namespace

LinearRegression LinearRegression::fit(const Key* xs, const Position* ys, std::size_t n) {
  return fit_impl(
      n, [xs](std::size_t i) { return static_cast<double>(xs[i]); },
      [ys](std::size_t i) { return static_cast<double>(ys[i]); });
}

LinearRegression LinearRegression::fit_positions(KeyView keys, std::size_t from, std::size_t to) {
  if (from > to || to > keys.size()) {
    throw std::invalid_argument("invalid slice [" + std::to_string(from) + "," +
                                std::to_string(to) + ") for length " +
                                std::to_string(keys.size()));
  }
  // x = keys[from + i], y = its global position from + i.
  return fit_impl(
      to - from, [&keys, from](std::size_t i) { return static_cast<double>(keys[from + i]); },
      [from](std::size_t i) { return static_cast<double>(from + i); });
}

std::string LinearRegression::to_string() const {
  char buf[128];
  std::snprintf(buf, sizeof buf, "LinearRegression{slope=%g, intercept=%g, n=%zu}", slope_,
                intercept_, sample_count_);
  return buf;
}

}  // namespace learnedindex
