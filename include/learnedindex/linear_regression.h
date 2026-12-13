// =============================================================================
// linear_regression.h — closed-form least-squares fit of y = slope*x + b.
//
// This is the "model" in the learned index: the stage-1 router of the linear
// RMI and every stage-2 leaf model. The fit is mean-centred, which keeps it
// numerically stable when x values are large int64 keys (around 1e12) and the
// raw sums of x^2 would lose all precision in a double.
// =============================================================================
#pragma once

#include <cstddef>
#include <string>

#include "learnedindex/types.h"

namespace learnedindex {

class LinearRegression {
 public:
  // The empty model: predicts 0 everywhere and was trained on 0 samples.
  LinearRegression() noexcept = default;

  // Builds a model from already-known parameters.
  LinearRegression(double slope, double intercept, std::size_t sample_count) noexcept
      : slope_(slope), intercept_(intercept), sample_count_(sample_count) {}

  // Fits y = slope*x + intercept to n pairs (xs[i], ys[i]).
  static LinearRegression fit(const Key* xs, const Position* ys, std::size_t n);

  // Fits the slice keys[from, to) against its *global* positions, so the
  // y value of keys[i] is i. This is a CDF fit: key -> rank.
  static LinearRegression fit_positions(KeyView keys, std::size_t from, std::size_t to);

  // Predicted y for key x. Inline because it sits on the lookup hot path.
  double predict(Key x) const noexcept {
    return slope_ * static_cast<double>(x) + intercept_;
  }

  double slope() const noexcept { return slope_; }
  double intercept() const noexcept { return intercept_; }
  std::size_t sample_count() const noexcept { return sample_count_; }

  // Human-readable form, e.g. "LinearRegression{slope=1, intercept=0, n=5}".
  std::string to_string() const;

 private:
  double slope_ = 0.0;          // dy/dx
  double intercept_ = 0.0;      // y at x = 0
  std::size_t sample_count_ = 0;  // number of points the model was fitted on
};

}  // namespace learnedindex
