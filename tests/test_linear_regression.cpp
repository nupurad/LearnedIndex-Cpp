// =============================================================================
// LinearRegression: exact fits, degenerate inputs, numerical stability.
// =============================================================================
#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "learnedindex/linear_regression.h"

namespace li = learnedindex;

TEST(LinearRegression, RecoversExactLine) {
  // y = 2x + 3 at x = 0..9 must be recovered exactly.
  std::vector<li::Key> xs;
  std::vector<li::Position> ys;
  for (int i = 0; i < 10; ++i) {
    xs.push_back(i);
    ys.push_back(2 * i + 3);
  }
  const auto m = li::LinearRegression::fit(xs.data(), ys.data(), xs.size());
  EXPECT_DOUBLE_EQ(m.slope(), 2.0);
  EXPECT_DOUBLE_EQ(m.intercept(), 3.0);
  EXPECT_EQ(m.sample_count(), 10u);
  EXPECT_DOUBLE_EQ(m.predict(100), 203.0);
}

TEST(LinearRegression, DegenerateInputs) {
  // No data: the zero model.
  const auto empty = li::LinearRegression::fit(nullptr, nullptr, 0);
  EXPECT_EQ(empty.sample_count(), 0u);
  EXPECT_DOUBLE_EQ(empty.predict(12345), 0.0);

  // One point: a flat line through it.
  const li::Key x1 = 7;
  const li::Position y1 = 42;
  const auto one = li::LinearRegression::fit(&x1, &y1, 1);
  EXPECT_DOUBLE_EQ(one.predict(-1000), 42.0);

  // All x equal: the slope is undefined, so predict the mean y.
  const std::vector<li::Key> same_x = {5, 5, 5, 5};
  const std::vector<li::Position> ys = {0, 1, 2, 3};
  const auto flat = li::LinearRegression::fit(same_x.data(), ys.data(), 4);
  EXPECT_DOUBLE_EQ(flat.slope(), 0.0);
  EXPECT_DOUBLE_EQ(flat.intercept(), 1.5);
}

TEST(LinearRegression, StableForHugeKeys) {
  // Keys near 1e18 would destroy a naive sum(x^2) fit. Mean-centring keeps
  // the slope exact for evenly spaced keys.
  std::vector<li::Key> keys;
  for (li::Key i = 0; i < 1000; ++i) keys.push_back(1'000'000'000'000'000'000LL + i * 4096);
  const auto m = li::LinearRegression::fit_positions(keys, 0, keys.size());
  EXPECT_NEAR(m.slope(), 1.0 / 4096.0, 1e-12);
  EXPECT_NEAR(m.predict(keys[500]), 500.0, 1e-3);
}

TEST(LinearRegression, FitPositionsUsesGlobalPositions) {
  const std::vector<li::Key> keys = {10, 20, 30, 40, 50};
  // Slice [2, 5): x = 30,40,50 -> y = 2,3,4.
  const auto m = li::LinearRegression::fit_positions(keys, 2, 5);
  EXPECT_DOUBLE_EQ(m.predict(30), 2.0);
  EXPECT_DOUBLE_EQ(m.predict(50), 4.0);
  EXPECT_THROW(li::LinearRegression::fit_positions(keys, 3, 6), std::invalid_argument);
}
