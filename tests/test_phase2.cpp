// =============================================================================
// Phase-2 structures: S+tree shape and alignment, batched == single lookups,
// FastRMI's exact error bounds, and quantised-router accuracy.
// (Hit/miss correctness of every index is covered by test_indexes.cpp.)
// =============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "learnedindex/learnedindex.h"

namespace li = learnedindex;

namespace {

// Small but non-trivial neural config, to keep the suite fast.
li::NeuralStage1::Config quick_nn() {
  li::NeuralStage1::Config cfg;
  cfg.epochs = 20;
  cfg.train_samples = 8192;
  return cfg;
}

// Queries mixing hits and misses, with a count that is not a multiple of the
// batch group size, so the partial last group is exercised.
std::vector<li::Key> mixed_queries(const std::vector<li::Key>& keys) {
  return li::data::sample_queries_with_misses(keys, 10'007, 0.3, 77);
}

// lookup_batch must give exactly the same answers as lookup.
template <class Index>
void expect_batch_matches_single(const Index& index, const std::vector<li::Key>& queries) {
  std::vector<li::Position> batch(queries.size());
  index.lookup_batch(queries.data(), queries.size(), batch.data());
  for (std::size_t i = 0; i < queries.size(); ++i) {
    ASSERT_EQ(batch[i], index.lookup(queries[i])) << "query #" << i;
  }
}

}  // namespace

// --------------------------------- S+tree -----------------------------------

TEST(SPlusTree, HeightFollowsFanout) {
  // 16 keys per leaf, 17 children per internal node.
  const std::pair<std::size_t, std::size_t> cases[] = {{1, 1},
                                                       {16, 1},
                                                       {17, 2},
                                                       {16 * 17, 2},
                                                       {16 * 17 + 1, 3},
                                                       {16 * 17 * 17, 3},
                                                       {16 * 17 * 17 + 1, 4}};
  for (const auto& [n, height] : cases) {
    li::SPlusTree t;
    t.build(li::data::sequential(n, 0));
    EXPECT_EQ(t.height(), height) << "n=" << n;
  }
}

TEST(SPlusTree, NodeArrayIsAlignedAndCompact) {
  li::SPlusTree t;
  const auto keys = li::data::uniform(100'000, 0, 1'000'000'000'000LL, 3);
  t.build(keys);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(t.data()) % li::SPlusTree::kNodeAlign, 0u);
  // Leaves are a padded copy of the keys; internal levels add about 1/16.
  // Memory is well under the Phase-1 B+tree's 12 bytes/key.
  const double bytes_per_key =
      static_cast<double>(t.memory_bytes()) / static_cast<double>(keys.size());
  EXPECT_LT(bytes_per_key, 8.7);
}

TEST(SPlusTree, AllSizesUpToSeveralLevels) {
  // Every n from 1 to 600 crosses the 16/17 node boundaries many times.
  for (std::size_t n = 1; n <= 600; ++n) {
    std::vector<li::Key> keys(n);
    for (std::size_t i = 0; i < n; ++i) keys[i] = static_cast<li::Key>(i * 3);
    li::SPlusTree t;
    t.build(keys);
    for (std::size_t i = 0; i < n; ++i) {
      ASSERT_EQ(t.lookup(keys[i]), static_cast<li::Position>(i)) << "n=" << n;
      ASSERT_EQ(t.lookup(keys[i] + 1), li::kNotFound);
    }
    ASSERT_EQ(t.lookup(-1), li::kNotFound);
  }
}

TEST(SPlusTree, BatchMatchesSingle) {
  const auto keys = li::data::lognormal(50'000, 14.0, 2.0, 9);
  li::SPlusTree t;
  t.build(keys);
  expect_batch_matches_single(t, mixed_queries(keys));
}

// --------------------------------- FastRMI ----------------------------------

TEST(FastRMI, StageTwoRecordsAreCacheLineAligned) {
  li::FastLinearRMI rmi(1000);
  rmi.build(li::data::sequential(10'000, 0));
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(rmi.stage2_data()) % li::kCacheLineBytes, 0u);
  EXPECT_EQ(rmi.memory_bytes(), sizeof(rmi) + 1000 * sizeof(li::FastStage2Model));
}

TEST(FastRMI, WindowContainsEveryKey) {
  for (const auto& keys : {li::data::uniform(100'000, 0, 1'000'000'000'000LL, 4),
                           li::data::lognormal(100'000, 14.0, 2.0, 4)}) {
    li::FastLinearRMI rmi(1000);
    rmi.build(keys);
    for (std::size_t i = 0; i < keys.size(); ++i) {
      const auto w = rmi.window(keys[i]);
      const auto pos = static_cast<std::int64_t>(i);
      ASSERT_LE(w.lo, pos);
      ASSERT_GE(w.hi, pos);
    }
  }
}

TEST(FastRMI, ExactBoundsAreTighterThanPhase1) {
  // Same data and model count: dropping the +/-1 safety margin must shrink
  // the average window by about 2 slots.
  const auto keys = li::data::uniform(100'000, 0, 1'000'000'000'000LL, 5);
  li::RecursiveModelIndex phase1(1000);
  li::FastLinearRMI fast(1000);
  phase1.build(keys);
  fast.build(keys);
  EXPECT_LT(fast.error_stats().average_window_size, phase1.error_stats().average_window_size - 1.5);
}

TEST(FastRMI, BatchMatchesSingleForEveryRouter) {
  const auto keys = li::data::lognormal(50'000, 14.0, 2.0, 10);
  const auto queries = mixed_queries(keys);
  li::FastLinearRMI a(512);
  li::FastNeuralRMI b(512, quick_nn());
  li::FastNeuralRMIF32 c(512, quick_nn());
  li::FastNeuralRMIW8A16 d(512, quick_nn());
  a.build(keys);
  b.build(keys);
  c.build(keys);
  d.build(keys);
  expect_batch_matches_single(a, queries);
  expect_batch_matches_single(b, queries);
  expect_batch_matches_single(c, queries);
  expect_batch_matches_single(d, queries);
}

// ---------------------------- quantised routers -----------------------------

TEST(QuantizedRouter, TracksTheDoublePrecisionNetwork) {
  // All three routers start from the same trained network (same seed, same
  // SGD), so their predictions differ only by quantisation error. That error
  // is reported relative to n.
  const auto keys = li::data::uniform(100'000, 0, 1'000'000'000'000LL, 6);
  const auto cfg = quick_nn();
  li::NeuralStage1 f64;
  li::NeuralF32Stage1 f32;
  li::NeuralW8A16Stage1 w8;
  f64.train(keys, cfg);
  f32.train(keys, cfg);
  w8.train(keys, cfg);

  double max_err_f32 = 0.0;
  double max_err_w8 = 0.0;
  for (std::size_t i = 0; i < keys.size(); i += 7) {
    const double ref = f64.predict(keys[i]);
    max_err_f32 = std::max(max_err_f32, std::fabs(f32.predict(keys[i]) - ref));
    max_err_w8 = std::max(max_err_w8, std::fabs(w8.predict(keys[i]) - ref));
  }
  const double n = static_cast<double>(keys.size());
  EXPECT_LT(max_err_f32 / n, 1e-5);  // float32: essentially lossless
  EXPECT_LT(max_err_w8 / n, 2e-2);   // int8 weights: within 2% of the key range
  EXPECT_GT(max_err_w8, max_err_f32);
}

TEST(QuantizedRouter, SmallerThanDoubleRouter) {
  const auto keys = li::data::sequential(10'000, 0);
  li::NeuralStage1 f64;
  li::NeuralW8A16Stage1 w8;
  f64.train(keys, quick_nn());
  w8.train(keys, quick_nn());
  EXPECT_LT(w8.memory_bytes(), f64.memory_bytes());
}

TEST(QuantizedRouter, RejectsTooWideHiddenLayer) {
  li::NeuralStage1::Config cfg = quick_nn();
  cfg.hidden_size = li::simd::kMaxW8A16Hidden + 1;
  li::NeuralW8A16Stage1 w8;
  EXPECT_THROW(w8.train(li::data::sequential(1000, 0), cfg), std::invalid_argument);
}
