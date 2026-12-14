// =============================================================================
// RMI-specific tests: the error-bound guarantee, exact memory, and golden
// error statistics captured from the Java implementation (n = 100,000,
// 1,000 stage-2 models, seed 0xC0FFEE).
// =============================================================================
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "learnedindex/learnedindex.h"

namespace li = learnedindex;

namespace {

constexpr std::size_t kN = 100'000;
constexpr std::int64_t kSeed = 0xC0FFEE;

// The guarantee RMI correctness rests on: for every training key, its true
// position lies inside [pred + min_error, pred + max_error] of the model it
// routes to. Checked directly against the trained parameters.
template <class Rmi>
void expect_bounds_hold(const Rmi& rmi, const std::vector<li::Key>& keys) {
  const double last = static_cast<double>(keys.size() - 1);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const li::Stage2Model& m = rmi.stage2()[rmi.route(keys[i])];
    double p = m.predict(keys[i]);
    p = p < 0.0 ? 0.0 : (p > last ? last : p);
    const std::int64_t pred = li::detail::java_round(p);
    const auto pos = static_cast<std::int64_t>(i);
    ASSERT_LE(pred + m.min_error, pos) << "key #" << i;
    ASSERT_GE(pred + m.max_error, pos) << "key #" << i;
  }
}

struct Datasets {
  std::vector<li::Key> seq = li::data::sequential(kN, 1'000'000);
  std::vector<li::Key> uni = li::data::uniform(kN, 0, 1'000'000'000'000LL, kSeed);
  std::vector<li::Key> logn = li::data::lognormal(kN, 14.0, 2.0, kSeed);
};

const Datasets& datasets() {
  static const Datasets d;  // generated once for the whole suite
  return d;
}

}  // namespace

TEST(RecursiveModelIndex, ErrorStatsMatchJava) {
  const auto& d = datasets();
  li::RecursiveModelIndex rmi(1000);

  rmi.build(d.seq);
  EXPECT_EQ(rmi.error_stats().to_string(), "ErrorStats{buckets=1000, avgWindow=3.0, maxWindow=3}");
  rmi.build(d.uni);
  EXPECT_EQ(rmi.error_stats().to_string(), "ErrorStats{buckets=998, avgWindow=13.4, maxWindow=23}");
  rmi.build(d.logn);
  EXPECT_EQ(rmi.error_stats().to_string(),
            "ErrorStats{buckets=375, avgWindow=41.5, maxWindow=10579}");
}

TEST(NeuralRMI, ErrorStatsMatchJava) {
  // The full default training run (16 hidden units, 100 epochs, 50k samples).
  // Bit-identical weights are needed for these numbers to match exactly.
  const auto& d = datasets();
  li::NeuralRMI nrmi(1000);

  nrmi.build(d.seq);
  EXPECT_EQ(nrmi.error_stats().to_string(), "ErrorStats{buckets=1000, avgWindow=3.0, maxWindow=3}");
  nrmi.build(d.uni);
  EXPECT_EQ(nrmi.error_stats().to_string(),
            "ErrorStats{buckets=998, avgWindow=13.5, maxWindow=24}");
  nrmi.build(d.logn);
  EXPECT_EQ(nrmi.error_stats().to_string(),
            "ErrorStats{buckets=387, avgWindow=34.0, maxWindow=5949}");
}

TEST(RecursiveModelIndex, ErrorBoundsHoldForEveryKey) {
  const auto& d = datasets();
  for (const auto* keys : {&d.seq, &d.uni, &d.logn}) {
    li::RecursiveModelIndex rmi(1000);
    rmi.build(*keys);
    expect_bounds_hold(rmi, *keys);
  }
}

TEST(NeuralRMI, ErrorBoundsHoldForEveryKey) {
  li::NeuralStage1::Config cfg;
  cfg.epochs = 5;  // a poorly trained router must still give valid bounds
  li::NeuralRMI nrmi(1000, cfg);
  nrmi.build(datasets().logn);
  expect_bounds_hold(nrmi, datasets().logn);
}

TEST(RecursiveModelIndex, MemoryIsExact) {
  li::RecursiveModelIndex rmi(1000);
  rmi.build(datasets().uni);
  // The object itself plus exactly 1,000 packed 24-byte stage-2 records.
  EXPECT_EQ(rmi.memory_bytes(), sizeof(rmi) + 1000 * sizeof(li::Stage2Model));
}

TEST(RecursiveModelIndex, NamesMatchJava) {
  EXPECT_EQ(li::RecursiveModelIndex(10000).name(), "RMI(stage2=10000)");
  EXPECT_EQ(li::NeuralRMI(10000).name(), "NeuralRMI(stage2=10000,h=16)");
  EXPECT_THROW(li::RecursiveModelIndex(0), std::invalid_argument);
}
