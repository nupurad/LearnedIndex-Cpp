// =============================================================================
// Multithreading: the parallel build is bit-identical to the serial one,
// parallel lookups equal serial lookups, exceptions cross threads safely, and
// concurrent readers of one index agree (ThreadSanitizer target: debug-tsan).
// =============================================================================
#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "learnedindex/learnedindex.h"

namespace li = learnedindex;

namespace {
// Raw bits of a double, for bit-exact comparison.
std::uint64_t bits(double d) {
  std::uint64_t u;
  std::memcpy(&u, &d, sizeof u);
  return u;
}

// Field-by-field equality of two stage-2 tables (padding excluded).
template <class Rmi>
void expect_same_model(const Rmi& a, const Rmi& b) {
  ASSERT_EQ(a.num_stage2_models(), b.num_stage2_models());
  for (std::size_t m = 0; m < a.num_stage2_models(); ++m) {
    const auto& x = a.stage2_data()[m];
    const auto& y = b.stage2_data()[m];
    ASSERT_EQ(bits(x.slope), bits(y.slope)) << m;
    ASSERT_EQ(bits(x.intercept), bits(y.intercept)) << m;
    ASSERT_EQ(x.min_error, y.min_error) << m;
    ASSERT_EQ(x.max_error, y.max_error) << m;
  }
  EXPECT_EQ(a.error_stats().to_string(), b.error_stats().to_string());
}
}  // namespace

TEST(ParallelBuild, IdenticalModelForAnyThreadCount) {
  // 300k keys: enough for 4 threads to really be used (>= 32k keys each).
  const auto keys = li::data::lognormal(300'000, 14.0, 2.0, 31);
  li::FastLinearRMI serial(4096);
  serial.build(keys, 1);
  for (const std::size_t threads : {2u, 3u, 4u, 8u}) {
    li::FastLinearRMI parallel(4096);
    parallel.build(keys, threads);
    expect_same_model(serial, parallel);
  }
  li::NeuralStage1::Config cfg;
  cfg.epochs = 5;
  li::FastNeuralRMIW8A16 q1(4096, cfg), q4(4096, cfg);
  q1.build(keys, 1);
  q4.build(keys, 4);
  expect_same_model(q1, q4);
}

TEST(ParallelLookup, MatchesSerialForBatchedAndUnbatchedIndexes) {
  const auto keys = li::data::uniform(100'000, 0, 1'000'000'000'000LL, 32);
  const auto queries = li::data::sample_queries_with_misses(keys, 50'001, 0.25, 33);
  li::SPlusTree splus;  // has lookup_batch
  li::BPlusTree btree;  // does not
  splus.build(keys);
  btree.build(keys);
  for (const std::size_t threads : {1u, 2u, 3u, 5u}) {
    std::vector<li::Position> a(queries.size()), b(queries.size());
    li::parallel_lookup(splus, queries.data(), queries.size(), a.data(), threads);
    li::parallel_lookup(btree, queries.data(), queries.size(), b.data(), threads);
    for (std::size_t i = 0; i < queries.size(); ++i) {
      ASSERT_EQ(a[i], splus.lookup(queries[i]));
      ASSERT_EQ(b[i], btree.lookup(queries[i]));
    }
  }
}

TEST(ParallelFor, RunsEveryPartOnceAndPropagatesExceptions) {
  std::vector<std::atomic<int>> hits(7);
  li::parallel_for(7, [&](std::size_t t) { hits[t].fetch_add(1); });
  for (auto& h : hits) EXPECT_EQ(h.load(), 1);

  EXPECT_THROW(li::parallel_for(4,
                                [](std::size_t t) {
                                  if (t == 2) throw std::runtime_error("boom");
                                }),
               std::runtime_error);
  // split_range covers [0, n) exactly, in order, with balanced parts.
  std::size_t next = 0;
  for (std::size_t t = 0; t < 7; ++t) {
    const auto [b, e] = li::split_range(100, t, 7);
    EXPECT_EQ(b, next);
    EXPECT_LE(e - b, 15u);
    next = e;
  }
  EXPECT_EQ(next, 100u);
}

TEST(ParallelLookup, ConcurrentReadersOfOneDeployedIndex) {
  const auto keys = li::data::lognormal(80'000, 14.0, 2.0, 34);
  li::DeployedIndex::BuildConfig cfg;
  cfg.router = li::RouterKind::kNeuralF32;
  cfg.num_stage2 = 1024;
  cfg.neural.epochs = 5;
  cfg.threads = 4;
  const auto index = li::DeployedIndex::build(keys, cfg);
  // Eight threads hammer the same immutable index with no synchronisation.
  std::vector<std::thread> readers;
  readers.reserve(8);
  std::atomic<std::size_t> wrong{0};
  for (int r = 0; r < 8; ++r) {
    readers.emplace_back([&, r] {
      for (std::size_t i = static_cast<std::size_t>(r); i < keys.size(); i += 8) {
        if (index.lookup(keys[i]) != static_cast<li::Position>(i)) wrong.fetch_add(1);
      }
    });
  }
  for (auto& t : readers) t.join();
  EXPECT_EQ(wrong.load(), 0u);
}
