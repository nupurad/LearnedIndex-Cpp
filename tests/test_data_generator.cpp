// =============================================================================
// Datasets must be identical to the Java DataGenerator output (fingerprints
// captured from the Java build with n = 100,000 and seed 0xC0FFEE).
// =============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include "golden.h"
#include "learnedindex/data_generator.h"

namespace li = learnedindex;
using li::test::fingerprint;

namespace {
constexpr std::size_t kN = 100'000;
constexpr std::int64_t kSeed = 0xC0FFEE;
}  // namespace

TEST(DataGenerator, SequentialMatchesJava) {
  const auto keys = li::data::sequential(kN, 1'000'000);
  ASSERT_EQ(keys.size(), kN);
  EXPECT_EQ(keys.front(), 1'000'000);
  EXPECT_EQ(keys.back(), 1'000'000 + static_cast<li::Key>(kN) - 1);
  EXPECT_EQ(fingerprint(keys), -7075132457214343805LL);
}

TEST(DataGenerator, UniformMatchesJava) {
  const auto keys = li::data::uniform(kN, 0, 1'000'000'000'000LL, kSeed);
  ASSERT_EQ(keys.size(), 100'000u);
  EXPECT_EQ(keys.front(), 3195866);
  EXPECT_EQ(keys.back(), 999998716002LL);
  EXPECT_EQ(fingerprint(keys), 1333053553083622656LL);
}

TEST(DataGenerator, LognormalMatchesJava) {
  const auto keys = li::data::lognormal(kN, 14.0, 2.0, kSeed);
  ASSERT_EQ(keys.size(), 99'999u);  // one duplicate removed: the saturated INT64_MAX
  EXPECT_EQ(keys.front(), 274625838122LL);
  EXPECT_EQ(keys.back(), std::numeric_limits<li::Key>::max());
  EXPECT_EQ(fingerprint(keys), 8526665224715929917LL);
}

TEST(DataGenerator, QueriesMatchJava) {
  const auto keys = li::data::uniform(kN, 0, 1'000'000'000'000LL, kSeed);
  const auto queries = li::data::sample_queries(keys, 1000, kSeed + 1);
  EXPECT_EQ(fingerprint(queries), 1409288282422737799LL);
}

TEST(DataGenerator, OutputIsSortedAndUnique) {
  const auto keys = li::data::lognormal(kN, 14.0, 2.0, kSeed);
  EXPECT_TRUE(std::is_sorted(keys.begin(), keys.end()));
  EXPECT_EQ(std::adjacent_find(keys.begin(), keys.end()), keys.end());
}

TEST(DataGenerator, MissQueriesAreMostlyAbsent) {
  const auto keys = li::data::uniform(10'000, 0, 1'000'000'000LL, kSeed);
  const std::unordered_set<li::Key> present(keys.begin(), keys.end());
  const auto queries = li::data::sample_queries_with_misses(keys, 10'000, 1.0, kSeed);
  const auto hits = std::count_if(queries.begin(), queries.end(),
                                  [&](li::Key q) { return present.count(q) != 0; });
  EXPECT_LT(hits, 10);  // practically all queries are misses
}

TEST(DataGenerator, RejectsBadArguments) {
  EXPECT_THROW(li::data::uniform(10, 5, 5, kSeed), std::invalid_argument);
  const std::vector<li::Key> keys = {1, 2, 3};
  EXPECT_THROW(li::data::sample_queries_with_misses(keys, 1, 1.5, kSeed), std::invalid_argument);
  EXPECT_THROW(li::data::sample_queries(li::KeyView{}, 1, kSeed), std::invalid_argument);
}
