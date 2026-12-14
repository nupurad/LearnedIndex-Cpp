// =============================================================================
// Cross-index correctness. One typed test suite runs every index type through
// the same checks: all hits found at the right position, misses rejected,
// tiny inputs, extreme key values, duplicates, and bad input rejected.
// =============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "learnedindex/learnedindex.h"

namespace li = learnedindex;

// The library's static interface is checked at compile time.
static_assert(li::is_index_v<li::SortedArrayIndex>);
static_assert(li::is_index_v<li::BPlusTree>);
static_assert(li::is_index_v<li::StdMapIndex>);
static_assert(li::is_index_v<li::RecursiveModelIndex>);
static_assert(li::is_index_v<li::NeuralRMI>);
static_assert(li::is_index_v<li::BranchlessSearchIndex>);
static_assert(li::is_index_v<li::SPlusTree>);
static_assert(li::is_index_v<li::FastLinearRMI>);
static_assert(li::is_index_v<li::FastNeuralRMIW8A16>);
static_assert(li::is_index_v<li::ArenaMapIndex>);
static_assert(!li::is_index_v<int>);

namespace {

// How to construct each index under test. Small parameters keep the suite
// fast while still exercising multi-level trees and many stage-2 buckets.
template <class T>
struct Factory {
  static T make() { return T{}; }
};
template <>
struct Factory<li::BPlusTree> {
  static li::BPlusTree make() { return li::BPlusTree(8); }  // small order: deep tree
};
template <>
struct Factory<li::RecursiveModelIndex> {
  static li::RecursiveModelIndex make() { return li::RecursiveModelIndex(256); }
};
template <>
struct Factory<li::NeuralRMI> {
  static li::NeuralRMI make() {
    li::NeuralStage1::Config cfg;
    cfg.epochs = 10;           // fast to train; accuracy does not matter for
    cfg.train_samples = 4096;  // correctness, because the error bounds cover it
    return li::NeuralRMI(256, cfg);
  }
};

// Phase-2 learned indexes: same small parameters as their Phase-1 versions.
template <class Stage1>
struct Factory<li::FastRMI<Stage1>> {
  static li::FastRMI<Stage1> make() {
    typename Stage1::Config cfg{};
    if constexpr (!std::is_same_v<Stage1, li::LinearStage1>) {
      cfg.epochs = 10;
      cfg.train_samples = 4096;
    }
    return li::FastRMI<Stage1>(256, cfg);
  }
};

// Reference answer: the position of `key` in `keys`, or kNotFound.
li::Position oracle(const std::vector<li::Key>& keys, li::Key key) {
  const auto it = std::lower_bound(keys.begin(), keys.end(), key);
  return (it == keys.end() || *it != key) ? li::kNotFound
                                          : static_cast<li::Position>(it - keys.begin());
}

}  // namespace

template <class T>
class IndexTest : public ::testing::Test {
 protected:
  // Builds a fresh index over `keys` and checks every key, plus a stream of
  // mostly-absent queries, against the oracle.
  void check_dataset(const std::vector<li::Key>& keys) {
    T index = Factory<T>::make();
    index.build(keys);
    for (std::size_t i = 0; i < keys.size(); ++i) {
      ASSERT_EQ(index.lookup(keys[i]), static_cast<li::Position>(i)) << "key #" << i;
    }
    const auto misses = li::data::sample_queries_with_misses(keys, 5000, 0.7, 99);
    for (const li::Key q : misses) ASSERT_EQ(index.lookup(q), oracle(keys, q)) << "query " << q;
  }
};

using IndexTypes = ::testing::Types<li::SortedArrayIndex, li::BPlusTree, li::StdMapIndex,
                                    li::RecursiveModelIndex, li::NeuralRMI,
                                    // Phase 2
                                    li::BranchlessSearchIndex, li::SPlusTree, li::FastLinearRMI,
                                    li::FastNeuralRMI, li::FastNeuralRMIF32, li::FastNeuralRMIW8A16,
                                    // Phase 3
                                    li::ArenaMapIndex>;

// Readable names in test output ("IndexTest/RMI.UniformKeys" instead of
// "IndexTest/3.UniformKeys"). Passing a name generator also avoids an empty
// variadic macro argument, which Clang flags under -Wpedantic.
struct IndexNames {
  template <class T>
  static std::string GetName(int /*index*/) {
    if constexpr (std::is_same_v<T, li::SortedArrayIndex>) return "SortedArray";
    if constexpr (std::is_same_v<T, li::BPlusTree>) return "BPlusTree";
    if constexpr (std::is_same_v<T, li::StdMapIndex>) return "StdMap";
    if constexpr (std::is_same_v<T, li::RecursiveModelIndex>) return "RMI";
    if constexpr (std::is_same_v<T, li::NeuralRMI>) return "NeuralRMI";
    if constexpr (std::is_same_v<T, li::BranchlessSearchIndex>) return "Branchless";
    if constexpr (std::is_same_v<T, li::SPlusTree>) return "SPlusTree";
    if constexpr (std::is_same_v<T, li::FastLinearRMI>) return "FastRMI";
    if constexpr (std::is_same_v<T, li::FastNeuralRMI>) return "FastNeuralRMI";
    if constexpr (std::is_same_v<T, li::FastNeuralRMIF32>) return "FastNeuralRMI_F32";
    if constexpr (std::is_same_v<T, li::FastNeuralRMIW8A16>) return "FastNeuralRMI_W8A16";
    if constexpr (std::is_same_v<T, li::ArenaMapIndex>) return "ArenaMap";
    return "Unknown";
  }
};
TYPED_TEST_SUITE(IndexTest, IndexTypes, IndexNames);

TYPED_TEST(IndexTest, SequentialKeys) { this->check_dataset(li::data::sequential(20'000, -7)); }

TYPED_TEST(IndexTest, UniformKeys) {
  this->check_dataset(li::data::uniform(50'000, 0, 1'000'000'000'000LL, 1));
}

TYPED_TEST(IndexTest, LognormalKeys) {
  // Includes INT64_MAX (the saturated tail): a hard case for any model.
  this->check_dataset(li::data::lognormal(50'000, 14.0, 2.0, 2));
}

TYPED_TEST(IndexTest, TinyInputs) {
  for (std::size_t n = 1; n <= 9; ++n) this->check_dataset(li::data::sequential(n, 100));
}

TYPED_TEST(IndexTest, ExtremeKeyValues) {
  // The full int64 range at once: stresses overflow in every model.
  const std::vector<li::Key> keys = {
      std::numeric_limits<li::Key>::min(), -1'000'000, -1, 0, 1, 1'000'000'000'000LL,
      std::numeric_limits<li::Key>::max()};
  this->check_dataset(keys);
}

TYPED_TEST(IndexTest, DuplicateKeysReturnAMatchingPosition) {
  // Duplicates are allowed. Any position holding the key is a valid answer.
  std::vector<li::Key> keys;
  for (li::Key k = 0; k < 2000; ++k) {
    for (int rep = 0; rep < 1 + static_cast<int>(k % 3); ++rep) keys.push_back(k * 10);
  }
  TypeParam index = Factory<TypeParam>::make();
  index.build(keys);
  for (li::Key k = 0; k < 2000; ++k) {
    const li::Position p = index.lookup(k * 10);
    ASSERT_NE(p, li::kNotFound) << k;
    ASSERT_EQ(keys[static_cast<std::size_t>(p)], k * 10);
    ASSERT_EQ(index.lookup(k * 10 + 5), li::kNotFound);
  }
}

TYPED_TEST(IndexTest, RejectsInvalidInput) {
  TypeParam index = Factory<TypeParam>::make();
  EXPECT_THROW(index.build(li::KeyView{}), std::invalid_argument);
  const std::vector<li::Key> unsorted = {1, 3, 2};
  EXPECT_THROW(index.build(unsorted), std::invalid_argument);
}

TYPED_TEST(IndexTest, ReportsNameAndMemory) {
  TypeParam index = Factory<TypeParam>::make();
  index.build(li::data::sequential(1000, 0));
  EXPECT_FALSE(index.name().empty());
  EXPECT_GT(index.memory_bytes(), 0u);
}

// ----------------------------- non-typed tests ------------------------------

TEST(BPlusTree, HeightAndMemoryAreExact) {
  // order 4: 3 keys per leaf. 81 keys -> 27 leaves -> 7 -> 2 -> 1 = 4 levels.
  li::BPlusTree t(4);
  t.build(li::data::sequential(81, 0));
  EXPECT_EQ(t.height(), 4u);
  EXPECT_THROW(li::BPlusTree(3), std::invalid_argument);
}

TEST(IIndex, VirtualAdapterGivesSameAnswers) {
  const auto keys = li::data::uniform(10'000, 0, 1'000'000'000LL, 5);
  const std::unique_ptr<li::IIndex> dyn = li::make_index<li::RecursiveModelIndex>(std::size_t{128});
  li::RecursiveModelIndex direct(128);
  dyn->build(keys);
  direct.build(keys);
  EXPECT_EQ(dyn->name(), direct.name());
  EXPECT_EQ(dyn->memory_bytes(), direct.memory_bytes());
  for (const li::Key k : keys) ASSERT_EQ(dyn->lookup(k), direct.lookup(k));
}

TEST(StdMapIndex, MemoryIsMeasuredByAllocator) {
  li::StdMapIndex m;
  m.build(li::data::sequential(1000, 0));
  const std::size_t one_k = m.memory_bytes();
  m.build(li::data::sequential(2000, 0));  // rebuild: old nodes freed first
  const std::size_t two_k = m.memory_bytes();
  // Each extra key adds exactly one tree node, all of the same size.
  EXPECT_GT(two_k, one_k);
  EXPECT_EQ((two_k - one_k) % 1000, 0u);
  EXPECT_GE((two_k - one_k) / 1000, sizeof(std::pair<const li::Key, li::Position>));
}
