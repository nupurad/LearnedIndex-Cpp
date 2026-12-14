// =============================================================================
// SIMD kernels: every dispatching kernel must return exactly what its scalar
// reference returns (bit-identical for the floating-point MLP), on random and
// adversarial inputs. Run in both a NEON/AVX2 build and a forced-scalar build.
// =============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "learnedindex/detail/platform.h"
#include "learnedindex/detail/search.h"
#include "learnedindex/detail/simd.h"

namespace li = learnedindex;

namespace {

// Raw bits of a float, for exact comparisons (distinguishes -0 from +0).
std::uint32_t float_bits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  return u;
}

// Random int64 keys, with extremes mixed in deliberately.
std::vector<li::Key> random_keys(std::mt19937_64& rng, std::size_t n) {
  std::vector<li::Key> v(n);
  for (auto& k : v) {
    switch (rng() % 8) {
      case 0:
        k = std::numeric_limits<li::Key>::min();
        break;
      case 1:
        k = std::numeric_limits<li::Key>::max();
        break;
      case 2:
        k = static_cast<li::Key>(rng() % 5) - 2;
        break;  // small, with duplicates
      default:
        k = static_cast<li::Key>(rng());
        break;
    }
  }
  return v;
}

}  // namespace

TEST(Simd, ReportsIsa) {
  const std::string isa = li::simd::isa_name();
  EXPECT_FALSE(isa.empty());
#if defined(__aarch64__) && !defined(LEARNEDINDEX_FORCE_SCALAR)
  EXPECT_EQ(isa, "NEON (AArch64)");  // NEON must always be active on AArch64
#endif
}

TEST(Simd, CountLessMatchesScalar) {
  std::mt19937_64 rng(1);
  for (std::size_t n = 0; n <= 70; ++n) {
    for (int trial = 0; trial < 50; ++trial) {
      const auto keys = random_keys(rng, n);
      const auto probes = random_keys(rng, 8);
      for (const li::Key q : probes) {
        ASSERT_EQ(li::simd::count_less(keys.data(), n, q),
                  li::simd::scalar::count_less(keys.data(), n, q))
            << "n=" << n << " q=" << q;
      }
    }
  }
}

TEST(Simd, CountLess16MatchesScalar) {
  std::mt19937_64 rng(2);
  for (int trial = 0; trial < 20000; ++trial) {
    const auto keys = random_keys(rng, 16);
    const li::Key q = random_keys(rng, 1)[0];
    ASSERT_EQ(li::simd::count_less_16(keys.data(), q),
              li::simd::scalar::count_less(keys.data(), 16, q));
  }
}

TEST(Simd, F32MlpIsBitIdenticalToScalar) {
  std::mt19937_64 rng(3);
  std::normal_distribution<float> w(0.0f, 1.0f);
  std::uniform_real_distribution<float> xs(-0.5f, 1.5f);
  for (const std::size_t h : {8u, 16u, 24u, 64u}) {
    li::AlignedVector<float> w1(h), b1(h), w2(h);
    for (std::size_t j = 0; j < h; ++j) {
      w1[j] = w(rng);
      b1[j] = w(rng);
      w2[j] = w(rng);
    }
    for (int trial = 0; trial < 5000; ++trial) {
      const float x = xs(rng);
      const float simd = li::simd::relu_mlp_f32(w1.data(), b1.data(), w2.data(), h, x);
      const float ref = li::simd::scalar::relu_mlp_f32(w1.data(), b1.data(), w2.data(), h, x);
      ASSERT_EQ(float_bits(simd), float_bits(ref)) << "h=" << h << " x=" << x;
    }
  }
}

TEST(Simd, W8A16MlpMatchesScalar) {
  std::mt19937_64 rng(4);
  for (const std::size_t h : {8u, 16u, 64u, 512u}) {
    li::AlignedVector<std::int8_t> w1(h), w2(h);
    li::AlignedVector<std::int32_t> b1(h);
    for (std::size_t j = 0; j < h; ++j) {
      w1[j] = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
      w2[j] = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
      b1[j] =
          static_cast<std::int32_t>(static_cast<std::int64_t>(rng() % (2ULL << 30)) - (1LL << 30));
    }
    for (int trial = 0; trial < 2000; ++trial) {
      const auto xq = static_cast<std::int32_t>(rng() % ((1u << 22) + 1));
      // Requant values that both saturate (large) and use the full grid.
      const float requant = (trial % 2 == 0) ? 1e-5f : 1e-3f;
      ASSERT_EQ(li::simd::relu_mlp_w8a16(w1.data(), b1.data(), w2.data(), h, xq, requant),
                li::simd::scalar::relu_mlp_w8a16(w1.data(), b1.data(), w2.data(), h, xq, requant))
          << "h=" << h << " xq=" << xq;
    }
  }
}

TEST(Search, BranchlessLowerBoundMatchesStd) {
  std::mt19937_64 rng(5);
  for (std::size_t n = 1; n <= 300; ++n) {
    auto keys = random_keys(rng, n);
    std::sort(keys.begin(), keys.end());
    const auto probes = random_keys(rng, 16);
    for (const li::Key q : probes) {
      const auto expected =
          static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), q) - keys.begin());
      ASSERT_EQ(li::detail::branchless_lower_bound(keys.data(), n, q), expected);
    }
    // Every present key, too.
    for (const li::Key q : keys) {
      const auto expected =
          static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), q) - keys.begin());
      ASSERT_EQ(li::detail::branchless_lower_bound(keys.data(), n, q), expected);
    }
  }
}

TEST(Platform, AlignedVectorIsAligned) {
  for (std::size_t n : {1u, 3u, 1000u}) {
    const li::AlignedVector<double, 128> v(n);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(v.data()) % 128, 0u);
    const li::AlignedVector<char, 64> c(n);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(c.data()) % 64, 0u);
  }
}
