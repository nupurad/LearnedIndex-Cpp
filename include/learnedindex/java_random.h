// =============================================================================
// java_random.h — a bit-exact C++ re-implementation of java.util.Random.
//
// Why: the Java version of this project generated its datasets, query
// streams, training samples and neural-network weights with java.util.Random.
// Reproducing the same generator means the C++ port sees *identical* data
// and can be checked against numbers captured from the Java build. Example:
// the lognormal dataset has 999,996 unique keys in both languages.
//
// The generator is a 48-bit linear congruential generator:
//     seed = (seed * 0x5DEECE66D + 0xB) mod 2^48
// with the high bits used as output, exactly as in the JDK.
// =============================================================================
#pragma once

#include <cstdint>

namespace learnedindex {

class JavaRandom {
 public:
  // Same seed scrambling as `new java.util.Random(seed)`.
  explicit JavaRandom(std::int64_t seed) noexcept;

  // Random.nextInt(): uniform over all 2^32 int values.
  std::int32_t next_int() noexcept;

  // Random.nextInt(bound): uniform in [0, bound). Throws
  // std::invalid_argument if bound <= 0, like Java's IllegalArgumentException.
  std::int32_t next_int(std::int32_t bound);

  // Random.nextLong(): built from two 32-bit outputs.
  std::int64_t next_long() noexcept;

  // Random.nextDouble(): uniform in [0, 1) with 53 random bits.
  double next_double() noexcept;

  // Random.nextGaussian(): standard normal using Marsaglia's polar method.
  // It produces values in pairs and caches the second one, like the JDK.
  double next_gaussian() noexcept;

 private:
  // Random.next(bits): advance the LCG once and return its top `bits` bits.
  std::int32_t next_bits(int bits) noexcept;

  std::uint64_t seed_;                       // 48-bit LCG state
  double next_next_gaussian_ = 0.0;          // cached second polar sample
  bool have_next_next_gaussian_ = false;     // is the cached sample valid?
};

}  // namespace learnedindex
