// =============================================================================
// java_random.cpp — bit-exact port of java.util.Random (same algorithm in JDK 8-21).
// =============================================================================
#include "learnedindex/java_random.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "learnedindex/detail/fdlibm.h"
#include "learnedindex/detail/java_math.h"

namespace learnedindex {

namespace {
// Constants of the JDK's 48-bit linear congruential generator.
constexpr std::uint64_t kMultiplier = 0x5DEECE66DULL;
constexpr std::uint64_t kAddend = 0xBULL;
constexpr std::uint64_t kMask = (std::uint64_t{1} << 48) - 1;  // keep 48 bits
// 2^-53: scales a 53-bit integer into [0, 1).
constexpr double kDoubleUnit = 0x1.0p-53;
}  // namespace

JavaRandom::JavaRandom(std::int64_t seed) noexcept
    // Java's initialScramble: XOR with the multiplier, keep the low 48 bits.
    : seed_((static_cast<std::uint64_t>(seed) ^ kMultiplier) & kMask) {}

std::int32_t JavaRandom::next_bits(int bits) noexcept {
  // Step 1: advance the LCG. Unsigned arithmetic wraps mod 2^64, and the mask
  // then reduces mod 2^48, which is exactly Java's (signed, wrapping) math.
  seed_ = (seed_ * kMultiplier + kAddend) & kMask;
  // Step 2: return the top `bits` of the 48-bit state. For bits == 32 the
  // value can exceed INT32_MAX; Java's (int) cast wraps it to negative, and
  // bits_to_int32 reproduces that without undefined behaviour.
  const auto top = static_cast<std::uint32_t>(seed_ >> (48 - bits));
  return detail::bits_to_int32(top);
}

std::int32_t JavaRandom::next_int() noexcept { return next_bits(32); }

std::int32_t JavaRandom::next_int(std::int32_t bound) {
  if (bound <= 0) throw std::invalid_argument("JavaRandom::next_int: bound must be positive");

  // Draw 31 random bits (a non-negative int).
  std::int32_t r = next_bits(31);
  const std::int32_t m = bound - 1;

  if ((bound & m) == 0) {
    // Power-of-two bound: take the high bits by multiplying, which avoids the
    // poor low-order bits of an LCG.
    return static_cast<std::int32_t>(
        (static_cast<std::int64_t>(bound) * static_cast<std::int64_t>(r)) >> 31);
  }

  // General bound: rejection sampling. A draw u is rejected when it falls in
  // the last, incomplete copy of [0, bound), which would bias the result.
  // Java detects that with int overflow (u - r + m < 0); here the sum is done
  // in 64 bits and compared with INT32_MAX.
  for (std::int32_t u = r;; u = next_bits(31)) {
    r = u % bound;
    const std::int64_t probe = static_cast<std::int64_t>(u) - r + m;
    if (probe <= std::numeric_limits<std::int32_t>::max()) break;  // accepted
  }
  return r;
}

std::int64_t JavaRandom::next_long() noexcept {
  // Java: ((long) next(32) << 32) + next(32), both halves sign-extended.
  // Unsigned math reproduces the wrap-around of the signed addition.
  const auto hi = static_cast<std::uint64_t>(static_cast<std::int64_t>(next_bits(32)));
  const auto lo = static_cast<std::uint64_t>(static_cast<std::int64_t>(next_bits(32)));
  return detail::bits_to_int64((hi << 32) + lo);
}

double JavaRandom::next_double() noexcept {
  // 26 + 27 = 53 random bits, which is a double's full mantissa precision.
  const std::int64_t hi = next_bits(26);
  const std::int64_t lo = next_bits(27);
  return static_cast<double>((hi << 27) + lo) * kDoubleUnit;
}

double JavaRandom::next_gaussian() noexcept {
  // The polar method makes two samples at a time; return the cached one first.
  if (have_next_next_gaussian_) {
    have_next_next_gaussian_ = false;
    return next_next_gaussian_;
  }
  // Step 1: pick a uniform point (v1, v2) inside the unit circle, excluding
  // the origin.
  double v1 = 0.0;
  double v2 = 0.0;
  double s = 0.0;
  do {
    v1 = 2 * next_double() - 1;  // uniform in (-1, 1)
    v2 = 2 * next_double() - 1;
    s = v1 * v1 + v2 * v2;
  } while (s >= 1 || s == 0);
  // Step 2: the Marsaglia transform turns that point into two independent
  // standard-normal samples. The JDK specifies StrictMath.log here, so the
  // fdlibm port is used rather than std::log (they differ in the last bit
  // for ~7% of inputs). sqrt is correctly rounded everywhere, so std::sqrt
  // already matches StrictMath.sqrt.
  const double multiplier = std::sqrt(-2 * detail::fdlibm_log(s) / s);
  next_next_gaussian_ = v2 * multiplier;
  have_next_next_gaussian_ = true;
  return v1 * multiplier;
}

}  // namespace learnedindex
