// =============================================================================
// detail/java_math.h — Java arithmetic semantics, reproduced in C++.
//
// The original project was written in Java. To prove the port is faithful,
// the C++ code reproduces Java's results bit for bit (the tests compare
// against values captured from the Java build). C++ and Java disagree in a
// few places, so this header gives Java's behaviour explicit names:
//
//   * Math.round(double) rounds half *up* (floor(x + 0.5)); std::llround
//     rounds half *away from zero*, so they differ on -2.5.
//   * Casting an out-of-range double to long saturates in Java but is
//     undefined behaviour in C++.
//   * Integer overflow wraps in Java but is undefined behaviour in C++.
// =============================================================================
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace learnedindex::detail {

// 2^63 as a double. This is also the double value of Long.MAX_VALUE in Java,
// because 2^63 - 1 is not representable and rounds up to 2^63.
inline constexpr double kTwoPow63 = 9223372036854775808.0;

// Java's (long) cast of a double: truncate toward zero, saturate at the int64
// limits, and map NaN to 0. Every case is well defined in C++.
inline std::int64_t java_double_to_long(double x) noexcept {
  if (std::isnan(x)) return 0;                                         // Java: NaN -> 0
  if (x >= kTwoPow63) return std::numeric_limits<std::int64_t>::max();  // saturate high
  if (x <= -kTwoPow63) return std::numeric_limits<std::int64_t>::min(); // saturate low
  return static_cast<std::int64_t>(x);                                 // in range: truncate
}

// Java's Math.round(double): floor(x + 0.5) computed without the rounding
// error that literally adding 0.5 would introduce, then a saturating cast.
inline std::int64_t java_round(double x) noexcept {
  if (std::isnan(x)) return 0;
  // Step 1: integer part, rounded toward negative infinity.
  const double floor_x = std::floor(x);
  // Step 2: the fractional part x - floor(x) is exact in double precision,
  // so comparing it with 0.5 decides "round up" without any error.
  const double rounded = (x - floor_x >= 0.5) ? floor_x + 1.0 : floor_x;
  // Step 3: saturating conversion to int64, as Java does.
  return java_double_to_long(rounded);
}

// Reinterpret the bits of an unsigned 32-bit value as signed (two's
// complement). memcpy is the portable, UB-free way to do this before C++20.
inline std::int32_t bits_to_int32(std::uint32_t u) noexcept {
  std::int32_t s;
  std::memcpy(&s, &u, sizeof s);
  return s;
}

// Same as above for 64-bit values.
inline std::int64_t bits_to_int64(std::uint64_t u) noexcept {
  std::int64_t s;
  std::memcpy(&s, &u, sizeof s);
  return s;
}

// Java's `a - b` on longs: wraps on overflow instead of being undefined.
inline std::int64_t wrapping_sub(std::int64_t a, std::int64_t b) noexcept {
  return bits_to_int64(static_cast<std::uint64_t>(a) - static_cast<std::uint64_t>(b));
}

// Java's `a + b` on longs: wraps on overflow instead of being undefined.
inline std::int64_t wrapping_add(std::int64_t a, std::int64_t b) noexcept {
  return bits_to_int64(static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b));
}

// Java's Math.floorMod(long x, long y) for y > 0: a remainder that is always
// in [0, y), unlike C++'s `%` which keeps the sign of x.
inline std::int64_t floor_mod(std::int64_t x, std::int64_t y) noexcept {
  const std::int64_t r = x % y;      // sign follows x (C++ truncating division)
  return (r < 0) ? r + y : r;        // shift negative remainders into [0, y)
}

}  // namespace learnedindex::detail
