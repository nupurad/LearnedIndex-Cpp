// =============================================================================
// fdlibm.cpp — C++ port of fdlibm 5.3 e_log.c and e_exp.c.
//
// Original notice (preserved as its licence requires):
//   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//   Developed at SunSoft, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this software is freely
//   granted, provided that this notice is preserved.
//
// The only changes from the C original: the __HI/__LO word macros are
// replaced by memcpy-based helpers (no type-punning UB), and the signed and
// unsigned word types are spelled out explicitly.
// =============================================================================
#include "learnedindex/detail/fdlibm.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace learnedindex::detail {

namespace {

// Raw 64-bit pattern of a double, and back.
std::uint64_t bits_of(double x) noexcept {
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}
double from_bits(std::uint64_t u) noexcept {
  double x;
  std::memcpy(&x, &u, sizeof x);
  return x;
}
// High 32 bits (sign, exponent, top 20 mantissa bits), unsigned.
std::uint32_t hi_word(double x) noexcept { return static_cast<std::uint32_t>(bits_of(x) >> 32); }
// Low 32 bits of the mantissa.
std::uint32_t lo_word(double x) noexcept {
  return static_cast<std::uint32_t>(bits_of(x) & 0xffffffffULL);
}
// High word reinterpreted as a signed int, as fdlibm's `int hx = __HI(x)` does.
std::int32_t hi_word_signed(double x) noexcept {
  const std::uint32_t u = hi_word(x);
  std::int32_t s;
  std::memcpy(&s, &u, sizeof s);
  return s;
}
// Replace the high word of x.
double with_hi_word(double x, std::uint32_t hi) noexcept {
  return from_bits((static_cast<std::uint64_t>(hi) << 32) | lo_word(x));
}

}  // namespace

// -----------------------------------------------------------------------------
// log(x)
// Method: reduce x = 2^k * (1 + f) with sqrt(2)/2 < 1 + f < sqrt(2), then
// log(1 + f) = f - s*(f - R), where s = f/(2 + f) and R is a minimax
// polynomial in s^2. Finally log(x) = k*ln2 + log(1 + f), with ln2 split into
// hi + lo parts so that k*ln2_hi is exact.
// -----------------------------------------------------------------------------
double fdlibm_log(double x) noexcept {
  constexpr double ln2_hi = 6.93147180369123816490e-01;  // 3fe62e42 fee00000
  constexpr double ln2_lo = 1.90821492927058770002e-10;  // 3dea39ef 35793c76
  constexpr double two54 = 1.80143985094819840000e+16;   // 43500000 00000000
  constexpr double Lg1 = 6.666666666666735130e-01;       // 3FE55555 55555593
  constexpr double Lg2 = 3.999999999940941908e-01;       // 3FD99999 9997FA04
  constexpr double Lg3 = 2.857142874366239149e-01;       // 3FD24924 94229359
  constexpr double Lg4 = 2.222219843214978396e-01;       // 3FCC71C5 1D8E78AF
  constexpr double Lg5 = 1.818357216161805012e-01;       // 3FC74664 96CB03DE
  constexpr double Lg6 = 1.531383769920937332e-01;       // 3FC39A09 D078C69F
  constexpr double Lg7 = 1.479819860511658591e-01;       // 3FC2F112 DF3E5244

  std::int32_t hx = hi_word_signed(x);
  const std::uint32_t lx = lo_word(x);
  std::int32_t k = 0;

  // Special cases: zero, negative, subnormal, inf/NaN.
  if (hx < 0x00100000) {                          // x < 2^-1022
    if (((static_cast<std::uint32_t>(hx) & 0x7fffffffU) | lx) == 0) {
      return -std::numeric_limits<double>::infinity();  // log(+-0) = -inf
    }
    if (hx < 0) return std::numeric_limits<double>::quiet_NaN();  // log(neg) = NaN
    k -= 54;                                      // subnormal: scale up
    x *= two54;
    hx = hi_word_signed(x);
  }
  if (hx >= 0x7ff00000) return x + x;             // inf or NaN

  // Split off the binary exponent k, and normalise x into [sqrt(2)/2, sqrt(2)).
  k += (hx >> 20) - 1023;
  hx &= 0x000fffff;
  const std::int32_t i = (hx + 0x95f64) & 0x100000;
  x = with_hi_word(x, static_cast<std::uint32_t>(hx | (i ^ 0x3ff00000)));  // x or x/2
  k += (i >> 20);
  const double f = x - 1.0;

  // |f| < 2^-20: a short Taylor series is enough.
  if ((0x000fffff & (2 + hx)) < 3) {
    if (f == 0.0) {
      if (k == 0) return 0.0;
      const double dk = static_cast<double>(k);
      return dk * ln2_hi + dk * ln2_lo;
    }
    const double R = f * f * (0.5 - 0.33333333333333333 * f);
    if (k == 0) return f - R;
    const double dk = static_cast<double>(k);
    return dk * ln2_hi - ((R - dk * ln2_lo) - f);
  }

  // General case: rational approximation in s = f / (2 + f).
  const double s = f / (2.0 + f);
  const double dk = static_cast<double>(k);
  const double z = s * s;
  std::int32_t ii = hx - 0x6147a;
  const double w = z * z;
  const std::int32_t j = 0x6b851 - hx;
  const double t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
  const double t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
  ii |= j;
  const double R = t2 + t1;
  if (ii > 0) {
    const double hfsq = 0.5 * f * f;
    if (k == 0) return f - (hfsq - s * (hfsq + R));
    return dk * ln2_hi - ((hfsq - (s * (hfsq + R) + dk * ln2_lo)) - f);
  }
  if (k == 0) return f - s * (f - R);
  return dk * ln2_hi - ((s * (f - R) - dk * ln2_lo) - f);
}

// -----------------------------------------------------------------------------
// exp(x)
// Method: reduce x = k*ln2 + r with |r| <= 0.5*ln2, approximate exp(r) with a
// degree-5 minimax rational function, then scale by 2^k by adding k to the
// exponent field directly.
// -----------------------------------------------------------------------------
double fdlibm_exp(double x) noexcept {
  constexpr double one = 1.0;
  constexpr double halF[2] = {0.5, -0.5};
  constexpr double huge = 1.0e+300;
  constexpr double twom1000 = 9.33263618503218878990e-302;      // 2^-1000
  constexpr double o_threshold = 7.09782712893383973096e+02;    // 0x40862E42 FEFA39EF
  constexpr double u_threshold = -7.45133219101941108420e+02;   // 0xc0874910 D52D3051
  constexpr double ln2HI[2] = {6.93147180369123816490e-01, -6.93147180369123816490e-01};
  constexpr double ln2LO[2] = {1.90821492927058770002e-10, -1.90821492927058770002e-10};
  constexpr double invln2 = 1.44269504088896338700e+00;         // 0x3ff71547 652b82fe
  constexpr double P1 = 1.66666666666666019037e-01;             // 0x3FC55555 5555553E
  constexpr double P2 = -2.77777777770155933842e-03;            // 0xBF66C16C 16BEBD93
  constexpr double P3 = 6.61375632143793436117e-05;             // 0x3F11566A AF25DE2C
  constexpr double P4 = -1.65339022054652515390e-06;            // 0xBEBBBD41 C5D26BF1
  constexpr double P5 = 4.13813679705723846039e-08;             // 0x3E663769 72BEA4D0

  double hi = 0.0;
  double lo = 0.0;
  std::int32_t k = 0;

  std::uint32_t hx = hi_word(x);
  const std::size_t xsb = (hx >> 31) & 1U;  // sign bit of x
  hx &= 0x7fffffffU;                        // high word of |x|

  // Non-finite and out-of-range arguments.
  if (hx >= 0x40862E42U) {                  // |x| >= 709.78...
    if (hx >= 0x7ff00000U) {
      if (((hx & 0xfffffU) | lo_word(x)) != 0) return x + x;  // NaN
      return (xsb == 0) ? x : 0.0;                            // exp(+-inf) = {inf, 0}
    }
    if (x > o_threshold) return huge * huge;            // overflow -> inf
    if (x < u_threshold) return twom1000 * twom1000;    // underflow -> 0
  }

  // Argument reduction: x = k*ln2 + (hi - lo).
  if (hx > 0x3fd62e42U) {                   // |x| > 0.5 ln2
    if (hx < 0x3FF0A2B2U) {                 // and |x| < 1.5 ln2
      hi = x - ln2HI[xsb];
      lo = ln2LO[xsb];
      k = 1 - static_cast<std::int32_t>(xsb) - static_cast<std::int32_t>(xsb);
    } else {
      k = static_cast<std::int32_t>(invln2 * x + halF[xsb]);
      const double t = static_cast<double>(k);
      hi = x - t * ln2HI[0];                // t*ln2HI is exact here
      lo = t * ln2LO[0];
    }
    x = hi - lo;
  } else if (hx < 0x3e300000U) {            // |x| < 2^-28
    if (huge + x > one) return one + x;     // exp(tiny) = 1 + tiny (inexact)
  } else {
    k = 0;
  }

  // x is now in the primary range; evaluate the rational approximation.
  const double t = x * x;
  const double c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
  if (k == 0) return one - ((x * c) / (c - 2.0) - x);
  const double y = one - ((lo - (x * c) / (2.0 - c)) - hi);

  // Scale by 2^k by adding k to the exponent field.
  if (k >= -1021) {
    return with_hi_word(y, hi_word(y) + (static_cast<std::uint32_t>(k) << 20));
  }
  return with_hi_word(y, hi_word(y) + (static_cast<std::uint32_t>(k + 1000) << 20)) * twom1000;
}

}  // namespace learnedindex::detail
