// =============================================================================
// Bit-exactness of JavaRandom and the Java-semantics helpers. Every expected
// value was printed by the real java.util.Random / java.lang.Math (OpenJDK 11).
// =============================================================================
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "golden.h"
#include "learnedindex/detail/fdlibm.h"
#include "learnedindex/detail/java_math.h"
#include "learnedindex/java_random.h"

namespace li = learnedindex;
using li::test::double_bits;

TEST(JavaRandom, MatchesJdkSequenceForSeed42) {
  // One generator, consumed in the same order as the Java capture program.
  li::JavaRandom r(42);
  EXPECT_EQ(r.next_int(), -1170105035);
  EXPECT_EQ(r.next_long(), 1008396158678580193LL);
  EXPECT_EQ(double_bits(r.next_double()), 4587069603011894896LL);
  EXPECT_EQ(r.next_int(100), 25);                    // general bound (rejection path)
  EXPECT_EQ(r.next_int(16), 4);                      // power-of-two bound (multiply path)
  EXPECT_EQ(r.next_int(1'500'000'000), 1429255519);  // large bound (rejections likely)

  // Gaussians come in polar-method pairs; five draws cover the cached path.
  const std::int64_t expected_gauss[] = {-4617305470574960102LL, -4631177998454507738LL,
                                         -4616680517925923556LL, 4609529804034798891LL,
                                         -4615460893785225926LL};
  for (const std::int64_t bits : expected_gauss) EXPECT_EQ(double_bits(r.next_gaussian()), bits);
}

TEST(JavaRandom, OneMillionGaussiansMatchJdk) {
  // Hash of one million gaussians from seed 0xC0FFEE. This checks that
  // std::log / std::sqrt agree with Java's StrictMath at every bit, so the
  // lognormal dataset is reproduced exactly.
  li::JavaRandom r(0xC0FFEE);
  std::uint64_t h = 0;
  for (int i = 0; i < 1'000'000; ++i) {
    h = h * 31 + static_cast<std::uint64_t>(double_bits(r.next_gaussian()));
  }
  std::int64_t signed_h;
  std::memcpy(&signed_h, &h, sizeof signed_h);
  EXPECT_EQ(signed_h, 8970771507428915354LL);
}

TEST(JavaRandom, RejectsNonPositiveBound) {
  li::JavaRandom r(1);
  EXPECT_THROW(r.next_int(0), std::invalid_argument);
  EXPECT_THROW(r.next_int(-5), std::invalid_argument);
}

TEST(JavaMath, RoundMatchesJavaMathRound) {
  using li::detail::java_round;
  EXPECT_EQ(java_round(-2.5), -2);  // half rounds up, toward +inf (llround gives -3)
  EXPECT_EQ(java_round(2.5), 3);
  EXPECT_EQ(java_round(0.49999999999999994), 0);  // the classic floor(x+0.5) trap
  EXPECT_EQ(java_round(-0.5), 0);
  EXPECT_EQ(java_round(1e300), std::numeric_limits<std::int64_t>::max());  // saturates
  EXPECT_EQ(java_round(-1e300), std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(java_round(std::numeric_limits<double>::quiet_NaN()), 0);
}

TEST(JavaMath, FloorModMatchesJava) {
  EXPECT_EQ(li::detail::floor_mod(-7, 3), 2);
  EXPECT_EQ(li::detail::floor_mod(std::numeric_limits<std::int64_t>::min(), 1'000'000'000'000LL),
            963145224192LL);
}

TEST(Fdlibm, LogAndExpMatchJavaStrictMath) {
  // 1M inputs each, hashed. log covers every non-negative bit pattern
  // (subnormals, inf, NaN), and exp covers [-750, 750) including overflow and
  // underflow. Expected hashes come from StrictMath.log / StrictMath.exp.
  li::JavaRandom r(2024);
  std::uint64_t hl = 0;
  std::uint64_t he = 0;
  for (int i = 0; i < 1'000'000; ++i) {
    const auto bits = static_cast<std::uint64_t>(r.next_long()) & 0x7fffffffffffffffULL;
    double xl;
    std::memcpy(&xl, &bits, sizeof xl);
    const double xe = r.next_double() * 1500.0 - 750.0;
    hl = hl * 31 + static_cast<std::uint64_t>(double_bits(li::detail::fdlibm_log(xl)));
    he = he * 31 + static_cast<std::uint64_t>(double_bits(li::detail::fdlibm_exp(xe)));
  }
  std::int64_t shl;
  std::int64_t she;
  std::memcpy(&shl, &hl, sizeof shl);
  std::memcpy(&she, &he, sizeof she);
  EXPECT_EQ(shl, -7611509228238268781LL);
  EXPECT_EQ(she, 1096384322746104883LL);
}
