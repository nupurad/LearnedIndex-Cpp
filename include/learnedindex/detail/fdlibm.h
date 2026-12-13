// =============================================================================
// detail/fdlibm.h — Java's StrictMath.log and StrictMath.exp, reproduced.
//
// java.util.Random.nextGaussian() is specified to use StrictMath.log, which
// is the fdlibm algorithm. glibc's std::log is a *different* (also accurate)
// algorithm: on 1M random inputs the two differ in the last bit about 7% of
// the time, which was enough to change ~3% of generated gaussians. To make
// the lognormal dataset bit-identical to the Java one, the library uses
// these ports of fdlibm 5.3 (e_log.c, e_exp.c) instead of <cmath>.
//
// Both functions only run while generating data, never on a lookup path.
// =============================================================================
#pragma once

namespace learnedindex::detail {

// fdlibm __ieee754_log: natural logarithm, identical to Java StrictMath.log.
double fdlibm_log(double x) noexcept;

// fdlibm __ieee754_exp: e^x, identical to Java StrictMath.exp (and to
// Math.exp on JVMs without an exp intrinsic, such as HotSpot on AArch64).
double fdlibm_exp(double x) noexcept;

}  // namespace learnedindex::detail
