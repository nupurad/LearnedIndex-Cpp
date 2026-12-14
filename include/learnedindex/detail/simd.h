// =============================================================================
// detail/simd.h — the SIMD kernels behind the Phase-2 indexes.
//
// The instruction set is chosen at COMPILE time:
//   * AArch64 (every ARMv8-A core, including Snapdragon and Android
//     arm64-v8a): NEON is part of the baseline ISA, so it is always on.
//   * x86-64: AVX2 kernels are used when the code is compiled with -mavx2
//     (CMake option LEARNEDINDEX_ENABLE_AVX2). Otherwise scalar.
//   * LEARNEDINDEX_FORCE_SCALAR (CMake option) disables intrinsics
//     everywhere, so the benchmark can measure what SIMD buys.
//
// Every kernel has a plain-C++ reference in namespace `scalar`, which is
// always compiled. The SIMD versions are written to return *bit-identical*
// results to their scalar references (same lane structure, same summation
// order, same rounding), and the tests check that. As a result, a model
// trained in a scalar build routes keys exactly like one trained with NEON.
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "learnedindex/types.h"

#if defined(LEARNEDINDEX_FORCE_SCALAR)
#define LEARNEDINDEX_SIMD_SCALAR 1
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#define LEARNEDINDEX_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__)
#define LEARNEDINDEX_SIMD_AVX2 1
#include <immintrin.h>
#else
#define LEARNEDINDEX_SIMD_SCALAR 1
#endif

namespace learnedindex::simd {

// Human-readable name of the kernel set compiled into this build.
constexpr const char* isa_name() noexcept {
#if defined(LEARNEDINDEX_SIMD_NEON)
  return "NEON (AArch64)";
#elif defined(LEARNEDINDEX_SIMD_AVX2)
  return "AVX2 (x86-64)";
#elif defined(LEARNEDINDEX_FORCE_SCALAR)
  return "scalar (forced)";
#else
  return "scalar";
#endif
}

// Hidden-layer widths passed to the MLP kernels must be a multiple of this
// (callers pad with zero-weight units, which contribute exactly 0).
inline constexpr std::size_t kMlpPadding = 8;

// Largest hidden width for which the W8A16 int32 accumulator provably cannot
// overflow: 512 * 127 * 32767 < 2^31.
inline constexpr std::size_t kMaxW8A16Hidden = 512;

// Largest value of a requantised hidden activation (int16, non-negative).
inline constexpr float kHiddenCap = 32767.0f;

// =============================================================================
// Scalar reference kernels
// =============================================================================
namespace scalar {

// Number of keys[0, n) strictly less than q. For a sorted range this equals
// the lower_bound offset of q.
inline std::size_t count_less(const Key* keys, std::size_t n, Key q) noexcept {
  std::size_t c = 0;
  for (std::size_t i = 0; i < n; ++i) c += static_cast<std::size_t>(keys[i] < q);
  return c;
}

// float32 ReLU MLP with one input and one output (bias b2 excluded):
//     sum_j w2[j] * max(0, w1[j] * x + b1[j])
// Accumulated in 4 interleaved lanes (unit j goes to lane j % 4) and reduced
// as (l0 + l1) + (l2 + l3), which is exactly what the 4-wide SIMD
// versions do. Floating-point addition is not associative, so the order
// is part of the contract.
inline float relu_mlp_f32(const float* w1, const float* b1, const float* w2, std::size_t h,
                          float x) noexcept {
  float lane[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::size_t j = 0; j < h; ++j) {
    const float z = w1[j] * x + b1[j];      // pre-activation (no FMA: fp-contract=off)
    const float r = z > 0.0f ? z : 0.0f;    // ReLU
    lane[j % 4] = lane[j % 4] + w2[j] * r;  // accumulate into this unit's lane
  }
  return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

// Integer W8A16 ReLU MLP (bias b2 excluded). Returns the int32 accumulator
//     sum_j w2q[j] * hq[j]
// where, for each hidden unit j:
//     z    = w1q[j] * xq + b1q[j]                     (int32, cannot overflow)
//     hq   = round_half_even(min(max(z,0) * requant, 32767))  (int16 range)
// Integer addition is associative, so any SIMD order gives the same result;
// the only floating-point step (requantisation) is lane-independent and uses
// round-to-nearest-even, exactly like the NEON/AVX2 convert instructions.
inline std::int32_t relu_mlp_w8a16(const std::int8_t* w1q, const std::int32_t* b1q,
                                   const std::int8_t* w2q, std::size_t h, std::int32_t xq,
                                   float requant) noexcept {
  std::int32_t acc = 0;
  for (std::size_t j = 0; j < h; ++j) {
    std::int32_t z = static_cast<std::int32_t>(w1q[j]) * xq + b1q[j];  // layer 1, int32
    if (z < 0) z = 0;                                                  // ReLU
    float f = static_cast<float>(z) * requant;                         // rescale to int16 grid
    if (f > kHiddenCap) f = kHiddenCap;                                // saturate
    const auto hq = static_cast<std::int32_t>(std::nearbyint(f));      // ties-to-even
    acc += static_cast<std::int32_t>(w2q[j]) * hq;                     // layer 2, int32
  }
  return acc;
}

}  // namespace scalar

// =============================================================================
// Dispatching kernels (compile-time selected)
// =============================================================================

// Number of keys < q among exactly 16 consecutive keys (one S+tree node).
inline std::size_t count_less_16(const Key* keys, Key q) noexcept {
#if defined(LEARNEDINDEX_SIMD_NEON)
  // 8 x (2 lanes): compare, and turn each all-ones "true" lane (-1) into a
  // +1 by subtracting it from a running counter. Two counters break the
  // dependency chain so consecutive compares can issue in parallel.
  const int64x2_t vq = vdupq_n_s64(q);
  int64x2_t c0 = vdupq_n_s64(0);
  int64x2_t c1 = vdupq_n_s64(0);
  for (std::size_t i = 0; i < 16; i += 4) {
    const uint64x2_t lt0 = vcltq_s64(vld1q_s64(keys + i), vq);
    const uint64x2_t lt1 = vcltq_s64(vld1q_s64(keys + i + 2), vq);
    c0 = vsubq_s64(c0, vreinterpretq_s64_u64(lt0));
    c1 = vsubq_s64(c1, vreinterpretq_s64_u64(lt1));
  }
  return static_cast<std::size_t>(vaddvq_s64(vaddq_s64(c0, c1)));
#elif defined(LEARNEDINDEX_SIMD_AVX2)
  // 4 x (4 lanes): q > key per lane, packed into a 4-bit mask, popcounted.
  const __m256i vq = _mm256_set1_epi64x(q);
  int total = 0;
  for (std::size_t i = 0; i < 16; i += 4) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + i));
    const __m256i gt = _mm256_cmpgt_epi64(vq, v);
    total += __builtin_popcount(static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(gt))));
  }
  return static_cast<std::size_t>(total);
#else
  return scalar::count_less(keys, 16, q);
#endif
}

// Number of keys < q in keys[0, n), for any n (used for small RMI windows).
inline std::size_t count_less(const Key* keys, std::size_t n, Key q) noexcept {
#if defined(LEARNEDINDEX_SIMD_NEON)
  const int64x2_t vq = vdupq_n_s64(q);
  int64x2_t c = vdupq_n_s64(0);
  std::size_t i = 0;
  for (; i + 2 <= n; i += 2) {  // 2 keys per 128-bit vector
    c = vsubq_s64(c, vreinterpretq_s64_u64(vcltq_s64(vld1q_s64(keys + i), vq)));
  }
  std::size_t total = static_cast<std::size_t>(vaddvq_s64(c));
  if (i < n) total += static_cast<std::size_t>(keys[i] < q);  // odd tail
  return total;
#elif defined(LEARNEDINDEX_SIMD_AVX2)
  const __m256i vq = _mm256_set1_epi64x(q);
  int total = 0;
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {  // 4 keys per 256-bit vector
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + i));
    total += __builtin_popcount(
        static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(vq, v)))));
  }
  return static_cast<std::size_t>(total) + scalar::count_less(keys + i, n - i, q);
#else
  return scalar::count_less(keys, n, q);
#endif
}

// float32 MLP (see scalar::relu_mlp_f32). h must be a multiple of 8.
inline float relu_mlp_f32(const float* w1, const float* b1, const float* w2, std::size_t h,
                          float x) noexcept {
#if defined(LEARNEDINDEX_SIMD_NEON)
  const float32x4_t vx = vdupq_n_f32(x);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (std::size_t j = 0; j < h; j += 4) {
    // Separate multiply and add (not vfmaq) to match the scalar rounding.
    const float32x4_t z = vaddq_f32(vmulq_f32(vld1q_f32(w1 + j), vx), vld1q_f32(b1 + j));
    const float32x4_t r = vmaxq_f32(z, zero);
    acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(w2 + j), r));
  }
  // Explicit (l0 + l1) + (l2 + l3) reduction, matching the scalar reference.
  return (vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 1)) +
         (vgetq_lane_f32(acc, 2) + vgetq_lane_f32(acc, 3));
#elif defined(LEARNEDINDEX_SIMD_AVX2)
  // 4-wide SSE is used on purpose (rather than 8-wide AVX) to keep the
  // 4-lane summation order shared with NEON and the scalar reference.
  const __m128 vx = _mm_set1_ps(x);
  const __m128 zero = _mm_setzero_ps();
  __m128 acc = _mm_setzero_ps();
  for (std::size_t j = 0; j < h; j += 4) {
    const __m128 z = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(w1 + j), vx), _mm_loadu_ps(b1 + j));
    const __m128 r = _mm_max_ps(z, zero);  // returns +0 for z = -0, like the scalar ternary
    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(w2 + j), r));
  }
  alignas(16) float lane[4];
  _mm_store_ps(lane, acc);
  return (lane[0] + lane[1]) + (lane[2] + lane[3]);
#else
  return scalar::relu_mlp_f32(w1, b1, w2, h, x);
#endif
}

// Integer W8A16 MLP (see scalar::relu_mlp_w8a16). h must be a multiple of 8.
inline std::int32_t relu_mlp_w8a16(const std::int8_t* w1q, const std::int32_t* b1q,
                                   const std::int8_t* w2q, std::size_t h, std::int32_t xq,
                                   float requant) noexcept {
#if defined(LEARNEDINDEX_SIMD_NEON)
  const int32x4_t vx = vdupq_n_s32(xq);
  const int32x4_t izero = vdupq_n_s32(0);
  const float32x4_t vm = vdupq_n_f32(requant);
  const float32x4_t cap = vdupq_n_f32(kHiddenCap);
  int32x4_t acc = vdupq_n_s32(0);
  for (std::size_t j = 0; j < h; j += 8) {
    // Widen 8 int8 weights -> int16 -> two int32x4 halves.
    const int16x8_t w1 = vmovl_s8(vld1_s8(w1q + j));
    const int32x4_t w1_lo = vmovl_s16(vget_low_s16(w1));
    const int32x4_t w1_hi = vmovl_s16(vget_high_s16(w1));
    // Layer 1: z = b1 + w1 * x, then ReLU.
    const int32x4_t z_lo = vmaxq_s32(vmlaq_s32(vld1q_s32(b1q + j), w1_lo, vx), izero);
    const int32x4_t z_hi = vmaxq_s32(vmlaq_s32(vld1q_s32(b1q + j + 4), w1_hi, vx), izero);
    // Requantise to the int16 activation grid: convert, scale, saturate,
    // round to nearest-even (FCVTNS).
    const int32x4_t h_lo = vcvtnq_s32_f32(vminq_f32(vmulq_f32(vcvtq_f32_s32(z_lo), vm), cap));
    const int32x4_t h_hi = vcvtnq_s32_f32(vminq_f32(vmulq_f32(vcvtq_f32_s32(z_hi), vm), cap));
    const int16x8_t h16 = vcombine_s16(vmovn_s32(h_lo), vmovn_s32(h_hi));
    // Layer 2: widening int16 x int16 -> int32 multiply-accumulate (SMLAL).
    const int16x8_t w2 = vmovl_s8(vld1_s8(w2q + j));
    acc = vmlal_s16(acc, vget_low_s16(h16), vget_low_s16(w2));
    acc = vmlal_high_s16(acc, h16, w2);
  }
  return vaddvq_s32(acc);
#elif defined(LEARNEDINDEX_SIMD_AVX2)
  const __m256i vx = _mm256_set1_epi32(xq);
  const __m256i izero = _mm256_setzero_si256();
  const __m256 vm = _mm256_set1_ps(requant);
  const __m256 cap = _mm256_set1_ps(kHiddenCap);
  __m256i acc = _mm256_setzero_si256();
  for (std::size_t j = 0; j < h; j += 8) {
    // Sign-extend 8 int8 weights straight to 8 int32 lanes.
    const __m256i w1 =
        _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1q + j)));
    __m256i z = _mm256_add_epi32(_mm256_mullo_epi32(w1, vx),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1q + j)));
    z = _mm256_max_epi32(z, izero);
    // cvtps_epi32 rounds with the MXCSR mode: round-to-nearest-even by default.
    const __m256i hq =
        _mm256_cvtps_epi32(_mm256_min_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(z), vm), cap));
    const __m256i w2 =
        _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w2q + j)));
    acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(w2, hq));
  }
  // Horizontal sum of 8 int32 lanes (order is irrelevant for integers).
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
#else
  return scalar::relu_mlp_w8a16(w1q, b1q, w2q, h, xq, requant);
#endif
}

}  // namespace learnedindex::simd
