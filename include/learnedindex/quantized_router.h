// =============================================================================
// quantized_router.h — reduced-precision stage-1 routers (Phase 2).
//
// Both routers start from the same double-precision network as NeuralStage1
// (same sample, same SGD), then apply post-training quantisation (PTQ):
//
//   NeuralF32Stage1    float32 weights, 4-wide SIMD forward pass.
//
//   NeuralW8A16Stage1  integer inference: int8 weights (per-tensor,
//                      symmetric), a 22-bit fixed-point input, int16 hidden
//                      activations, and int32 accumulators. This is the
//                      "W8A16" scheme common on edge NPUs/DSPs. The only
//                      floating-point steps are input normalisation, one
//                      requantisation multiply per hidden unit, and the
//                      final dequantisation.
//
// Why quantising the router cannot break lookups: the stage-2 models and
// their error bounds are fitted to keys routed by the *deployed* (quantised)
// router, not by the double network it came from. Lower precision can only
// make routing less even, which shows up as larger search windows in
// ErrorStats; it can never make a lookup wrong.
//
// Stage-2 models stay in double. A float32 slope*key loses all precision for
// keys around 1e12 (float has a 24-bit mantissa), and stage-2 is already only
// ~10k x 32 bytes.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "learnedindex/detail/platform.h"
#include "learnedindex/detail/simd.h"
#include "learnedindex/rmi.h"
#include "learnedindex/types.h"

namespace learnedindex {

// -----------------------------------------------------------------------------
// float32 router
// -----------------------------------------------------------------------------
class NeuralF32Stage1 {
 public:
  using Config = NeuralStage1::Config;

  // Trains the double network, then converts its weights to float32 (the
  // hidden layer zero-padded to a multiple of 8 units).
  void train(KeyView keys, const Config& config);

  double predict(Key key) const noexcept {
    // Step 1: normalise in double (keeps the full precision of the int64
    // key), then narrow the result, which lies in ~[0, 1], to float.
    const auto x = static_cast<float>((static_cast<double>(key) - input_min_) * input_scale_);
    // Step 2: SIMD forward pass of the hidden and output layers.
    const float s = simd::relu_mlp_f32(w1_.data(), b1_.data(), w2_.data(), padded_hidden_, x);
    // Step 3: output bias, then back to position units.
    return (static_cast<double>(b2_) + static_cast<double>(s)) * output_scale_;
  }

  std::size_t memory_bytes() const noexcept {
    return sizeof(*this) + (w1_.capacity() + b1_.capacity() + w2_.capacity()) * sizeof(float);
  }

  static std::string name(std::size_t num_stage2, const Config& config);

  // Model-file serialisation (Phase 4).
  void save(detail::ByteWriter& out) const;
  void load(detail::ByteReader& in);

 private:
  AlignedVector<float> w1_, b1_, w2_;  // padded_hidden_ entries each
  float b2_ = 0.0f;
  std::size_t padded_hidden_ = 0;
  double input_min_ = 0.0;
  double input_scale_ = 1.0;
  double output_scale_ = 1.0;
};

// -----------------------------------------------------------------------------
// W8A16 integer router
// -----------------------------------------------------------------------------
class NeuralW8A16Stage1 {
 public:
  using Config = NeuralStage1::Config;

  // Fixed-point input: x in [0, 1] becomes round(x * 2^22). 22 bits leave
  // headroom so that w1q * xq + b1q always fits in int32 (see train()).
  static constexpr int kInputFracBits = 22;
  static constexpr double kInputOne = static_cast<double>(1 << kInputFracBits);
  // b1q is clamped to +/- 2^30, so |w1q * xq| <= 127 * 2^22 plus |b1q| < 2^31.
  static constexpr std::int32_t kBiasLimit = 1 << 30;

  // Trains the double network, quantises it, and calibrates the hidden
  // activation scale on the training sample.
  void train(KeyView keys, const Config& config);

  double predict(Key key) const noexcept {
    // Step 1: normalise in double and clamp to [0, 1] (written so that NaN
    // maps to 0). Keys outside the training range saturate.
    double x = (static_cast<double>(key) - input_min_) * input_scale_;
    x = (x > 0.0) ? (x < 1.0 ? x : 1.0) : 0.0;
    // Step 2: quantise to the 22-bit fixed-point grid (same expression as in
    // calibration, so both agree exactly; x >= 0, so this rounds half up).
    const auto xq =
        static_cast<std::int32_t>(x * kInputOne + 0.5);  // NOLINT(bugprone-incorrect-roundings)
    // Step 3: integer forward pass, giving an int32 accumulator.
    const std::int32_t acc =
        simd::relu_mlp_w8a16(w1q_.data(), b1q_.data(), w2q_.data(), padded_hidden_, xq, requant_);
    // Step 4: add the integer output bias, dequantise, rescale to positions.
    return static_cast<double>(static_cast<std::int64_t>(acc) + b2q_) * output_dequant_ *
           output_scale_;
  }

  std::size_t memory_bytes() const noexcept {
    return sizeof(*this) + w1q_.capacity() * sizeof(std::int8_t) +
           w2q_.capacity() * sizeof(std::int8_t) + b1q_.capacity() * sizeof(std::int32_t);
  }

  static std::string name(std::size_t num_stage2, const Config& config);

  // Model-file serialisation (Phase 4).
  void save(detail::ByteWriter& out) const;
  void load(detail::ByteReader& in);

  // Quantisation parameters, exposed for tests and diagnostics.
  double w1_scale() const noexcept { return w1_scale_; }
  double w2_scale() const noexcept { return w2_scale_; }
  float requant() const noexcept { return requant_; }

 private:
  AlignedVector<std::int8_t> w1q_;   // layer-1 weights, int8
  AlignedVector<std::int32_t> b1q_;  // layer-1 biases at scale w1_scale * 2^-22
  AlignedVector<std::int8_t> w2q_;   // layer-2 weights, int8
  std::int64_t b2q_ = 0;             // output bias at the accumulator's scale
  float requant_ = 1.0f;             // int32 pre-activation -> int16 activation
  double output_dequant_ = 1.0;      // accumulator -> normalised output
  std::size_t padded_hidden_ = 0;
  double w1_scale_ = 1.0;
  double w2_scale_ = 1.0;
  double input_min_ = 0.0;
  double input_scale_ = 1.0;
  double output_scale_ = 1.0;
};

}  // namespace learnedindex
