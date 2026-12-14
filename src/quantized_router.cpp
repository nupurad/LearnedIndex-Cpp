// =============================================================================
// quantized_router.cpp — post-training quantisation of the neural router.
// =============================================================================
#include "learnedindex/quantized_router.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "learnedindex/detail/byte_io.h"

namespace learnedindex {

namespace {

// Round the hidden width up to the SIMD kernels' multiple (extra units have
// all-zero weights and contribute exactly 0).
std::size_t padded(std::size_t h) {
  return (h + simd::kMlpPadding - 1) / simd::kMlpPadding * simd::kMlpPadding;
}

// Symmetric per-tensor int8 scale: the largest |w| maps to 127.
double int8_scale(const std::vector<double>& w) {
  double max_abs = 0.0;
  for (const double v : w) max_abs = std::max(max_abs, std::fabs(v));
  return max_abs > 0.0 ? max_abs / 127.0 : 1.0;
}

// round(v / scale), clamped to [-127, 127] (-128 unused: keeps it symmetric).
std::int8_t quantize_int8(double v, double scale) {
  const double q = std::nearbyint(v / scale);
  return static_cast<std::int8_t>(std::clamp(q, -127.0, 127.0));
}

}  // namespace

// ---------------------------------------------------------------------------
// float32 router
// ---------------------------------------------------------------------------
std::string NeuralF32Stage1::name(std::size_t num_stage2, const Config& config) {
  return "NeuralRMI(stage2=" + std::to_string(num_stage2) +
         ",h=" + std::to_string(config.hidden_size) + ",f32)";
}

void NeuralF32Stage1::train(KeyView keys, const Config& config) {
  // Step 1: the same double-precision training as NeuralStage1.
  std::vector<Key> xs;
  std::vector<Position> ys;
  const TwoLayerNeuralNet net = detail::train_neural_router(keys, config, xs, ys);

  // Step 2: narrow every parameter to float32, padding the hidden layer.
  const std::size_t h = net.hidden_size();
  padded_hidden_ = padded(h);
  w1_.assign(padded_hidden_, 0.0f);
  b1_.assign(padded_hidden_, 0.0f);
  w2_.assign(padded_hidden_, 0.0f);
  for (std::size_t j = 0; j < h; ++j) {
    w1_[j] = static_cast<float>(net.w1()[j]);
    b1_[j] = static_cast<float>(net.b1()[j]);
    w2_[j] = static_cast<float>(net.w2()[j]);
  }
  b2_ = static_cast<float>(net.b2());

  // Step 3: normalisation constants stay in double (applied before narrowing).
  input_min_ = net.input_min();
  input_scale_ = net.input_scale();
  output_scale_ = net.output_scale();
}

// ---------------------------------------------------------------------------
// W8A16 router
// ---------------------------------------------------------------------------
std::string NeuralW8A16Stage1::name(std::size_t num_stage2, const Config& config) {
  return "NeuralRMI(stage2=" + std::to_string(num_stage2) +
         ",h=" + std::to_string(config.hidden_size) + ",w8a16)";
}

void NeuralW8A16Stage1::train(KeyView keys, const Config& config) {
  if (config.hidden_size > simd::kMaxW8A16Hidden) {
    throw std::invalid_argument("W8A16 router supports at most " +
                                std::to_string(simd::kMaxW8A16Hidden) + " hidden units");
  }

  // ---- Step 1: train the double-precision network ---------------------------
  std::vector<Key> xs;
  std::vector<Position> ys;
  const TwoLayerNeuralNet net = detail::train_neural_router(keys, config, xs, ys);
  const std::size_t h = net.hidden_size();
  padded_hidden_ = padded(h);
  input_min_ = net.input_min();
  input_scale_ = net.input_scale();
  output_scale_ = net.output_scale();

  // ---- Step 2: layer 1, int8 weights and int32 biases ----------------------
  // Real value of the pre-activation z_j = w1_j * x + b1_j. With
  // w1 = s_w1 * w1q and x = s_x * xq, the product is (s_w1 * s_x) * (w1q * xq),
  // so the bias must be stored at the same scale s_w1 * s_x to be added
  // directly to the integer product.
  const double s_x = 1.0 / kInputOne;
  w1_scale_ = int8_scale(net.w1());
  const double s_z = w1_scale_ * s_x;  // scale of the int32 pre-activation
  w1q_.assign(padded_hidden_, 0);
  b1q_.assign(padded_hidden_, 0);
  for (std::size_t j = 0; j < h; ++j) {
    w1q_[j] = quantize_int8(net.w1()[j], w1_scale_);
    const double bq = std::nearbyint(net.b1()[j] / s_z);
    b1q_[j] = static_cast<std::int32_t>(
        std::clamp(bq, -static_cast<double>(kBiasLimit), static_cast<double>(kBiasLimit)));
  }

  // ---- Step 3: calibrate the hidden activation range ------------------------
  // Run the integer layer 1 over the training sample, and record the largest
  // post-ReLU pre-activation. That value is mapped to 32767, the top of the
  // int16 grid, so the calibrated range uses the full 15 bits.
  std::int64_t z_max = 0;
  for (const Key k : xs) {
    double x = (static_cast<double>(k) - input_min_) * input_scale_;
    x = (x > 0.0) ? (x < 1.0 ? x : 1.0) : 0.0;
    // Same quantisation expression as predict() (see the note there).
    const auto xq =
        static_cast<std::int32_t>(x * kInputOne + 0.5);  // NOLINT(bugprone-incorrect-roundings)
    for (std::size_t j = 0; j < h; ++j) {
      const std::int64_t z = static_cast<std::int64_t>(w1q_[j]) * xq + b1q_[j];
      z_max = std::max(z_max, z);
    }
  }
  // requant: int32 pre-activation -> int16 activation. s_h is the real value
  // of one int16 step. It is derived from the float requant actually used at
  // inference, so dequantisation matches it exactly.
  requant_ =
      z_max > 0
          ? static_cast<float>(static_cast<double>(simd::kHiddenCap) / static_cast<double>(z_max))
          : 1.0f;
  const double s_h = s_z / static_cast<double>(requant_);

  // ---- Step 4: layer 2, int8 weights, int32 accumulator ---------------------
  // acc = sum_j w2q_j * hq_j has scale s_w2 * s_h, and the output bias is
  // stored at that scale too so it is a plain integer add.
  w2_scale_ = int8_scale(net.w2());
  w2q_.assign(padded_hidden_, 0);
  for (std::size_t j = 0; j < h; ++j) w2q_[j] = quantize_int8(net.w2()[j], w2_scale_);
  output_dequant_ = w2_scale_ * s_h;
  b2q_ = static_cast<std::int64_t>(std::nearbyint(net.b2() / output_dequant_));
}

}  // namespace learnedindex

// ---------------------------------------------------------------------------
// Serialisation (Phase 4 model files)
// ---------------------------------------------------------------------------
namespace learnedindex {

namespace {
// A padded hidden width read from a file must be a positive multiple of the
// SIMD padding and small enough for the kernels' accumulators.
void check_padded(detail::ByteReader& in, std::uint64_t padded, std::uint64_t max) {
  if (padded == 0 || padded % simd::kMlpPadding != 0 || padded > max) {
    in.fail("invalid padded hidden size " + std::to_string(padded));
  }
}
}  // namespace

void NeuralF32Stage1::save(detail::ByteWriter& out) const {
  out.put(static_cast<std::uint64_t>(padded_hidden_));
  out.put_array(w1_.data(), padded_hidden_);
  out.put_array(b1_.data(), padded_hidden_);
  out.put_array(w2_.data(), padded_hidden_);
  out.put(b2_);
  out.put(input_min_);
  out.put(input_scale_);
  out.put(output_scale_);
}

void NeuralF32Stage1::load(detail::ByteReader& in) {
  const std::uint64_t p = in.get_count(3 * sizeof(float));
  check_padded(in, p, 1u << 16);
  padded_hidden_ = static_cast<std::size_t>(p);
  w1_.assign(padded_hidden_, 0.0f);
  b1_.assign(padded_hidden_, 0.0f);
  w2_.assign(padded_hidden_, 0.0f);
  in.get_array(w1_.data(), padded_hidden_);
  in.get_array(b1_.data(), padded_hidden_);
  in.get_array(w2_.data(), padded_hidden_);
  b2_ = in.get<float>();
  input_min_ = in.get<double>();
  input_scale_ = in.get<double>();
  output_scale_ = in.get<double>();
}

void NeuralW8A16Stage1::save(detail::ByteWriter& out) const {
  out.put(static_cast<std::uint64_t>(padded_hidden_));
  out.put_array(w1q_.data(), padded_hidden_);
  out.put_array(b1q_.data(), padded_hidden_);
  out.put_array(w2q_.data(), padded_hidden_);
  out.put(b2q_);
  out.put(requant_);
  out.put(output_dequant_);
  out.put(w1_scale_);
  out.put(w2_scale_);
  out.put(input_min_);
  out.put(input_scale_);
  out.put(output_scale_);
}

void NeuralW8A16Stage1::load(detail::ByteReader& in) {
  const std::uint64_t p = in.get_count(2 * sizeof(std::int8_t) + sizeof(std::int32_t));
  check_padded(in, p, simd::kMaxW8A16Hidden);
  padded_hidden_ = static_cast<std::size_t>(p);
  w1q_.assign(padded_hidden_, 0);
  b1q_.assign(padded_hidden_, 0);
  w2q_.assign(padded_hidden_, 0);
  in.get_array(w1q_.data(), padded_hidden_);
  in.get_array(b1q_.data(), padded_hidden_);
  in.get_array(w2q_.data(), padded_hidden_);
  // The int32 overflow guarantees of the kernel rely on these bounds, so a
  // file that violates them is rejected rather than trusted.
  for (std::size_t j = 0; j < padded_hidden_; ++j) {
    if (w1q_[j] < -127 || w2q_[j] < -127) in.fail("int8 weight -128 is not allowed");
    if (b1q_[j] < -kBiasLimit || b1q_[j] > kBiasLimit) in.fail("layer-1 bias out of range");
  }
  b2q_ = in.get<std::int64_t>();
  requant_ = in.get<float>();
  if (!(requant_ > 0.0f) || !std::isfinite(requant_)) in.fail("invalid requantisation scale");
  output_dequant_ = in.get<double>();
  w1_scale_ = in.get<double>();
  w2_scale_ = in.get<double>();
  input_min_ = in.get<double>();
  input_scale_ = in.get<double>();
  output_scale_ = in.get<double>();
}

}  // namespace learnedindex
