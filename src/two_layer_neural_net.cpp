// =============================================================================
// two_layer_neural_net.cpp — initialisation and hand-written SGD backprop.
// =============================================================================
#include "learnedindex/two_layer_neural_net.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "learnedindex/detail/java_math.h"
#include "learnedindex/java_random.h"

namespace learnedindex {

TwoLayerNeuralNet::TwoLayerNeuralNet(std::size_t hidden_size, std::int64_t seed)
    : hidden_size_(hidden_size),
      w1_(hidden_size),
      b1_(hidden_size),
      w2_(hidden_size) {
  if (hidden_size < 1) throw std::invalid_argument("hidden_size must be >= 1");

  // He initialisation, the standard choice for ReLU layers. The input layer
  // has fan-in 1, so its std is sqrt(2); the output layer has fan-in H, so
  // its std is sqrt(2 / H). Biases start at zero. Draws are interleaved
  // w1[0], w2[0], w1[1], ... exactly as in the Java code.
  JavaRandom rng(seed);
  const double he_std_in = std::sqrt(2.0);
  const double he_std_out = std::sqrt(2.0 / static_cast<double>(hidden_size));
  for (std::size_t j = 0; j < hidden_size; ++j) {
    w1_[j] = rng.next_gaussian() * he_std_in;
    b1_[j] = 0.0;
    w2_[j] = rng.next_gaussian() * he_std_out;
  }
}

void TwoLayerNeuralNet::train(const Key* xs, const Position* ys, std::size_t n, int epochs,
                              std::size_t batch_size, double learning_rate,
                              std::int64_t seed) {
  if (n == 0) throw std::invalid_argument("train: need at least one sample");
  if (batch_size == 0) throw std::invalid_argument("train: batch_size must be >= 1");
  if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("train: too many samples");
  }
  const std::size_t h = hidden_size_;

  // ---- Step 1: normalisation constants -------------------------------------
  // Map keys into [0, 1] and positions into [0, 1] so that weights, gradients
  // and the learning rate all work on a scale near 1.
  const auto [min_key_it, max_key_it] = std::minmax_element(xs, xs + n);
  const auto [min_pos_it, max_pos_it] = std::minmax_element(ys, ys + n);
  const Key min_key = *min_key_it;
  const Position min_pos = *min_pos_it;

  input_min_ = static_cast<double>(min_key);
  // Key range computed with Java's wrapping subtraction (it cannot overflow
  // for realistic data; wrapping only keeps the C++ well defined).
  const double input_range = static_cast<double>(detail::wrapping_sub(*max_key_it, min_key));
  input_scale_ = (input_range == 0.0) ? 1.0 : 1.0 / input_range;
  const double output_range = static_cast<double>(*max_pos_it - min_pos);
  output_scale_ = (output_range == 0.0) ? 1.0 : output_range;

  // Pre-normalise every sample once, rather than once per epoch.
  std::vector<double> x_norm(n);
  std::vector<double> y_norm(n);
  for (std::size_t i = 0; i < n; ++i) {
    x_norm[i] = (static_cast<double>(xs[i]) - input_min_) * input_scale_;
    y_norm[i] = static_cast<double>(ys[i] - min_pos) / output_scale_;
  }

  // ---- Step 2: scratch buffers, allocated once and reused -------------------
  std::vector<std::uint32_t> perm(n);  // visiting order, reshuffled each epoch
  std::iota(perm.begin(), perm.end(), 0U);
  JavaRandom rng(seed);

  std::vector<double> z1(h);   // hidden pre-activations of the current sample
  std::vector<double> a1(h);   // hidden activations, ReLU(z1)
  std::vector<double> dw1(h);  // gradient accumulators for the batch
  std::vector<double> db1(h);
  std::vector<double> dw2(h);

  // ---- Step 3: SGD epochs ----------------------------------------------------
  for (int epoch = 0; epoch < epochs; ++epoch) {
    // 3a. Fisher-Yates shuffle with Java's RNG draws (i from n-1 down to 1).
    for (std::size_t i = n - 1; i > 0; --i) {
      const auto swap_idx =
          static_cast<std::size_t>(rng.next_int(static_cast<std::int32_t>(i + 1)));
      std::swap(perm[i], perm[swap_idx]);
    }

    // 3b. Walk the shuffled samples in mini-batches.
    for (std::size_t batch_start = 0; batch_start < n; batch_start += batch_size) {
      const std::size_t batch_end = std::min(batch_start + batch_size, n);
      const std::size_t actual_batch = batch_end - batch_start;

      // Clear the gradient accumulators.
      std::fill(dw1.begin(), dw1.end(), 0.0);
      std::fill(db1.begin(), db1.end(), 0.0);
      std::fill(dw2.begin(), dw2.end(), 0.0);
      double db2 = 0.0;

      for (std::size_t s = batch_start; s < batch_end; ++s) {
        const std::size_t idx = perm[s];
        const double x = x_norm[idx];
        const double target = y_norm[idx];

        // Forward pass: y_out = b2 + sum_j w2[j] * ReLU(w1[j] * x + b1[j]).
        double y_out = b2_;
        for (std::size_t j = 0; j < h; ++j) {
          z1[j] = w1_[j] * x + b1_[j];
          a1[j] = z1[j] > 0.0 ? z1[j] : 0.0;
          y_out += w2_[j] * a1[j];
        }

        // Backward pass for the loss L = 0.5 * (y_out - target)^2.
        const double d_y = y_out - target;  // dL/dy_out
        db2 += d_y;                         // dL/db2
        for (std::size_t j = 0; j < h; ++j) {
          dw2[j] += d_y * a1[j];                        // dL/dw2[j]
          const double d_a1 = d_y * w2_[j];             // dL/da1[j]
          const double d_z1 = z1[j] > 0.0 ? d_a1 : 0.0; // ReLU gate
          dw1[j] += d_z1 * x;                           // dL/dw1[j]
          db1[j] += d_z1;                               // dL/db1[j]
        }
      }

      // Parameter update with the batch-mean gradient.
      const double scale = learning_rate / static_cast<double>(actual_batch);
      for (std::size_t j = 0; j < h; ++j) {
        w1_[j] -= scale * dw1[j];
        b1_[j] -= scale * db1[j];
        w2_[j] -= scale * dw2[j];
      }
      b2_ -= scale * db2;
    }
  }
}

TwoLayerNeuralNet TwoLayerNeuralNet::from_parameters(std::vector<double> w1, std::vector<double> b1,
                                                     std::vector<double> w2, double b2,
                                                     double input_min, double input_scale,
                                                     double output_scale) {
  if (w1.size() != b1.size() || w1.size() != w2.size()) {
    throw std::invalid_argument("from_parameters: w1, b1 and w2 must have equal length");
  }
  TwoLayerNeuralNet net;
  net.hidden_size_ = w1.size();
  net.w1_ = std::move(w1);
  net.b1_ = std::move(b1);
  net.w2_ = std::move(w2);
  net.b2_ = b2;
  net.input_min_ = input_min;
  net.input_scale_ = input_scale;
  net.output_scale_ = output_scale;
  return net;
}

std::size_t TwoLayerNeuralNet::memory_bytes() const noexcept {
  return sizeof(*this) +
         (w1_.capacity() + b1_.capacity() + w2_.capacity()) * sizeof(double);
}

}  // namespace learnedindex
