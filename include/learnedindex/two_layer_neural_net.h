// =============================================================================
// two_layer_neural_net.h — tiny from-scratch MLP used as the stage-1 router of
// NeuralRMI.
//
//     y = b2 + sum_j w2[j] * ReLU(w1[j] * x + b1[j])        (j = 0..H-1)
//
// One scalar input (the key), H ReLU hidden units, one scalar output (the
// predicted position). Trained with mini-batch SGD on mean squared error. The
// gradients are written out by hand, so there are no dependencies.
// Inputs and outputs are normalised to roughly [0, 1] so activations stay
// well scaled whatever the key range.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "learnedindex/types.h"

namespace learnedindex {

class TwoLayerNeuralNet {
 public:
  // An untrained, zero-width network (predicts 0). It exists so that owners
  // can be default-constructed before build().
  TwoLayerNeuralNet() = default;

  // Allocates `hidden_size` hidden units and draws He-initialised weights
  // from java.util.Random(seed), in the same order as the Java original.
  TwoLayerNeuralNet(std::size_t hidden_size, std::int64_t seed);

  // Rebuilds a trained network from its parameters (used when loading a model
  // file). w1, b1 and w2 must have the same length (the hidden size).
  static TwoLayerNeuralNet from_parameters(std::vector<double> w1, std::vector<double> b1,
                                           std::vector<double> w2, double b2, double input_min,
                                           double input_scale, double output_scale);

  // Trains on n (key, position) pairs with mini-batch SGD.
  //   epochs         full passes over the data
  //   batch_size     samples per gradient step
  //   learning_rate  SGD step size (in normalised units)
  //   seed           seeds the per-epoch shuffle
  void train(const Key* xs, const Position* ys, std::size_t n, int epochs,
             std::size_t batch_size, double learning_rate, std::int64_t seed);

  // Forward pass for one key; returns a position in un-normalised units.
  // Inline because it runs once per lookup.
  double predict(Key key) const noexcept {
    // Step 1: map the key into the normalised input range used in training.
    const double x = (static_cast<double>(key) - input_min_) * input_scale_;
    // Step 2: start from the output bias, then add each active hidden unit.
    double y = b2_;
    for (std::size_t j = 0; j < hidden_size_; ++j) {
      const double z = w1_[j] * x + b1_[j];   // pre-activation of unit j
      if (z > 0.0) y += w2_[j] * z;           // ReLU: only positive units count
    }
    // Step 3: undo the output normalisation, giving an absolute position.
    return y * output_scale_;
  }

  std::size_t hidden_size() const noexcept { return hidden_size_; }

  // Read-only access to the trained parameters and normalisation constants.
  // The Phase-2 float32 and W8A16 routers are made from these by
  // post-training quantisation.
  const std::vector<double>& w1() const noexcept { return w1_; }
  const std::vector<double>& b1() const noexcept { return b1_; }
  const std::vector<double>& w2() const noexcept { return w2_; }
  double b2() const noexcept { return b2_; }
  double input_min() const noexcept { return input_min_; }
  double input_scale() const noexcept { return input_scale_; }
  double output_scale() const noexcept { return output_scale_; }

  // Exact bytes owned by this object: the object itself plus the capacity of
  // its three weight vectors.
  std::size_t memory_bytes() const noexcept;

 private:
  std::size_t hidden_size_ = 0;  // H
  std::vector<double> w1_;       // input -> hidden weights, length H
  std::vector<double> b1_;       // hidden biases, length H
  std::vector<double> w2_;       // hidden -> output weights, length H
  double b2_ = 0.0;              // output bias

  double input_min_ = 0.0;       // smallest training key
  double input_scale_ = 1.0;     // 1 / (max key - min key)
  double output_scale_ = 1.0;    // max position - min position
};

}  // namespace learnedindex
