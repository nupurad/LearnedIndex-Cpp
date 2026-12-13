// =============================================================================
// rmi.h — the Recursive Model Index (Kraska et al., SIGMOD 2018).
//
// A B-tree is a function key -> position. An RMI learns that function:
//
//   1. Stage 1 (router): one model predicts a rough position for the key.
//      That prediction only picks which stage-2 model to ask:
//          m = floor(stage1(key) * num_stage2 / n)
//   2. Stage 2 (leaf): linear model m predicts a precise position. Each
//      stage-2 model was trained only on the keys routed to it, so it is an
//      expert on one narrow slice of the key distribution.
//   3. Bounded search: during training every stage-2 model records its worst
//      signed prediction error. A lookup binary-searches only the window
//      [pred + min_error, pred + max_error], which provably contains every
//      key that was in the training set.
//
// The Java code had two nearly identical classes for the linear and neural
// variants. Here one class template is parameterised on the stage-1 model:
//
//   RecursiveModelIndex = RecursiveModelIndexT<LinearStage1>
//   NeuralRMI           = RecursiveModelIndexT<NeuralStage1>
//
// Each variant is a distinct concrete type, so lookups are fully inlined with
// no virtual dispatch (static polymorphism).
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "learnedindex/detail/java_math.h"
#include "learnedindex/linear_regression.h"
#include "learnedindex/two_layer_neural_net.h"
#include "learnedindex/types.h"

namespace learnedindex {

namespace detail {
class ByteWriter;  // detail/byte_io.h (model-file serialisation)
class ByteReader;
}  // namespace detail

// -----------------------------------------------------------------------------
// Stage2Model — everything one lookup needs from a leaf model, packed into a
// single 24-byte record. A lookup touches exactly one record, which costs at
// most one cache-line fill (two if the record straddles a line boundary;
// Phase 2 aligns them).
// -----------------------------------------------------------------------------
struct Stage2Model {
  double slope = 0.0;            // linear model: pos = slope * key + intercept
  double intercept = 0.0;
  std::int32_t min_error = 0;    // most negative (true - predicted) - 1
  std::int32_t max_error = 0;    // most positive (true - predicted) + 1

  double predict(Key key) const noexcept {
    return slope * static_cast<double>(key) + intercept;
  }
};
static_assert(sizeof(Stage2Model) == 24, "Stage2Model should pack to 24 bytes");

// -----------------------------------------------------------------------------
// ErrorStats — how tight the learned error bounds are. Computed once at build
// time; it is "cold" data that never touches the lookup path.
// -----------------------------------------------------------------------------
struct ErrorStats {
  std::size_t non_empty_buckets = 0;  // stage-2 models that received keys
  double average_window_size = 0.0;   // mean of (max_error - min_error + 1)
  std::int64_t max_window_size = 0;   // worst-case search window

  // Same format as the Java toString(), so outputs can be compared directly.
  std::string to_string() const;
};

// -----------------------------------------------------------------------------
// Stage-1 policy: a linear regression over all keys (the paper's baseline).
// -----------------------------------------------------------------------------
class LinearStage1 {
 public:
  struct Config {};  // nothing to tune

  // Fits one line through the whole CDF: key -> rank.
  void train(KeyView keys, const Config& /*config*/) {
    model_ = LinearRegression::fit_positions(keys, 0, keys.size());
  }

  double predict(Key key) const noexcept { return model_.predict(key); }

  std::size_t memory_bytes() const noexcept { return sizeof(*this); }

  static std::string name(std::size_t num_stage2, const Config& config);

  // Model-file serialisation (Phase 4): write / read the trained parameters.
  void save(detail::ByteWriter& out) const;
  void load(detail::ByteReader& in);

 private:
  LinearRegression model_;
};

// -----------------------------------------------------------------------------
// Stage-1 policy: a 2-layer ReLU network trained on a stratified sub-sample of
// the keys. It can bend, so it routes curved CDFs (lognormal) far more evenly
// than a single line.
// -----------------------------------------------------------------------------
class NeuralStage1 {
 public:
  struct Config {
    std::size_t hidden_size = 16;       // H, number of ReLU units
    int epochs = 100;                   // SGD passes over the sample
    std::size_t batch_size = 128;       // samples per SGD step
    double learning_rate = 0.05;        // SGD step size
    std::size_t train_samples = 50000;  // stratified sample size
    std::int64_t seed = 0xBEEF;         // drives sampling, init and shuffling
  };

  // Samples training pairs and trains the network (src/rmi.cpp).
  void train(KeyView keys, const Config& config);

  double predict(Key key) const noexcept { return net_.predict(key); }

  std::size_t memory_bytes() const noexcept {
    // The object itself, plus the weight vectors it owns, minus the embedded
    // net's sizeof (already counted in sizeof(*this)).
    return sizeof(*this) - sizeof(net_) + net_.memory_bytes();
  }

  static std::string name(std::size_t num_stage2, const Config& config);

  // The trained double-precision network (the source for quantised routers).
  const TwoLayerNeuralNet& net() const noexcept { return net_; }

  // Model-file serialisation (Phase 4).
  void save(detail::ByteWriter& out) const;
  void load(detail::ByteReader& in);

 private:
  TwoLayerNeuralNet net_;
};

namespace detail {
// Draws the stratified (key, position) training sample used by every neural
// stage-1 router: all keys if n <= train_samples, otherwise one randomly
// jittered key per equal-width stratum (same RNG stream as the Java code).
void stratified_training_sample(KeyView keys, const NeuralStage1::Config& config,
                                std::vector<Key>& xs, std::vector<Position>& ys);

// Draws the sample and trains a double-precision network on it.
TwoLayerNeuralNet train_neural_router(KeyView keys, const NeuralStage1::Config& config,
                                      std::vector<Key>& xs, std::vector<Position>& ys);
}  // namespace detail

// -----------------------------------------------------------------------------
// The RMI itself.
// -----------------------------------------------------------------------------
template <class Stage1>
class RecursiveModelIndexT {
 public:
  using Config = typename Stage1::Config;
  static constexpr std::size_t kDefaultStage2Models = 10000;

  // num_stage2 must be >= 1 (otherwise throws std::invalid_argument).
  explicit RecursiveModelIndexT(std::size_t num_stage2 = kDefaultStage2Models,
                                Config config = Config{});

  // Trains both stages and the per-model error bounds (src/rmi.cpp).
  void build(KeyView sorted_keys);

  // Router -> leaf model -> bounded binary search. Defined below, inline.
  Position lookup(Key key) const noexcept;

  std::string name() const { return Stage1::name(num_stage2_, config_); }

  // Exact bytes of the learned structure: the stage-1 model plus the stage-2
  // array. The keys are not counted (they belong to the caller), matching
  // how the other indexes are measured.
  std::size_t memory_bytes() const noexcept {
    return sizeof(*this) - sizeof(stage1_) + stage1_.memory_bytes() +
           stage2_.capacity() * sizeof(Stage2Model);
  }

  ErrorStats error_stats() const noexcept { return stats_; }
  std::size_t num_stage2_models() const noexcept { return num_stage2_; }

  // Read-only access to the trained models, used by tests to check the error
  // bound invariant.
  const Stage1& stage1() const noexcept { return stage1_; }
  const std::vector<Stage2Model>& stage2() const noexcept { return stage2_; }

  // Which stage-2 model `key` is routed to. Public so tests can recompute
  // predictions; it is also the first step of lookup().
  std::size_t route(Key key) const noexcept;

 private:
  std::size_t num_stage2_;
  Config config_;
  Stage1 stage1_;
  std::vector<Stage2Model> stage2_;
  KeyView keys_;
  double n_ = 0.0;         // number of keys, as a double (router arithmetic)
  double last_pos_ = 0.0;  // n - 1, as a double (clamping)
  ErrorStats stats_;
};

using RecursiveModelIndex = RecursiveModelIndexT<LinearStage1>;
using NeuralRMI = RecursiveModelIndexT<NeuralStage1>;

// build() and the constructor are compiled once, in src/rmi.cpp, for these
// two policies. `extern template` stops every includer from instantiating
// them again (lookup() can still be inlined).
extern template class RecursiveModelIndexT<LinearStage1>;
extern template class RecursiveModelIndexT<NeuralStage1>;

// -----------------------------------------------------------------------------
// Hot-path definitions (inline)
// -----------------------------------------------------------------------------

namespace detail {
// Exact-match binary search over the closed range [low, high] of `keys`.
// Returns the position of `key`, or kNotFound.
inline Position bounded_binary_search(const Key* keys, std::int64_t low,
                                      std::int64_t high, Key key) noexcept {
  while (low <= high) {
    const std::int64_t mid = low + (high - low) / 2;  // overflow-safe midpoint
    const Key v = keys[mid];
    if (v < key) {
      low = mid + 1;   // target is to the right
    } else if (v > key) {
      high = mid - 1;  // target is to the left
    } else {
      return static_cast<Position>(mid);  // hit
    }
  }
  return kNotFound;    // window exhausted: key absent
}
}  // namespace detail

template <class Stage1>
inline std::size_t RecursiveModelIndexT<Stage1>::route(Key key) const noexcept {
  // Step 1: ask the stage-1 model for a rough position.
  double pred = stage1_.predict(key);
  // Step 2: clamp to the valid range [0, n-1]. Written as !(pred >= 0) so a
  // NaN prediction also maps to 0, which is what Java's cast does.
  if (!(pred >= 0.0)) pred = 0.0;
  if (pred > last_pos_) pred = last_pos_;
  // Step 3: rescale from position space [0, n) to model space
  // [0, num_stage2), in the same order of operations as the Java code so the
  // routing is bit-identical.
  const double scaled =
      std::floor(pred * static_cast<double>(num_stage2_) / n_);
  // Step 4: defensive clamp (scaled is already in range for any finite pred).
  const std::size_t m = static_cast<std::size_t>(scaled);
  return m < num_stage2_ ? m : num_stage2_ - 1;
}

template <class Stage1>
inline Position RecursiveModelIndexT<Stage1>::lookup(Key key) const noexcept {
  // Step 1: route the key to one stage-2 model.
  const Stage2Model& model = stage2_[route(key)];

  // Step 2: precise position estimate from the leaf model, clamped to the key
  // range and rounded the way Java's Math.round does.
  double pred_d = model.predict(key);
  if (pred_d < 0.0) {
    pred_d = 0.0;
  } else if (pred_d > last_pos_) {
    pred_d = last_pos_;
  }
  const std::int64_t pred = detail::java_round(pred_d);

  // Step 3: turn the learned error bounds into a search window, in 64-bit
  // arithmetic so the additions cannot overflow, clamped to [0, n-1].
  const std::int64_t last = static_cast<std::int64_t>(keys_.size()) - 1;
  std::int64_t low = pred + model.min_error;
  std::int64_t high = pred + model.max_error;
  if (low < 0) low = 0;
  if (high > last) high = last;
  if (low > high) {  // degenerate window (only for keys absent from training)
    low = 0;
    high = last;
  }

  // Step 4: binary search inside the window, usually only a few keys wide.
  return detail::bounded_binary_search(keys_.data(), low, high, key);
}

}  // namespace learnedindex
