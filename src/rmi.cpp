// =============================================================================
// rmi.cpp — training of the Recursive Model Index (both stage-1 policies).
// =============================================================================
#include "learnedindex/rmi.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "learnedindex/detail/byte_io.h"
#include "learnedindex/java_random.h"

namespace learnedindex {

// ---------------------------------------------------------------------------
// ErrorStats
// ---------------------------------------------------------------------------
std::string ErrorStats::to_string() const {
  char buf[128];
  std::snprintf(buf, sizeof buf, "ErrorStats{buckets=%zu, avgWindow=%.1f, maxWindow=%lld}",
                non_empty_buckets, average_window_size,
                static_cast<long long>(max_window_size));
  return buf;
}

// ---------------------------------------------------------------------------
// Stage-1 policies
// ---------------------------------------------------------------------------
std::string LinearStage1::name(std::size_t num_stage2, const Config& /*config*/) {
  return "RMI(stage2=" + std::to_string(num_stage2) + ")";
}

std::string NeuralStage1::name(std::size_t num_stage2, const Config& config) {
  return "NeuralRMI(stage2=" + std::to_string(num_stage2) +
         ",h=" + std::to_string(config.hidden_size) + ")";
}

namespace detail {

void stratified_training_sample(KeyView keys, const NeuralStage1::Config& config,
                                std::vector<Key>& xs, std::vector<Position>& ys) {
  const std::size_t n = keys.size();
  // Training on all n keys for 100 epochs would be slow. A stratified sample
  // (one random key from each of `sample_count` equal-width strata) covers the
  // whole CDF evenly at a fraction of the cost.
  const std::size_t sample_count = std::min(config.train_samples, n);
  xs.assign(sample_count, 0);
  ys.assign(sample_count, 0);
  if (sample_count == n) {
    // Small dataset: use every key.
    for (std::size_t i = 0; i < n; ++i) {
      xs[i] = keys[i];
      ys[i] = static_cast<Position>(i);
    }
    return;
  }
  // Stratum i covers positions [i*step, (i+1)*step); pick a random offset
  // (jitter) inside it.
  const double step = static_cast<double>(n) / static_cast<double>(sample_count);
  const auto step_int = static_cast<std::int32_t>(step);  // Java's (int) step
  JavaRandom rng(config.seed ^ 0x123);
  for (std::size_t i = 0; i < sample_count; ++i) {
    const auto base = static_cast<std::size_t>(static_cast<double>(i) * step);
    const auto jitter = static_cast<std::size_t>(rng.next_int(std::max<std::int32_t>(1, step_int)));
    const std::size_t idx = std::min(n - 1, base + jitter);
    xs[i] = keys[idx];
    ys[i] = static_cast<Position>(idx);
  }
}

TwoLayerNeuralNet train_neural_router(KeyView keys, const NeuralStage1::Config& config,
                                      std::vector<Key>& xs, std::vector<Position>& ys) {
  // Step 1: the training sample.
  stratified_training_sample(keys, config, xs, ys);
  // Step 2: initialise (He init from `seed`) and train with SGD.
  TwoLayerNeuralNet net(config.hidden_size, config.seed);
  net.train(xs.data(), ys.data(), xs.size(), config.epochs, config.batch_size,
            config.learning_rate, config.seed ^ 0x456);
  return net;
}

}  // namespace detail

// ---- serialisation of the stage-1 policies (Phase 4 model files) ----------

namespace {
// Upper bound on a hidden layer read from a file: rejects absurd values
// before any allocation happens.
constexpr std::uint64_t kMaxHiddenInFile = 1u << 16;
}  // namespace

void LinearStage1::save(detail::ByteWriter& out) const {
  out.put(model_.slope());
  out.put(model_.intercept());
  out.put(static_cast<std::uint64_t>(model_.sample_count()));
}

void LinearStage1::load(detail::ByteReader& in) {
  const auto slope = in.get<double>();
  const auto intercept = in.get<double>();
  const auto count = in.get<std::uint64_t>();
  model_ = LinearRegression(slope, intercept, static_cast<std::size_t>(count));
}

void NeuralStage1::save(detail::ByteWriter& out) const {
  out.put(static_cast<std::uint64_t>(net_.hidden_size()));
  out.put_array(net_.w1().data(), net_.hidden_size());
  out.put_array(net_.b1().data(), net_.hidden_size());
  out.put_array(net_.w2().data(), net_.hidden_size());
  out.put(net_.b2());
  out.put(net_.input_min());
  out.put(net_.input_scale());
  out.put(net_.output_scale());
}

void NeuralStage1::load(detail::ByteReader& in) {
  const std::uint64_t h = in.get_count(3 * sizeof(double));
  if (h == 0 || h > kMaxHiddenInFile) in.fail("invalid hidden size " + std::to_string(h));
  std::vector<double> w1(h), b1(h), w2(h);
  in.get_array(w1.data(), h);
  in.get_array(b1.data(), h);
  in.get_array(w2.data(), h);
  const auto b2 = in.get<double>();
  const auto input_min = in.get<double>();
  const auto input_scale = in.get<double>();
  const auto output_scale = in.get<double>();
  net_ = TwoLayerNeuralNet::from_parameters(std::move(w1), std::move(b1), std::move(w2), b2,
                                            input_min, input_scale, output_scale);
}

void NeuralStage1::train(KeyView keys, const Config& config) {
  std::vector<Key> xs;
  std::vector<Position> ys;
  net_ = detail::train_neural_router(keys, config, xs, ys);
}

// ---------------------------------------------------------------------------
// RecursiveModelIndexT
// ---------------------------------------------------------------------------
template <class Stage1>
RecursiveModelIndexT<Stage1>::RecursiveModelIndexT(std::size_t num_stage2, Config config)
    : num_stage2_(num_stage2), config_(config) {
  if (num_stage2 < 1) throw std::invalid_argument("num_stage2 must be >= 1");
  // Router indices are stored in uint32 during training.
  if (num_stage2 > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("num_stage2 too large");
  }
}

template <class Stage1>
void RecursiveModelIndexT<Stage1>::build(KeyView sorted_keys) {
  validate_sorted_keys(sorted_keys);
  keys_ = sorted_keys;
  const std::size_t n = sorted_keys.size();
  n_ = static_cast<double>(n);
  last_pos_ = static_cast<double>(n - 1);

  // ---- Step 1: train the stage-1 router on the full key set -----------------
  stage1_.train(sorted_keys, config_);

  // ---- Step 2: route every key and count keys per stage-2 model -------------
  // `offsets` becomes a CSR-style prefix-sum array: the keys of model m will
  // occupy [offsets[m], offsets[m+1]) in the flat bucket arrays. Two flat
  // arrays replace Java's 2 x 10,000 small per-bucket arrays (20,000 heap
  // allocations become 2).
  std::vector<std::uint32_t> routed_to(n);
  std::vector<std::size_t> offsets(num_stage2_ + 1, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t m = route(sorted_keys[i]);
    routed_to[i] = static_cast<std::uint32_t>(m);
    ++offsets[m + 1];
  }
  // Exclusive prefix sum: count -> start offset.
  for (std::size_t m = 0; m < num_stage2_; ++m) offsets[m + 1] += offsets[m];

  // ---- Step 3: scatter (key, position) pairs into their buckets -------------
  // A stable counting sort: within a bucket, keys keep ascending-position
  // order, the same order the Java code fed them to the regression (so the
  // floating-point sums, and therefore the models, are bit-identical).
  std::vector<Key> bucket_keys(n);
  std::vector<Position> bucket_pos(n);
  std::vector<std::size_t> cursor(offsets.begin(), offsets.end() - 1);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t w = cursor[routed_to[i]]++;
    bucket_keys[w] = sorted_keys[i];
    bucket_pos[w] = static_cast<Position>(i);
  }

  // ---- Step 4: fit each stage-2 model and record its error bounds -----------
  stage2_.assign(num_stage2_, Stage2Model{});
  stage2_.shrink_to_fit();
  stats_ = ErrorStats{};
  std::int64_t window_sum = 0;

  for (std::size_t m = 0; m < num_stage2_; ++m) {
    const std::size_t begin = offsets[m];
    const std::size_t count = offsets[m + 1] - begin;
    Stage2Model& model = stage2_[m];

    if (count == 0) {
      // No key was routed here. A lookup that lands here (only possible for
      // an absent key) searches the whole array: always correct, never fast.
      model.min_error = 0;
      model.max_error = static_cast<std::int32_t>(n - 1);
      continue;
    }

    // 4a. Least-squares fit on this bucket's (key, position) pairs.
    const LinearRegression lr =
        LinearRegression::fit(&bucket_keys[begin], &bucket_pos[begin], count);
    model.slope = lr.slope();
    model.intercept = lr.intercept();

    // 4b. Worst signed error (true - predicted, rounded) over the bucket,
    // clamped so that the +/-1 safety margin below cannot overflow int32.
    constexpr std::int64_t kErrMax = std::numeric_limits<std::int32_t>::max() - 1;
    constexpr std::int64_t kErrMin = std::numeric_limits<std::int32_t>::min() + 1;
    std::int64_t lo = std::numeric_limits<std::int64_t>::max();
    std::int64_t hi = std::numeric_limits<std::int64_t>::min();
    for (std::size_t i = begin; i < begin + count; ++i) {
      const double predicted = lr.predict(bucket_keys[i]);
      std::int64_t err = detail::java_round(static_cast<double>(bucket_pos[i]) - predicted);
      err = std::clamp(err, kErrMin, kErrMax);
      lo = std::min(lo, err);
      hi = std::max(hi, err);
    }

    // 4c. Widen by one on each side. Lookup rounds its own prediction, and
    // the extra slot absorbs that rounding.
    model.min_error = static_cast<std::int32_t>(lo - 1);
    model.max_error = static_cast<std::int32_t>(hi + 1);

    // 4d. Accumulate statistics.
    const std::int64_t window = static_cast<std::int64_t>(model.max_error) - model.min_error + 1;
    ++stats_.non_empty_buckets;
    window_sum += window;
    stats_.max_window_size = std::max(stats_.max_window_size, window);
  }
  stats_.average_window_size =
      stats_.non_empty_buckets == 0
          ? 0.0
          : static_cast<double>(window_sum) / static_cast<double>(stats_.non_empty_buckets);
}

// Explicit instantiation: emit the code for both RMI variants in this file.
template class RecursiveModelIndexT<LinearStage1>;
template class RecursiveModelIndexT<NeuralStage1>;

}  // namespace learnedindex
