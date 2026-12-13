// =============================================================================
// fast_rmi.cpp — training of the Phase-2 RMI (all four stage-1 policies).
// =============================================================================
#include "learnedindex/fast_rmi.h"

#include <limits>
#include <stdexcept>
#include <vector>

namespace learnedindex {

template <class Stage1>
FastRMI<Stage1>::FastRMI(std::size_t num_stage2, Config config)
    : num_stage2_(num_stage2), config_(config) {
  if (num_stage2 < 1) throw std::invalid_argument("num_stage2 must be >= 1");
  if (num_stage2 > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("num_stage2 too large");
  }
}

template <class Stage1>
void FastRMI<Stage1>::build(KeyView sorted_keys) {
  validate_sorted_keys(sorted_keys);
  keys_ = sorted_keys;
  const std::size_t n = sorted_keys.size();
  last_pos_ = static_cast<double>(n - 1);
  last_index_ = static_cast<std::int64_t>(n - 1);
  route_scale_ = static_cast<double>(num_stage2_) / static_cast<double>(n);

  // ---- Step 1: stage-1 router ------------------------------------------------
  stage1_.train(sorted_keys, config_);

  // ---- Step 2: route every key, count keys per bucket (CSR offsets) ---------
  // route() is the exact function lookups use, so each key lands in the same
  // bucket at build time and at query time.
  std::vector<std::uint32_t> routed_to(n);
  std::vector<std::size_t> offsets(num_stage2_ + 1, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t m = route(sorted_keys[i]);
    routed_to[i] = static_cast<std::uint32_t>(m);
    ++offsets[m + 1];
  }
  for (std::size_t m = 0; m < num_stage2_; ++m) offsets[m + 1] += offsets[m];

  // ---- Step 3: stable scatter into flat bucket arrays ----------------------
  std::vector<Key> bucket_keys(n);
  std::vector<Position> bucket_pos(n);
  std::vector<std::size_t> cursor(offsets.begin(), offsets.end() - 1);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t w = cursor[routed_to[i]]++;
    bucket_keys[w] = sorted_keys[i];
    bucket_pos[w] = static_cast<Position>(i);
  }

  // ---- Step 4: fit stage-2 models with exact integer error bounds ----------
  stage2_.assign(num_stage2_, FastStage2Model{});
  stage2_.shrink_to_fit();
  stats_ = ErrorStats{};
  std::int64_t window_sum = 0;

  for (std::size_t m = 0; m < num_stage2_; ++m) {
    const std::size_t begin = offsets[m];
    const std::size_t count = offsets[m + 1] - begin;
    FastStage2Model& model = stage2_[m];

    if (count == 0) {
      // Empty bucket: predict 0 and search everything (only absent keys can
      // land here).
      model.max_error = static_cast<std::int32_t>(n - 1);
      continue;
    }

    // 4a. Least-squares fit.
    const LinearRegression lr =
        LinearRegression::fit(&bucket_keys[begin], &bucket_pos[begin], count);
    model.slope = lr.slope();
    model.intercept = lr.intercept();

    // 4b. Exact signed error range of the *deployed* integer predictor.
    std::int64_t lo = std::numeric_limits<std::int64_t>::max();
    std::int64_t hi = std::numeric_limits<std::int64_t>::min();
    for (std::size_t i = begin; i < begin + count; ++i) {
      const std::int64_t err = static_cast<std::int64_t>(bucket_pos[i]) - predict(model, bucket_keys[i]);
      lo = std::min(lo, err);
      hi = std::max(hi, err);
    }
    // |err| <= n - 1 < 2^31, so these always fit.
    model.min_error = static_cast<std::int32_t>(lo);
    model.max_error = static_cast<std::int32_t>(hi);

    // 4c. Statistics (same definition as Phase 1, for direct comparison).
    const std::int64_t window = hi - lo + 1;
    ++stats_.non_empty_buckets;
    window_sum += window;
    stats_.max_window_size = std::max(stats_.max_window_size, window);
  }
  stats_.average_window_size =
      stats_.non_empty_buckets == 0
          ? 0.0
          : static_cast<double>(window_sum) / static_cast<double>(stats_.non_empty_buckets);
}

template class FastRMI<LinearStage1>;
template class FastRMI<NeuralStage1>;
template class FastRMI<NeuralF32Stage1>;
template class FastRMI<NeuralW8A16Stage1>;

}  // namespace learnedindex
