// =============================================================================
// fast_rmi.cpp — training of the Phase-2 RMI (all four stage-1 policies).
// =============================================================================
#include "learnedindex/fast_rmi.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "learnedindex/parallel.h"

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
void FastRMI<Stage1>::set_derived() noexcept {
  const std::size_t n = keys_.size();
  last_pos_ = static_cast<double>(n - 1);
  last_index_ = static_cast<std::int64_t>(n - 1);
  route_scale_ = static_cast<double>(num_stage2_) / static_cast<double>(n);
}

template <class Stage1>
FastRMI<Stage1> FastRMI<Stage1>::from_parts(Parts parts) {
  if (parts.keys.empty() || parts.keys.size() > kMaxKeys) {
    throw std::invalid_argument("from_parts: invalid key count");
  }
  if (parts.stage2 == nullptr) throw std::invalid_argument("from_parts: null stage-2 table");
  FastRMI rmi(parts.num_stage2, parts.config);  // validates num_stage2
  rmi.stage1_ = std::move(parts.stage1);
  rmi.stage2_ = parts.stage2;
  rmi.backing_ = std::move(parts.backing);
  rmi.keys_ = parts.keys;
  rmi.stats_ = parts.stats;
  rmi.set_derived();
  return rmi;
}

namespace {
// Below this many keys per thread, extra threads cost more than they save.
constexpr std::size_t kMinKeysPerThread = 1u << 15;

// Per-thread partial statistics, merged in thread order (deterministic).
struct PartialStats {
  std::size_t non_empty = 0;
  std::int64_t window_sum = 0;
  std::int64_t max_window = 0;
};
}  // namespace

template <class Stage1>
void FastRMI<Stage1>::build(KeyView sorted_keys, std::size_t threads) {
  validate_sorted_keys(sorted_keys);
  keys_ = sorted_keys;
  backing_.reset();
  const std::size_t n = sorted_keys.size();
  const std::size_t S = num_stage2_;
  set_derived();
  // Never more threads than useful; the result does not depend on this.
  const std::size_t T = std::max<std::size_t>(1, std::min(threads, n / kMinKeysPerThread));

  // ---- Step 1: stage-1 router (sequential: SGD is inherently serial) -------
  stage1_.train(sorted_keys, config_);

  // ---- Step 2: route every key; per-thread bucket histograms ---------------
  // Thread t routes the contiguous key range split_range(n, t, T) and counts
  // keys per bucket in its own histogram (no sharing, no atomics).
  // Scratch arrays are allocated UNinitialised (new T[n], not vector(n)):
  // zero-filling 16 bytes/key would be a serial pass with a page fault every
  // 4 KB. Every element is written exactly once below, inside the parallel
  // loops, so first-touch page faults are spread over the threads too.
  const std::unique_ptr<std::uint32_t[]> routed_to(new std::uint32_t[n]);
  std::vector<std::vector<std::size_t>> hist(T, std::vector<std::size_t>(S, 0));
  parallel_for(T, [&](std::size_t t) {
    const auto [begin, end] = split_range(n, t, T);
    std::vector<std::size_t>& h = hist[t];
    for (std::size_t i = begin; i < end; ++i) {
      const std::size_t m = route(sorted_keys[i]);
      routed_to[i] = static_cast<std::uint32_t>(m);
      ++h[m];
    }
  });

  // ---- Step 3: bucket offsets and per-thread write cursors (serial, O(T*S)) -
  // Bucket m occupies [offsets[m], offsets[m+1]). Inside it, thread 0's keys
  // come first, then thread 1's, and so on. Because the threads own
  // consecutive key ranges, this is exactly ascending key order: the same
  // layout the single-threaded build produces. hist[t][m] becomes thread t's
  // write cursor for bucket m.
  std::vector<std::size_t> offsets(S + 1, 0);
  for (std::size_t m = 0; m < S; ++m) {
    std::size_t cursor = offsets[m];
    for (std::size_t t = 0; t < T; ++t) {
      const std::size_t count = hist[t][m];
      hist[t][m] = cursor;
      cursor += count;
    }
    offsets[m + 1] = cursor;
  }

  // ---- Step 4: stable parallel scatter into the flat bucket arrays ---------
  const std::unique_ptr<Key[]> bucket_keys(new Key[n]);
  const std::unique_ptr<Position[]> bucket_pos(new Position[n]);
  parallel_for(T, [&](std::size_t t) {
    const auto [begin, end] = split_range(n, t, T);
    std::vector<std::size_t>& cursor = hist[t];
    for (std::size_t i = begin; i < end; ++i) {
      const std::size_t w = cursor[routed_to[i]]++;
      bucket_keys[w] = sorted_keys[i];
      bucket_pos[w] = static_cast<Position>(i);
    }
  });

  // ---- Step 5: fit stage-2 models in parallel (each bucket independent) ----
  stage2_storage_.assign(S, FastStage2Model{});
  stage2_storage_.shrink_to_fit();
  stage2_ = stage2_storage_.data();
  std::vector<PartialStats> partial(T);
  parallel_for(T, [&](std::size_t t) {
    const auto [m_begin, m_end] = split_range(S, t, T);
    PartialStats& ps = partial[t];
    for (std::size_t m = m_begin; m < m_end; ++m) {
      const std::size_t begin = offsets[m];
      const std::size_t count = offsets[m + 1] - begin;
      FastStage2Model& model = stage2_storage_[m];

      if (count == 0) {
        // Empty bucket: predict 0 and search everything (only absent keys
        // can land here).
        model.max_error = static_cast<std::int32_t>(n - 1);
        continue;
      }

      // 5a. Least-squares fit.
      const LinearRegression lr =
          LinearRegression::fit(&bucket_keys[begin], &bucket_pos[begin], count);
      model.slope = lr.slope();
      model.intercept = lr.intercept();

      // 5b. Exact signed error range of the *deployed* integer predictor.
      std::int64_t lo = std::numeric_limits<std::int64_t>::max();
      std::int64_t hi = std::numeric_limits<std::int64_t>::min();
      for (std::size_t i = begin; i < begin + count; ++i) {
        const std::int64_t err =
            static_cast<std::int64_t>(bucket_pos[i]) - predict(model, bucket_keys[i]);
        lo = std::min(lo, err);
        hi = std::max(hi, err);
      }
      // |err| <= n - 1 < 2^31, so these always fit.
      model.min_error = static_cast<std::int32_t>(lo);
      model.max_error = static_cast<std::int32_t>(hi);

      // 5c. This thread's share of the statistics.
      const std::int64_t window = hi - lo + 1;
      ++ps.non_empty;
      ps.window_sum += window;
      ps.max_window = std::max(ps.max_window, window);
    }
  });

  // ---- Step 6: merge the statistics in thread order -------------------------
  // Integer sums and maxima give the same result in any order, so the
  // statistics are identical for every thread count.
  stats_ = ErrorStats{};
  std::int64_t window_sum = 0;
  for (const PartialStats& ps : partial) {
    stats_.non_empty_buckets += ps.non_empty;
    window_sum += ps.window_sum;
    stats_.max_window_size = std::max(stats_.max_window_size, ps.max_window);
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
