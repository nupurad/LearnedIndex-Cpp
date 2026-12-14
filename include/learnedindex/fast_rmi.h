// =============================================================================
// fast_rmi.h — Phase 2 Recursive Model Index: same algorithm, tuned for the
// memory hierarchy.
//
// Differences from the Phase-1 RecursiveModelIndexT (kept unchanged as the
// Java-faithful baseline):
//
//  1. Aligned stage-2 records. FastStage2Model is padded to 32 bytes and the
//     array is 64-byte aligned, so every record sits inside one cache line.
//     (24-byte records straddle two lines 1 time in 4.)
//  2. Exact error bounds. Build and lookup share one integer prediction
//     function, so the recorded min/max errors are exact and need no +/-1
//     safety margin. Every search window shrinks by 2 slots.
//  3. Cheaper arithmetic. The router scale num_stage2/n is precomputed (one
//     multiply instead of multiply + divide + floor), and rounding is
//     trunc(p + 0.5) on a clamped, non-negative p instead of Java's
//     Math.round emulation.
//  4. Branchless last-mile search. The window is searched with a
//     branchless, prefetching binary search. Only tiny windows (at most
//     kScanThreshold keys) use a SIMD count instead. A full SIMD scan of
//     windows up to 32 keys was measured and was 2x SLOWER on uniform keys
//     (21 vs 10 ns): it touches every cache line of the window, while the
//     binary search touches about log2(window) keys and prefetches them.
//  5. Batched lookups. lookup_batch() pipelines groups of 16 queries:
//     route all, prefetch their stage-2 records, compute all windows,
//     prefetch the keys, then search. The cache misses of independent
//     queries overlap instead of being paid one after another.
//
// Template parameter Stage1 is any stage-1 policy: LinearStage1,
// NeuralStage1 (double), NeuralF32Stage1 or NeuralW8A16Stage1.
//
// Phase 4 additions:
//  6. Multithreaded, deterministic build: routing, bucketing and the stage-2
//     fits run on N threads, and the result is bit-identical to the
//     single-threaded build (tested). Stage-1 SGD stays sequential: it is
//     inherently serial, and reordering its float sums would change the model.
//  7. Zero-copy deployment: the stage-2 table and the keys can live in memory
//     the index does not own, such as an mmap'd model file (see
//     deployed_index.h). from_parts() reassembles an index without
//     retraining, and keeps the backing memory alive.
// =============================================================================
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "learnedindex/detail/platform.h"
#include "learnedindex/detail/search.h"
#include "learnedindex/detail/simd.h"
#include "learnedindex/quantized_router.h"
#include "learnedindex/rmi.h"
#include "learnedindex/types.h"

namespace learnedindex {

// One stage-2 model, padded to a 32-byte, 32-byte-aligned record: two
// records per 64-byte cache line, none straddling a line boundary.
struct alignas(32) FastStage2Model {
  double slope = 0.0;
  double intercept = 0.0;
  std::int32_t min_error = 0;  // exact: min over the bucket of (true - predicted)
  std::int32_t max_error = 0;  // exact: max over the bucket of (true - predicted)
};
static_assert(sizeof(FastStage2Model) == 32, "FastStage2Model must be exactly 32 bytes");

template <class Stage1>
class FastRMI {
 public:
  using Config = typename Stage1::Config;
  static constexpr std::size_t kDefaultStage2Models = 10000;
  // Windows with at most this many keys (one 64-byte line) use the SIMD
  // count; larger windows use branchless binary search. Tuned by measurement
  // on uniform and lognormal keys: thresholds 0-8 perform the same, and
  // 16 and above are ~2x slower on uniform keys.
  static constexpr std::int64_t kScanThreshold = 8;
  // Queries interleaved per group in lookup_batch().
  static constexpr std::size_t kBatchGroup = 16;

  // Inclusive range of positions that must contain the key if it exists.
  struct Window {
    std::int64_t lo;
    std::int64_t hi;
  };

  explicit FastRMI(std::size_t num_stage2 = kDefaultStage2Models, Config config = Config{});

  // Movable, not copyable: lookups read through a pointer into either the
  // owned storage or external (mapped) memory, and a copy would alias it.
  FastRMI(FastRMI&&) noexcept = default;
  FastRMI& operator=(FastRMI&&) noexcept = default;
  FastRMI(const FastRMI&) = delete;
  FastRMI& operator=(const FastRMI&) = delete;

  // Trains both stages and the exact error bounds (src/fast_rmi.cpp), using
  // up to `threads` threads for routing, bucketing and stage-2 fitting. Any
  // thread count yields the identical model.
  void build(KeyView sorted_keys, std::size_t threads = 1);

  // Everything needed to reassemble a trained index without retraining.
  // `stage2` (num_stage2 records) and `keys` may point into memory owned by
  // `backing`, which the index keeps alive for its whole lifetime.
  struct Parts {
    Config config{};
    std::size_t num_stage2 = 0;
    Stage1 stage1{};
    const FastStage2Model* stage2 = nullptr;
    KeyView keys{};
    ErrorStats stats{};
    std::shared_ptr<const void> backing{};
  };
  static FastRMI from_parts(Parts parts);

  // route -> window -> hybrid search.
  Position lookup(Key key) const noexcept { return search(window(key), key); }

  // out[i] = lookup(queries[i]) for i < count, software-pipelined.
  void lookup_batch(const Key* queries, std::size_t count, Position* out) const noexcept;

  std::string name() const { return "Fast" + Stage1::name(num_stage2_, config_); }

  // Counts the stage-2 table whether it is owned or mapped from a file.
  std::size_t memory_bytes() const noexcept {
    return sizeof(*this) - sizeof(stage1_) + stage1_.memory_bytes() +
           num_stage2_ * sizeof(FastStage2Model);
  }

  ErrorStats error_stats() const noexcept { return stats_; }
  const Stage1& stage1() const noexcept { return stage1_; }
  const Config& config() const noexcept { return config_; }
  std::size_t num_stage2_models() const noexcept { return num_stage2_; }
  const FastStage2Model* stage2_data() const noexcept { return stage2_; }
  KeyView keys() const noexcept { return keys_; }
  // True when the stage-2 table is not owned (it lives in external memory).
  bool is_external() const noexcept { return backing_ != nullptr; }

  // Stage-2 model index for `key`.
  std::size_t route(Key key) const noexcept {
    double pred = stage1_.predict(key);
    if (!(pred >= 0.0)) pred = 0.0;          // negative or NaN -> 0
    if (pred > last_pos_) pred = last_pos_;  // keeps the product below num_stage2
    const auto m = static_cast<std::size_t>(pred * route_scale_);
    return m < num_stage2_ ? m : num_stage2_ - 1;
  }

  // Search window for `key` (public so tests can check the bound invariant).
  Window window(Key key) const noexcept { return window_for(stage2_[route(key)], key); }

  // Integer position predicted by model `m` (shared by build and lookup, so
  // the trained error bounds are exact for this function).
  std::int64_t predict(const FastStage2Model& m, Key key) const noexcept {
    double p = m.slope * static_cast<double>(key) + m.intercept;
    if (!(p >= 0.0)) p = 0.0;
    if (p > last_pos_) p = last_pos_;
    // Round half up (p >= 0). What matters is that build and lookup use this
    // exact function, not perfect rounding at the last ulp: the error bounds
    // are measured with it. std::lround would be a libm call on x86.
    return static_cast<std::int64_t>(p + 0.5);  // NOLINT(bugprone-incorrect-roundings)
  }

 private:
  Window window_for(const FastStage2Model& m, Key key) const noexcept {
    const std::int64_t pred = predict(m, key);
    std::int64_t lo = pred + m.min_error;
    std::int64_t hi = pred + m.max_error;
    // Clamping only matters for keys that were not in the training set.
    if (lo < 0) lo = 0;
    if (hi > last_index_) hi = last_index_;
    if (lo > hi) {
      lo = 0;
      hi = last_index_;
    }
    return {lo, hi};
  }

  Position search(Window w, Key key) const noexcept {
    const Key* base = keys_.data() + w.lo;
    const std::int64_t count = w.hi - w.lo + 1;
    // Lower-bound offset inside the window: SIMD count for tiny windows,
    // branchless binary search otherwise.
    const std::size_t off =
        (count <= kScanThreshold)
            ? simd::count_less(base, static_cast<std::size_t>(count), key)
            : detail::branchless_lower_bound(base, static_cast<std::size_t>(count), key);
    const std::int64_t r = w.lo + static_cast<std::int64_t>(off);
    return (r <= w.hi && keys_[static_cast<std::size_t>(r)] == key) ? static_cast<Position>(r)
                                                                    : kNotFound;
  }

  // Sets the derived routing constants from keys_.size() and num_stage2_.
  void set_derived() noexcept;

  std::size_t num_stage2_;
  Config config_;
  Stage1 stage1_;
  AlignedVector<FastStage2Model, kCacheLineBytes> stage2_storage_;  // owned (after build)
  const FastStage2Model* stage2_ = nullptr;  // what lookups read: storage or external
  std::shared_ptr<const void> backing_;      // keeps external memory alive
  KeyView keys_;
  double last_pos_ = 0.0;        // n - 1 as double
  double route_scale_ = 0.0;     // num_stage2 / n
  std::int64_t last_index_ = 0;  // n - 1
  ErrorStats stats_;
};

template <class Stage1>
inline void FastRMI<Stage1>::lookup_batch(const Key* queries, std::size_t count,
                                          Position* out) const noexcept {
  const FastStage2Model* model[kBatchGroup];
  Window win[kBatchGroup];
  for (std::size_t base = 0; base < count; base += kBatchGroup) {
    const std::size_t g = std::min(kBatchGroup, count - base);
    // Stage A: run the router for the whole group, and start loading each
    // query's stage-2 record.
    for (std::size_t i = 0; i < g; ++i) {
      model[i] = &stage2_[route(queries[base + i])];
      detail::prefetch_read(model[i]);
    }
    // Stage B: compute each search window (the records are arriving by
    // now), and start loading the keys in the middle of the window.
    for (std::size_t i = 0; i < g; ++i) {
      win[i] = window_for(*model[i], queries[base + i]);
      detail::prefetch_read(keys_.data() + (win[i].lo + win[i].hi) / 2);
    }
    // Stage C: the searches, now mostly hitting cache.
    for (std::size_t i = 0; i < g; ++i) out[base + i] = search(win[i], queries[base + i]);
  }
}

// Concrete variants (all compiled in src/fast_rmi.cpp).
using FastLinearRMI = FastRMI<LinearStage1>;
using FastNeuralRMI = FastRMI<NeuralStage1>;
using FastNeuralRMIF32 = FastRMI<NeuralF32Stage1>;
using FastNeuralRMIW8A16 = FastRMI<NeuralW8A16Stage1>;

extern template class FastRMI<LinearStage1>;
extern template class FastRMI<NeuralStage1>;
extern template class FastRMI<NeuralF32Stage1>;
extern template class FastRMI<NeuralW8A16Stage1>;

}  // namespace learnedindex
