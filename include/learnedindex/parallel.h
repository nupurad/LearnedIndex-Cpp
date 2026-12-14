// =============================================================================
// parallel.h — minimal fork/join helpers on std::thread (no dependencies).
//
// Used for parallel training (FastRMI::build) and multithreaded lookups. All
// indexes are immutable after build(), so concurrent lookups need no locks:
// threads only read shared data and write disjoint output ranges.
// =============================================================================
#pragma once

#include <cstddef>
#include <exception>
#include <thread>
#include <utility>
#include <vector>

#include "learnedindex/sys/cpu.h"
#include "learnedindex/types.h"

namespace learnedindex {

// Half-open sub-range [begin, end) of [0, n) assigned to part t of `parts`.
// Contiguous and balanced (sizes differ by at most one), in order.
inline std::pair<std::size_t, std::size_t> split_range(std::size_t n, std::size_t t,
                                                       std::size_t parts) noexcept {
  return {n * t / parts, n * (t + 1) / parts};
}

// Runs body(t) for every t in [0, count). With count <= 1 the body runs inline
// on the calling thread. Otherwise `count` worker threads are started and
// joined. If `cpus` is non-empty, worker t is pinned to cpus[t % cpus.size()].
// The first exception thrown by any body is re-thrown after all threads have
// joined, so no thread is ever left running.
template <class Body>
void parallel_for(std::size_t count, Body&& body, const std::vector<int>& cpus = {}) {
  if (count <= 1) {
    body(std::size_t{0});
    return;
  }
  std::vector<std::exception_ptr> errors(count);
  std::vector<std::thread> workers;
  workers.reserve(count);
  for (std::size_t t = 0; t < count; ++t) {
    workers.emplace_back([&, t] {
      try {
        if (!cpus.empty()) sys::pin_current_thread(cpus[t % cpus.size()]);
        body(t);
      } catch (...) {
        errors[t] = std::current_exception();  // each thread writes only its own slot
      }
    });
  }
  for (auto& w : workers) w.join();
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

namespace detail {
// Detects an index with lookup_batch(const Key*, size_t, Position*).
template <class T, class = void>
struct has_lookup_batch : std::false_type {};
template <class T>
struct has_lookup_batch<T,
                        std::void_t<decltype(std::declval<const T&>().lookup_batch(
                            std::declval<const Key*>(), std::size_t{}, std::declval<Position*>()))>>
    : std::true_type {};
}  // namespace detail

// out[i] = index.lookup(queries[i]) for i < count, split across `threads`
// threads in contiguous chunks. Uses the index's lookup_batch() when it has
// one, so each thread also gets software-pipelined prefetching.
template <class Index>
void parallel_lookup(const Index& index, const Key* queries, std::size_t count, Position* out,
                     std::size_t threads, const std::vector<int>& cpus = {}) {
  if (threads == 0) threads = 1;
  parallel_for(
      threads,
      [&](std::size_t t) {
        const auto [begin, end] = split_range(count, t, threads);
        if constexpr (detail::has_lookup_batch<Index>::value) {
          index.lookup_batch(queries + begin, end - begin, out + begin);
        } else {
          for (std::size_t i = begin; i < end; ++i) out[i] = index.lookup(queries[i]);
        }
      },
      cpus);
}

}  // namespace learnedindex
