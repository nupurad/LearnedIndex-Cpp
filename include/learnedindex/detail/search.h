// =============================================================================
// detail/search.h — branchless lower_bound with software prefetching.
//
// A classic binary search has a data-dependent branch at every step. On
// random queries the branch predictor guesses wrong about half the time, and
// each misprediction flushes the pipeline (~10-20 cycles). This version turns
// the decision into a conditional move (CSEL on ARM64, CMOV on x86), so the
// loop has no unpredictable branch. Because the CPU no longer speculates down
// one side, both possible next probes are prefetched explicitly.
// =============================================================================
#pragma once

#include <cstddef>

#include "learnedindex/detail/platform.h"
#include "learnedindex/types.h"

namespace learnedindex::detail {

// Index of the first element of first[0, len) that is >= key (len >= 1).
// Returns len if every element is < key.
inline std::size_t branchless_lower_bound(const Key* first, std::size_t len, Key key) noexcept {
  const Key* base = first;
  // Invariant: the answer lies in [base, base + len].
  while (len > 1) {
    const std::size_t half = len / 2;
    // Prefetch both candidates for the *next* probe: one on each side.
    prefetch_read(base + half / 2);
    prefetch_read(base + half + half / 2);
    // Move right if the probe is still too small. This is written as a
    // select, not an if, and compiles to a conditional move.
    base = (base[half] < key) ? base + half : base;
    len -= half;
  }
  // One candidate left: step past it if it is still too small.
  return static_cast<std::size_t>(base - first) + static_cast<std::size_t>(*base < key);
}

}  // namespace learnedindex::detail
