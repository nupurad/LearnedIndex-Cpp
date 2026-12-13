// =============================================================================
// branchless_search_index.h — Phase 2 version of the sorted-array baseline.
//
// Same data and memory as SortedArrayIndex (none beyond the keys), but the
// binary search is branchless and prefetches its next probes
// (detail/search.h). This isolates how much of the B+tree's and the RMI's
// advantage is the *data structure*, and how much a better search loop alone
// recovers.
// =============================================================================
#pragma once

#include <cstddef>
#include <string>

#include "learnedindex/detail/search.h"
#include "learnedindex/types.h"

namespace learnedindex {

class BranchlessSearchIndex {
 public:
  void build(KeyView sorted_keys) {
    validate_sorted_keys(sorted_keys);
    keys_ = sorted_keys;
  }

  Position lookup(Key key) const noexcept {
    // Step 1: lower_bound over the whole array, branch-free.
    const std::size_t r = detail::branchless_lower_bound(keys_.data(), keys_.size(), key);
    // Step 2: hit only if the slot exists and holds exactly this key.
    return (r < keys_.size() && keys_[r] == key) ? static_cast<Position>(r) : kNotFound;
  }

  std::string name() const { return "BranchlessBinarySearch"; }
  std::size_t memory_bytes() const noexcept { return sizeof(*this); }

 private:
  KeyView keys_;
};

}  // namespace learnedindex
