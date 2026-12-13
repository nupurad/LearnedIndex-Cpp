// =============================================================================
// sorted_array_index.h — baseline 1: plain binary search over the keys.
//
// It needs no extra memory: the sorted array *is* the index. Every other
// index has to beat this one to justify its memory.
// =============================================================================
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>

#include "learnedindex/types.h"

namespace learnedindex {

class SortedArrayIndex {
 public:
  // Remembers the keys after checking that they are sorted.
  void build(KeyView sorted_keys) {
    validate_sorted_keys(sorted_keys);
    keys_ = sorted_keys;
  }

  // O(log n) search: std::lower_bound finds the first key >= `key`, and an
  // equality check then decides hit or miss.
  Position lookup(Key key) const noexcept {
    const Key* it = std::lower_bound(keys_.begin(), keys_.end(), key);
    if (it == keys_.end() || *it != key) return kNotFound;
    return static_cast<Position>(it - keys_.begin());
  }

  std::string name() const { return "SortedArrayBinarySearch"; }

  // Only the view itself; the keys belong to the caller.
  std::size_t memory_bytes() const noexcept { return sizeof(*this); }

 private:
  KeyView keys_;  // non-owning view of the sorted keys
};

}  // namespace learnedindex
