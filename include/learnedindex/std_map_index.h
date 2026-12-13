// =============================================================================
// std_map_index.h — baseline 3: std::map<Key, Position>, a red-black tree.
//
// This is the C++ counterpart of java.util.TreeMap: one heap node per key,
// O(log n) pointer-chasing lookups. It is the textbook balanced-tree index
// that learned indexes are usually compared against.
//
// Memory accounting is *measured*, not estimated: the map uses a counting
// allocator that records every byte it requests.
// =============================================================================
#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "learnedindex/types.h"

namespace learnedindex {

// -----------------------------------------------------------------------------
// CountingAllocator — std::allocator plus a shared byte counter. All rebound
// copies (std::map allocates nodes, not pairs) share the same counter.
// -----------------------------------------------------------------------------
template <class T>
class CountingAllocator {
 public:
  using value_type = T;

  // Each allocator holds a shared pointer to the running total.
  explicit CountingAllocator(std::shared_ptr<std::size_t> counter) noexcept
      : counter_(std::move(counter)) {}

  // Rebinding constructor, used when std::map converts the allocator to its
  // internal node type. The counter is shared, not copied.
  template <class U>
  CountingAllocator(const CountingAllocator<U>& other) noexcept  // NOLINT
      : counter_(other.counter()) {}

  // Allocate storage for n objects and add the bytes to the counter.
  T* allocate(std::size_t n) {
    *counter_ += n * sizeof(T);
    return std::allocator<T>{}.allocate(n);
  }

  // Release storage and subtract the bytes from the counter.
  void deallocate(T* p, std::size_t n) noexcept {
    *counter_ -= n * sizeof(T);
    std::allocator<T>{}.deallocate(p, n);
  }

  const std::shared_ptr<std::size_t>& counter() const noexcept { return counter_; }

  // Two allocators are interchangeable when they share a counter.
  template <class U>
  bool operator==(const CountingAllocator<U>& o) const noexcept { return counter_ == o.counter(); }
  template <class U>
  bool operator!=(const CountingAllocator<U>& o) const noexcept { return !(*this == o); }

 private:
  std::shared_ptr<std::size_t> counter_;
};

class StdMapIndex {
 public:
  StdMapIndex() : bytes_(std::make_shared<std::size_t>(0)), map_(Alloc(bytes_)) {}

  // Inserts every (key, position) pair. The input is sorted, so each insert
  // goes in at end() with a hint, making the whole build O(n) instead of
  // O(n log n).
  void build(KeyView sorted_keys) {
    validate_sorted_keys(sorted_keys);
    map_.clear();
    for (std::size_t i = 0; i < sorted_keys.size(); ++i) {
      map_.emplace_hint(map_.end(), sorted_keys[i], static_cast<Position>(i));
    }
  }

  // Tree search for the key.
  Position lookup(Key key) const noexcept {
    const auto it = map_.find(key);
    return it == map_.end() ? kNotFound : it->second;
  }

  std::string name() const { return "std::map"; }

  // Bytes requested from the allocator (all tree nodes) plus the map object.
  std::size_t memory_bytes() const noexcept { return *bytes_ + sizeof(map_); }

 private:
  using Alloc = CountingAllocator<std::pair<const Key, Position>>;
  std::shared_ptr<std::size_t> bytes_;  // declared before map_: initialised first
  std::map<Key, Position, std::less<Key>, Alloc> map_;
};

}  // namespace learnedindex
