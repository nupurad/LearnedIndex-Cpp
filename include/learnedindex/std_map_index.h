// =============================================================================
// std_map_index.h — baseline 3: std::map<Key, Position>, a red-black tree.
//
// This is the C++ counterpart of java.util.TreeMap: one heap node per key,
// O(log n) pointer-chasing lookups. It is the textbook balanced-tree index
// that learned indexes are usually compared against.
//
// Memory accounting is *measured*, not estimated: the map uses a counting
// allocator that records every byte it requests.
//
// Phase 3 adds a node-layout experiment (MapLayout). Inserting sorted keys
// allocates the nodes in key order, so the heap address of a node has
// nothing to do with its depth in the tree, and every step of a lookup lands
// on an unrelated cache line. kTreeOrderCopy rebuilds the map by copying it,
// and libstdc++'s copy allocates nodes in a depth-first walk of the tree, so
// a node's right child usually sits right next to it in memory. This
// reproduces what a copying garbage collector (as in the JVM) does to
// java.util.TreeMap.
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
  bool operator==(const CountingAllocator<U>& o) const noexcept {
    return counter_ == o.counter();
  }
  template <class U>
  bool operator!=(const CountingAllocator<U>& o) const noexcept {
    return !(*this == o);
  }

 private:
  std::shared_ptr<std::size_t> counter_;
};

// Heap placement of the tree nodes (see the file comment).
enum class MapLayout {
  kInsertionOrder,  // nodes allocated in key order (the natural build)
  kTreeOrderCopy,   // nodes re-allocated in depth-first tree order
};

class StdMapIndex {
 public:
  explicit StdMapIndex(MapLayout layout = MapLayout::kInsertionOrder)
      : layout_(layout), bytes_(std::make_shared<std::size_t>(0)), map_(Alloc(bytes_)) {}

  // Inserts every (key, position) pair. The input is sorted, so each insert
  // goes in at end() with a hint, making the whole build O(n) instead of
  // O(n log n).
  void build(KeyView sorted_keys) {
    validate_sorted_keys(sorted_keys);
    map_.clear();
    for (std::size_t i = 0; i < sorted_keys.size(); ++i) {
      map_.emplace_hint(map_.end(), sorted_keys[i], static_cast<Position>(i));
    }
    if (layout_ == MapLayout::kTreeOrderCopy) {
      // Copy-construct a second map (its nodes are allocated in tree order),
      // move it into place, and let the key-ordered original be freed.
      Map relaid(map_);
      map_ = std::move(relaid);
    }
  }

  // Tree search for the key.
  Position lookup(Key key) const noexcept {
    const auto it = map_.find(key);
    return it == map_.end() ? kNotFound : it->second;
  }

  std::string name() const {
    return layout_ == MapLayout::kTreeOrderCopy ? "std::map(tree-order nodes)" : "std::map";
  }

  // Bytes requested from the allocator (all tree nodes) plus the map object.
  // (sizeof(map_) is intended: the size of the map object itself.)
  std::size_t memory_bytes() const noexcept {
    return *bytes_ + sizeof(map_);  // NOLINT(bugprone-sizeof-container)
  }

 private:
  using Alloc = CountingAllocator<std::pair<const Key, Position>>;
  using Map = std::map<Key, Position, std::less<Key>, Alloc>;
  MapLayout layout_;
  std::shared_ptr<std::size_t> bytes_;  // declared before map_: initialised first
  Map map_;
};

}  // namespace learnedindex
