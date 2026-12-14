// =============================================================================
// splus_tree.h — Phase 2 B+tree: a pointer-free, cache-aligned "S+tree".
//
// The Phase-1 B+tree stores every node as its own heap object reached through
// a pointer. This one stores the whole tree in ONE 128-byte-aligned array and
// replaces pointers with arithmetic:
//
//   * every node holds exactly B = 16 keys (128 bytes = 2 x 64-byte cache
//     lines, or 1 x 128-byte line on Apple M-series), padded with INT64_MAX;
//   * an internal node has B + 1 = 17 children, and child c of node i on the
//     next level down is simply node i * 17 + c (no pointer to load, so the
//     address of the next node is known one step earlier);
//   * levels are stored root first, each level contiguous;
//   * the leaf level is a copy of the sorted keys, so a leaf slot's index *is*
//     the key's position and no separate "values" array is needed.
//
// Searching a node is a SIMD count of the keys smaller than the query
// (simd::count_less_16): 8 NEON compares, no branches. That count is both
// the child to descend into and, at the leaf, the offset of the lower bound.
//
// The layout follows the "static B-tree" design popularised by Algorithmica
// (S. Slotin, "Algorithms for Modern Hardware").
//
// Phase 3: the node array can be placed in 2 MB transparent huge pages
// (constructor argument), so the whole tree is covered by a handful of TLB
// entries.
// =============================================================================
#pragma once

#include <array>
#include <cstddef>
#include <string>

#include "learnedindex/detail/platform.h"
#include "learnedindex/detail/simd.h"
#include "learnedindex/sys/huge_pages.h"
#include "learnedindex/types.h"

namespace learnedindex {

class SPlusTree {
 public:
  static constexpr std::size_t kNodeKeys = 16;           // B: keys per node
  static constexpr std::size_t kFanout = kNodeKeys + 1;  // children per internal node
  static constexpr std::size_t kNodeAlign = 128;         // byte alignment of the node array
  static constexpr std::size_t kMaxLevels = 16;          // 17^15 nodes is far beyond kMaxKeys
  static constexpr std::size_t kBatchGroup = 16;         // queries interleaved per batch group

  // `pages` selects 4 KB (default) or 2 MB transparent huge pages for the
  // node array (Linux only; elsewhere it is ignored).
  explicit SPlusTree(sys::PageSize pages = sys::PageSize::kDefault)
      : nodes_(sys::PageAllocator<Key, kNodeAlign>(pages)), pages_(pages) {}

  // Builds all levels bottom-up from the sorted keys in O(n).
  void build(KeyView sorted_keys);

  // Single lookup: one SIMD node search per level.
  Position lookup(Key key) const noexcept;

  // Answers `count` queries, writing out[i] = lookup(queries[i]). Groups of
  // kBatchGroup queries descend the tree level by level together, and each
  // query prefetches its next node, so up to 16 cache misses are in flight
  // at once instead of one.
  void lookup_batch(const Key* queries, std::size_t count, Position* out) const noexcept;

  std::string name() const {
    return pages_ == sys::PageSize::kHuge ? "S+Tree(B=16,2M-pages)" : "S+Tree(B=16)";
  }

  // The node array (leaf copy of the keys included) plus the object itself.
  std::size_t memory_bytes() const noexcept {
    return sizeof(*this) + nodes_.capacity() * sizeof(Key);
  }

  std::size_t height() const noexcept { return height_; }
  const Key* data() const noexcept { return nodes_.data(); }

 private:
  // First key of level `level` (0 = root) inside nodes_.
  const Key* level_ptr(std::size_t level) const noexcept {
    return nodes_.data() + level_offset_[level];
  }

  sys::PageVector<Key, kNodeAlign> nodes_;              // every level, root first
  sys::PageSize pages_ = sys::PageSize::kDefault;       // page size of nodes_
  std::array<std::size_t, kMaxLevels> level_offset_{};  // start of each level, in keys
  std::size_t height_ = 0;                              // number of levels incl. leaves
  std::size_t n_ = 0;                                   // real (unpadded) key count
};

inline Position SPlusTree::lookup(Key key) const noexcept {
  // Step 1: descend the internal levels. The SIMD rank of the key inside a
  // node is the index of the child to visit, and the child's address is
  // computed, not loaded.
  std::size_t node = 0;
  for (std::size_t level = 0; level + 1 < height_; ++level) {
    const Key* keys = level_ptr(level) + node * kNodeKeys;
    node = node * kFanout + simd::count_less_16(keys, key);
  }
  // Step 2: inside the leaf, the rank is the lower-bound offset; the global
  // position is leaf_index * 16 + offset.
  const Key* leaves = level_ptr(height_ - 1);
  const std::size_t rank = node * kNodeKeys + simd::count_less_16(leaves + node * kNodeKeys, key);
  // Step 3: a hit if that slot is a real key equal to the query.
  return (rank < n_ && leaves[rank] == key) ? static_cast<Position>(rank) : kNotFound;
}

}  // namespace learnedindex
