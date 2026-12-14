// =============================================================================
// splus_tree.cpp — construction and batched lookup of the S+tree.
// =============================================================================
#include "learnedindex/splus_tree.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace learnedindex {

namespace {
// Padding value for unused key slots. It never compares less than any query,
// so a padded slot is never counted and never descended into.
constexpr Key kPad = std::numeric_limits<Key>::max();

// ceil(a / b) for positive integers.
constexpr std::size_t ceil_div(std::size_t a, std::size_t b) { return (a + b - 1) / b; }
}  // namespace

void SPlusTree::build(KeyView sorted_keys) {
  validate_sorted_keys(sorted_keys);
  n_ = sorted_keys.size();

  // ---- Step 1: node count of every level, bottom-up ------------------------
  // Leaves hold 16 keys each; each parent level has ceil(children / 17) nodes,
  // until one root remains.
  std::vector<std::size_t> nodes_per_level{ceil_div(n_, kNodeKeys)};  // [0] = leaves
  while (nodes_per_level.back() > 1) {
    nodes_per_level.push_back(ceil_div(nodes_per_level.back(), kFanout));
  }
  height_ = nodes_per_level.size();
  if (height_ > kMaxLevels) throw std::invalid_argument("SPlusTree: too many levels");

  // ---- Step 2: lay the levels out root first in one aligned array -----------
  // level_offset_[0] is the root; level_offset_[height_-1] is the leaf level.
  std::size_t total_keys = 0;
  for (std::size_t level = 0; level < height_; ++level) {
    level_offset_[level] = total_keys;
    total_keys += nodes_per_level[height_ - 1 - level] * kNodeKeys;
  }
  nodes_.assign(total_keys, kPad);  // every slot starts as padding
  nodes_.shrink_to_fit();

  // ---- Step 3: leaf level = the sorted keys (tail padded) ------------------
  Key* leaves = nodes_.data() + level_offset_[height_ - 1];
  std::copy(sorted_keys.begin(), sorted_keys.end(), leaves);

  // ---- Step 4: internal levels ----------------------------------------------
  // For node i on a level h >= 1 above the leaves, separator k is the
  // smallest key in its child k + 1. The smallest key of any subtree is the
  // first key of its left-most leaf. For node j at height h-1 that leaf is
  // j * 17^(h-1), so it is read straight from the leaf array.
  std::size_t leaf_span = 1;  // 17^(h-1): leaves under one node at height h-1
  for (std::size_t h = 1; h < height_; ++h) {
    const std::size_t children = nodes_per_level[h - 1];  // nodes on the level below
    Key* level = nodes_.data() + level_offset_[height_ - 1 - h];
    for (std::size_t i = 0; i < nodes_per_level[h]; ++i) {
      for (std::size_t k = 0; k < kNodeKeys; ++k) {
        const std::size_t child = i * kFanout + k + 1;
        if (child >= children) break;  // missing child: leave kPad
        level[i * kNodeKeys + k] = leaves[child * leaf_span * kNodeKeys];
      }
    }
    leaf_span *= kFanout;
  }
}

void SPlusTree::lookup_batch(const Key* queries, std::size_t count, Position* out) const noexcept {
  const Key* leaves = level_ptr(height_ - 1);
  std::size_t node[kBatchGroup];

  for (std::size_t base = 0; base < count; base += kBatchGroup) {
    const std::size_t g = std::min(kBatchGroup, count - base);
    std::fill(node, node + g, std::size_t{0});

    // Walk the levels in lock-step: on each level, every query in the group
    // takes one step and prefetches the node it will need on the next level.
    // The g cache misses of a level therefore overlap instead of queueing.
    for (std::size_t level = 0; level + 1 < height_; ++level) {
      const Key* cur = level_ptr(level);
      const Key* next = level_ptr(level + 1);
      for (std::size_t i = 0; i < g; ++i) {
        node[i] =
            node[i] * kFanout + simd::count_less_16(cur + node[i] * kNodeKeys, queries[base + i]);
        const Key* target = next + node[i] * kNodeKeys;
        detail::prefetch_read(target);      // first 64-byte half of the node
        detail::prefetch_read(target + 8);  // second half
      }
    }
    // Leaf step, identical to lookup().
    for (std::size_t i = 0; i < g; ++i) {
      const Key q = queries[base + i];
      const std::size_t rank =
          node[i] * kNodeKeys + simd::count_less_16(leaves + node[i] * kNodeKeys, q);
      out[base + i] = (rank < n_ && leaves[rank] == q) ? static_cast<Position>(rank) : kNotFound;
    }
  }
}

}  // namespace learnedindex
