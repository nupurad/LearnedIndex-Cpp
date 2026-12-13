// =============================================================================
// btree_index.h — baseline 2: a bulk-loaded, read-only B+tree.
//
// Phase-1 layout (a direct port of the Java version): each node is its own
// heap allocation, and internal nodes hold owning pointers to their children.
// A lookup is therefore a pointer chase of `height` dependent loads, each of
// which can miss the cache. Phase 2 replaces this with one flat,
// cache-line-aligned array and measures the difference.
//
// Node shapes for order m:
//   * internal node: up to m children and m-1 separator keys
//   * leaf node:     up to m-1 (key, position) pairs
// Separator keys[i] is the smallest key in children[i + 1], so the child to
// descend into is the number of separators <= the search key (upper_bound).
// =============================================================================
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "learnedindex/types.h"

namespace learnedindex {

class BPlusTree {
 public:
  static constexpr std::size_t kDefaultOrder = 256;

  // `order` is the maximum fan-out; it must be at least 4 (otherwise throws
  // std::invalid_argument).
  explicit BPlusTree(std::size_t order = kDefaultOrder);

  // Out-of-line special members, because Node is incomplete here.
  ~BPlusTree();
  BPlusTree(BPlusTree&&) noexcept;
  BPlusTree& operator=(BPlusTree&&) noexcept;
  BPlusTree(const BPlusTree&) = delete;
  BPlusTree& operator=(const BPlusTree&) = delete;

  // Bulk-loads the tree bottom-up from sorted keys in O(n): fills leaves left
  // to right, then builds each parent level until one root remains.
  void build(KeyView sorted_keys);

  // Descends from the root to a leaf, then searches inside the leaf.
  Position lookup(Key key) const noexcept;

  std::string name() const;

  // Exact bytes of every node object plus the capacity of its arrays (heap
  // allocator headers not included).
  std::size_t memory_bytes() const noexcept { return memory_bytes_; }

  // Number of levels, including the leaf level.
  std::size_t height() const noexcept { return height_; }

 private:
  // Common base so a child pointer can refer to either node kind. The
  // is_leaf tag replaces Java's `instanceof` with a single byte compare.
  struct Node {
    explicit Node(bool leaf) noexcept : is_leaf(leaf) {}
    virtual ~Node() = default;
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;
    bool is_leaf;
  };

  struct InternalNode final : Node {
    explicit InternalNode(std::size_t order);
    std::vector<Key> keys;                        // separators, capacity m-1
    std::vector<std::unique_ptr<Node>> children;  // capacity m
    std::size_t num_keys = 0;                     // separators in use
  };

  struct LeafNode final : Node {
    explicit LeafNode(std::size_t capacity);
    std::vector<Key> keys;         // sorted keys, capacity m-1
    std::vector<Position> values;  // position of each key in the input array
    std::size_t num_keys = 0;      // pairs in use
  };

  // Smallest key stored under `node` (follows children[0] down to a leaf).
  static Key first_key(const Node* node) noexcept;

  // Index of the first separator strictly greater than `key`.
  static std::size_t upper_bound(const Key* keys, std::size_t n, Key key) noexcept;

  // Index of `key` in keys[0, n), or n if absent.
  static std::size_t find_exact(const Key* keys, std::size_t n, Key key) noexcept;

  std::size_t order_;
  std::unique_ptr<Node> root_;
  std::size_t height_ = 0;
  std::size_t memory_bytes_ = 0;
};

// -----------------------------------------------------------------------------
// Inline definitions. They live in the header so that a benchmark templated on
// BPlusTree can inline the whole lookup.
// -----------------------------------------------------------------------------

inline std::size_t BPlusTree::upper_bound(const Key* keys, std::size_t n, Key key) noexcept {
  // Classic half-open binary search over [lo, hi).
  std::size_t lo = 0;
  std::size_t hi = n;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;  // overflow-safe midpoint
    if (keys[mid] <= key) {
      lo = mid + 1;  // separator <= key: the answer is to the right
    } else {
      hi = mid;      // separator > key: mid might be the answer
    }
  }
  return lo;
}

inline std::size_t BPlusTree::find_exact(const Key* keys, std::size_t n, Key key) noexcept {
  // Binary search over the closed range [lo, hi], tracked in signed
  // arithmetic so that hi = mid - 1 can drop below lo safely.
  std::ptrdiff_t lo = 0;
  std::ptrdiff_t hi = static_cast<std::ptrdiff_t>(n) - 1;
  while (lo <= hi) {
    const std::ptrdiff_t mid = lo + (hi - lo) / 2;
    const Key v = keys[mid];
    if (v < key) {
      lo = mid + 1;
    } else if (v > key) {
      hi = mid - 1;
    } else {
      return static_cast<std::size_t>(mid);  // exact hit
    }
  }
  return n;  // miss
}

inline Position BPlusTree::lookup(Key key) const noexcept {
  // Step 1: walk down the internal levels. Each step is a binary search over
  // at most m-1 separators followed by a dependent pointer load.
  const Node* node = root_.get();
  while (!node->is_leaf) {
    const auto* in = static_cast<const InternalNode*>(node);
    const std::size_t child = upper_bound(in->keys.data(), in->num_keys, key);
    node = in->children[child].get();
  }
  // Step 2: exact search inside the leaf, then map the hit to its position.
  const auto* leaf = static_cast<const LeafNode*>(node);
  const std::size_t slot = find_exact(leaf->keys.data(), leaf->num_keys, key);
  return slot == leaf->num_keys ? kNotFound : leaf->values[slot];
}

}  // namespace learnedindex
