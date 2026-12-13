// =============================================================================
// btree_index.cpp — bottom-up bulk loading of the read-only B+tree.
// =============================================================================
#include "learnedindex/btree_index.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace learnedindex {

BPlusTree::InternalNode::InternalNode(std::size_t order)
    : Node(/*leaf=*/false), keys(order - 1), children(order) {}

BPlusTree::LeafNode::LeafNode(std::size_t capacity)
    : Node(/*leaf=*/true), keys(capacity), values(capacity) {}

BPlusTree::BPlusTree(std::size_t order) : order_(order) {
  if (order < 4) throw std::invalid_argument("order must be >= 4, got " + std::to_string(order));
}

// Defined here, where Node is a complete type, so unique_ptr<Node> can be
// destroyed and moved.
BPlusTree::~BPlusTree() = default;
BPlusTree::BPlusTree(BPlusTree&&) noexcept = default;
BPlusTree& BPlusTree::operator=(BPlusTree&&) noexcept = default;

Key BPlusTree::first_key(const Node* node) noexcept {
  // Follow the left-most child pointers down to a leaf; its first key is the
  // smallest key in this subtree.
  while (!node->is_leaf) node = static_cast<const InternalNode*>(node)->children[0].get();
  return static_cast<const LeafNode*>(node)->keys[0];
}

void BPlusTree::build(KeyView sorted_keys) {
  validate_sorted_keys(sorted_keys);
  const std::size_t n = sorted_keys.size();
  const std::size_t leaf_cap = order_ - 1;
  memory_bytes_ = 0;

  // ---- Level 0: leaves ------------------------------------------------------
  // Chop the sorted array into consecutive runs of leaf_cap keys. Each leaf
  // stores its keys and their global positions.
  const std::size_t num_leaves = (n + leaf_cap - 1) / leaf_cap;  // ceil(n / cap)
  std::vector<std::unique_ptr<Node>> level;
  level.reserve(num_leaves);
  for (std::size_t li = 0; li < num_leaves; ++li) {
    const std::size_t from = li * leaf_cap;
    const std::size_t to = std::min(from + leaf_cap, n);

    auto leaf = std::make_unique<LeafNode>(leaf_cap);
    std::copy(sorted_keys.begin() + from, sorted_keys.begin() + to, leaf->keys.begin());
    for (std::size_t i = from; i < to; ++i) leaf->values[i - from] = static_cast<Position>(i);
    leaf->num_keys = to - from;

    // Memory: the node object plus the capacity of both arrays.
    memory_bytes_ += sizeof(LeafNode) + leaf->keys.capacity() * sizeof(Key) +
                     leaf->values.capacity() * sizeof(Position);
    level.push_back(std::move(leaf));
  }
  height_ = 1;

  // ---- Levels 1..h: internal nodes ------------------------------------------
  // Group every `order_` consecutive nodes under a new parent until a single
  // root remains. The separator before child c is the first key of child c.
  while (level.size() > 1) {
    const std::size_t num_parents = (level.size() + order_ - 1) / order_;
    std::vector<std::unique_ptr<Node>> next_level;
    next_level.reserve(num_parents);

    for (std::size_t pi = 0; pi < num_parents; ++pi) {
      const std::size_t from = pi * order_;
      const std::size_t to = std::min(from + order_, level.size());
      const std::size_t child_count = to - from;

      auto parent = std::make_unique<InternalNode>(order_);
      for (std::size_t c = 0; c < child_count; ++c) {
        // Read the separator before moving the child into its parent.
        if (c > 0) parent->keys[c - 1] = first_key(level[from + c].get());
        parent->children[c] = std::move(level[from + c]);
      }
      parent->num_keys = child_count - 1;

      memory_bytes_ += sizeof(InternalNode) + parent->keys.capacity() * sizeof(Key) +
                       parent->children.capacity() * sizeof(std::unique_ptr<Node>);
      next_level.push_back(std::move(parent));
    }
    level = std::move(next_level);
    ++height_;
  }
  root_ = std::move(level.front());
}

std::string BPlusTree::name() const { return "BPlusTree(order=" + std::to_string(order_) + ")"; }

}  // namespace learnedindex
