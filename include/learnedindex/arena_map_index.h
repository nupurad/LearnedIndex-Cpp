// =============================================================================
// arena_map_index.h — Phase 3: std::pmr::map with its nodes in a bump arena.
//
// Part of the "why is std::map slower than Java's TreeMap?" investigation.
// A std::map node holds 48 bytes of payload (3 pointers, a colour, and the
// key/position pair), but glibc malloc adds a 16-byte chunk header, so the
// nodes sit 64 bytes apart. A JVM allocates objects by bumping a pointer in a
// thread-local buffer, with no per-object malloc header.
// std::pmr::monotonic_buffer_resource does the same in C++. It packs nodes
// back to back at 48 bytes each, and freeing is a no-op until the whole
// arena is released.
//
// MapLayout::kTreeOrderCopy works as in StdMapIndex: the finished map is
// copied into a fresh arena, so nodes are laid out in depth-first tree order.
// =============================================================================
#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <memory_resource>
#include <string>

#include "learnedindex/std_map_index.h"
#include "learnedindex/types.h"

namespace learnedindex {

// A memory_resource that forwards to another one and counts the bytes
// requested through it. It sits between the map and the arena, so memory
// reports count node bytes exactly (not arena slack).
class CountingResource final : public std::pmr::memory_resource {
 public:
  explicit CountingResource(std::pmr::memory_resource* upstream) noexcept : upstream_(upstream) {}
  std::size_t bytes() const noexcept { return bytes_; }

 private:
  void* do_allocate(std::size_t bytes, std::size_t align) override {
    bytes_ += bytes;
    return upstream_->allocate(bytes, align);
  }
  void do_deallocate(void* p, std::size_t bytes, std::size_t align) override {
    bytes_ -= bytes;
    upstream_->deallocate(p, bytes, align);
  }
  bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }

  std::pmr::memory_resource* upstream_;
  std::size_t bytes_ = 0;
};

class ArenaMapIndex {
 public:
  explicit ArenaMapIndex(MapLayout layout = MapLayout::kInsertionOrder) : layout_(layout) {}

  void build(KeyView sorted_keys) {
    validate_sorted_keys(sorted_keys);
    // Step 1: a fresh arena and map. The previous map is released before the
    // arena it lives in.
    map_.reset();
    counter_.reset();
    arena_.reset();
    auto first_arena = std::make_unique<std::pmr::monotonic_buffer_resource>();
    auto first_counter = std::make_unique<CountingResource>(first_arena.get());
    auto first = std::make_unique<Map>(first_counter.get());
    // Step 2: sorted inserts at end(): O(n), nodes allocated in key order.
    for (std::size_t i = 0; i < sorted_keys.size(); ++i) {
      first->emplace_hint(first->end(), sorted_keys[i], static_cast<Position>(i));
    }
    if (layout_ == MapLayout::kTreeOrderCopy) {
      // Step 3 (optional): copy into a second arena (copying walks the tree
      // depth-first, so nodes are re-allocated in tree order), then drop the
      // first map together with its arena.
      arena_ = std::make_unique<std::pmr::monotonic_buffer_resource>();
      counter_ = std::make_unique<CountingResource>(arena_.get());
      map_ = std::make_unique<Map>(*first, counter_.get());
      first.reset();
    } else {
      arena_ = std::move(first_arena);
      counter_ = std::move(first_counter);
      map_ = std::move(first);
    }
  }

  Position lookup(Key key) const noexcept {
    const auto it = map_->find(key);
    return it == map_->end() ? kNotFound : it->second;
  }

  std::string name() const {
    return layout_ == MapLayout::kTreeOrderCopy ? "std::pmr::map(arena, tree-order nodes)"
                                                : "std::pmr::map(arena)";
  }

  // Bytes the map requested from the arena (exactly the nodes) plus the map
  // object. Arena slack from geometric growth is not included.
  std::size_t memory_bytes() const noexcept {
    return (counter_ ? counter_->bytes() : 0) + sizeof(Map);
  }

 private:
  using Map = std::pmr::map<Key, Position>;
  MapLayout layout_;
  // Destruction order matters: map before counter before arena. Members are
  // destroyed in reverse declaration order, so the arena is declared first.
  std::unique_ptr<std::pmr::monotonic_buffer_resource> arena_;
  std::unique_ptr<CountingResource> counter_;
  std::unique_ptr<Map> map_;
};

}  // namespace learnedindex
