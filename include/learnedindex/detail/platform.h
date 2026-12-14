// =============================================================================
// detail/platform.h — low-level memory helpers shared by the Phase-2 indexes:
// cache-line constants, software prefetch, and an over-aligned allocator.
// =============================================================================
#pragma once

#include <cstddef>
#include <limits>
#include <new>
#include <vector>

namespace learnedindex {

// Cache-line size assumed when laying out hot data. 64 bytes is right for
// Snapdragon (Kryo/Oryon), other Cortex-A cores and x86. Apple M-series cores
// use 128-byte lines; structures that care (the S+tree nodes) are therefore
// 128-byte aligned. GCC 11 does not ship
// std::hardware_destructive_interference_size, so the value is spelled out.
inline constexpr std::size_t kCacheLineBytes = 64;

namespace detail {

// Software prefetch: tell the CPU to start loading the cache line holding `p`
// now, so the load is (partly) done by the time the data is needed. Used
// where the next address is known before the current step finishes:
// binary-search probes, the next tree node, a batch of independent lookups.
inline void prefetch_read(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, /*rw=*/0, /*locality=*/3);  // read, keep in all cache levels
#else
  (void)p;  // no portable equivalent; prefetching is only a hint
#endif
}

// -----------------------------------------------------------------------------
// AlignedAllocator<T, Align> — a std::allocator replacement whose storage
// starts on an `Align`-byte boundary (C++17 aligned operator new). Combined
// with std::vector it gives contiguous arrays whose first element is
// cache-line aligned, so the position of every element within cache lines is
// known and fixed.
// -----------------------------------------------------------------------------
template <class T, std::size_t Align>
class AlignedAllocator {
  static_assert(Align >= alignof(T), "alignment must be at least alignof(T)");
  static_assert((Align & (Align - 1)) == 0, "alignment must be a power of two");

 public:
  using value_type = T;

  // Allocators of other element types with the same alignment, required by
  // the allocator interface because Align is a non-type template parameter.
  template <class U>
  struct rebind {
    using other = AlignedAllocator<U, Align>;
  };

  AlignedAllocator() noexcept = default;
  template <class U>
  AlignedAllocator(const AlignedAllocator<U, Align>& /*other*/) noexcept {}  // NOLINT

  // Allocate uninitialised, Align-aligned storage for n objects.
  T* allocate(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
    return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Align}));
  }

  // Release storage obtained from allocate().
  void deallocate(T* p, std::size_t /*n*/) noexcept {
    ::operator delete(p, std::align_val_t{Align});
  }

  // Stateless: any two instances can free each other's memory.
  template <class U>
  bool operator==(const AlignedAllocator<U, Align>& /*o*/) const noexcept {
    return true;
  }
  template <class U>
  bool operator!=(const AlignedAllocator<U, Align>& /*o*/) const noexcept {
    return false;
  }
};

}  // namespace detail

// A std::vector whose data() is Align-byte aligned.
template <class T, std::size_t Align = kCacheLineBytes>
using AlignedVector = std::vector<T, detail::AlignedAllocator<T, Align>>;

}  // namespace learnedindex
