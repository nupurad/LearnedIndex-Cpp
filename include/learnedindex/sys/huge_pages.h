// =============================================================================
// sys/huge_pages.h — opt-in 2 MB transparent huge pages (THP) for big arrays.
//
// Why: a lookup in an 8 MB key array touches pages at random. With 4 KB
// pages that is 2,048 pages, more than the data TLB covers, so most lookups
// also pay a page-table walk (a TLB miss). With 2 MB pages the whole array
// needs just 4 TLB entries.
//
// How: Linux backs an anonymous mapping with huge pages when it is 2 MB
// aligned and marked with madvise(MADV_HUGEPAGE). That flag is honoured even
// in the common "madvise" THP mode. No root access and no reserved hugetlbfs
// pool are needed. If THP is disabled or memory is fragmented, the kernel
// silently uses 4 KB pages; huge_page_bytes() reports what was actually
// granted.
//
// PageAllocator<T, Align> is a stateful allocator that takes this path for
// allocations of at least 2 MB when constructed with PageSize::kHuge, and
// uses ordinary aligned operator new otherwise.
// =============================================================================
#pragma once

#include <cstddef>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace learnedindex::sys {

inline constexpr std::size_t kHugePageBytes = std::size_t{2} << 20;  // 2 MiB

enum class PageSize {
  kDefault,  // regular allocation (4 KB pages on most Linux systems)
  kHuge,     // 2 MB-aligned mmap + MADV_HUGEPAGE for large allocations
};

// Allocates `bytes` aligned to `align` (power of two, <= 2 MB). With kHuge and
// bytes >= kHugePageBytes the memory comes from a 2 MB-aligned anonymous
// mapping advised for huge pages. Throws std::bad_alloc on failure.
void* allocate(std::size_t bytes, std::size_t align, PageSize pages);

// Releases memory from allocate(), called with the same bytes/align/pages.
void deallocate(void* p, std::size_t bytes, std::size_t align, PageSize pages) noexcept;

// True when allocate() takes the huge-page path for this request.
inline bool uses_huge_path(std::size_t bytes, PageSize pages) noexcept {
#if defined(__linux__)
  return pages == PageSize::kHuge && bytes >= kHugePageBytes;
#else
  (void)bytes;
  (void)pages;
  return false;
#endif
}

// Bytes of the mapping containing `p` that the kernel backs with huge pages
// right now (AnonHugePages in /proc/self/smaps), or 0 if unknown or none.
std::size_t huge_page_bytes(const void* p);

// System THP policy, e.g. "madvise" (from
// /sys/kernel/mm/transparent_hugepage/enabled), or "unavailable".
std::string transparent_hugepage_mode();

// -----------------------------------------------------------------------------
// PageAllocator — std::vector-compatible, stateful (remembers PageSize).
// -----------------------------------------------------------------------------
template <class T, std::size_t Align = alignof(T)>
class PageAllocator {
 public:
  using value_type = T;
  template <class U>
  struct rebind {
    using other = PageAllocator<U, Align>;
  };

  PageAllocator() noexcept = default;
  explicit PageAllocator(PageSize pages) noexcept : pages_(pages) {}
  template <class U>
  PageAllocator(const PageAllocator<U, Align>& other) noexcept : pages_(other.pages()) {}  // NOLINT

  T* allocate(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
    return static_cast<T*>(sys::allocate(n * sizeof(T), Align, pages_));
  }
  void deallocate(T* p, std::size_t n) noexcept {
    sys::deallocate(p, n * sizeof(T), Align, pages_);
  }

  PageSize pages() const noexcept { return pages_; }

  // Memory from one PageSize can only be freed by an allocator of the same.
  template <class U>
  bool operator==(const PageAllocator<U, Align>& o) const noexcept {
    return pages_ == o.pages();
  }
  template <class U>
  bool operator!=(const PageAllocator<U, Align>& o) const noexcept {
    return pages_ != o.pages();
  }

  // Copies of a container keep its page policy.
  using propagate_on_container_copy_assignment = std::true_type;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;

 private:
  PageSize pages_ = PageSize::kDefault;
};

// A vector whose storage may live in huge pages.
template <class T, std::size_t Align = alignof(T)>
using PageVector = std::vector<T, PageAllocator<T, Align>>;

}  // namespace learnedindex::sys
