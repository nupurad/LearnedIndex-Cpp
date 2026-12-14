// =============================================================================
// sys/huge_pages.cpp — 2 MB-aligned anonymous mappings with MADV_HUGEPAGE.
// =============================================================================
#include "learnedindex/sys/huge_pages.h"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace learnedindex::sys {

namespace {
// Rounds v up to a multiple of the power of two `a`.
[[maybe_unused]] constexpr std::size_t round_up(std::size_t v, std::size_t a) {
  return (v + a - 1) & ~(a - 1);
}
}  // namespace

void* allocate(std::size_t bytes, std::size_t align, PageSize pages) {
#if defined(__linux__)
  if (uses_huge_path(bytes, pages)) {
    // Step 1: over-reserve by one huge page, so a 2 MB-aligned range of the
    // rounded size is guaranteed to fit inside the mapping.
    const std::size_t len = round_up(bytes, kHugePageBytes);
    void* raw = mmap(nullptr, len + kHugePageBytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) throw std::bad_alloc();
    // Step 2: trim the unaligned head and the unused tail, keeping exactly
    // [aligned, aligned + len). The aligned address is derived by pointer
    // arithmetic on `raw` (not by casting an integer back to a pointer), so
    // the compiler keeps the pointer's provenance.
    const auto start = reinterpret_cast<std::uintptr_t>(raw);
    const std::size_t head = round_up(start, kHugePageBytes) - start;
    const std::size_t tail = kHugePageBytes - head;
    char* aligned = static_cast<char*>(raw) + head;
    if (head != 0) munmap(raw, head);
    if (tail != 0) munmap(aligned + len, tail);
    void* p = aligned;
    // Step 3: ask for huge pages. The kernel allocates them on first touch.
    // Failure is not fatal: the memory is still usable with 4 KB pages.
    (void)madvise(p, len, MADV_HUGEPAGE);
    return p;
  }
#endif
  (void)pages;
  return ::operator new(bytes, std::align_val_t{align});
}

void deallocate(void* p, std::size_t bytes, std::size_t align, PageSize pages) noexcept {
  if (p == nullptr) return;
#if defined(__linux__)
  if (uses_huge_path(bytes, pages)) {
    munmap(p, round_up(bytes, kHugePageBytes));
    return;
  }
#endif
  (void)bytes;
  (void)pages;
  ::operator delete(p, std::align_val_t{align});
}

std::size_t huge_page_bytes(const void* p) {
#if defined(__linux__)
  // /proc/self/smaps lists every mapping as a header line
  //   "start-end perms offset dev inode [path]"
  // followed by "Key: value kB" lines. Find the mapping containing p, then
  // read its AnonHugePages line.
  std::ifstream smaps("/proc/self/smaps");
  const auto addr = reinterpret_cast<std::uintptr_t>(p);
  std::string line;
  bool inside = false;
  while (std::getline(smaps, line)) {
    const std::size_t dash = line.find('-');
    const std::size_t space = line.find(' ');
    // Header lines start with a hex address range "a-b ".
    if (dash != std::string::npos && space != std::string::npos && dash < space &&
        line.find(':') > space) {
      const std::uintptr_t lo = std::stoull(line.substr(0, dash), nullptr, 16);
      const std::uintptr_t hi = std::stoull(line.substr(dash + 1, space - dash - 1), nullptr, 16);
      inside = (addr >= lo && addr < hi);
      continue;
    }
    if (inside && line.rfind("AnonHugePages:", 0) == 0) {
      std::istringstream fields(line.substr(14));
      std::size_t kb = 0;
      fields >> kb;
      return kb * 1024;
    }
  }
#else
  (void)p;
#endif
  return 0;
}

std::string transparent_hugepage_mode() {
  // The active mode is the bracketed word, e.g. "always [madvise] never".
  std::ifstream in("/sys/kernel/mm/transparent_hugepage/enabled");
  std::string text;
  if (!std::getline(in, text)) return "unavailable";
  const std::size_t open = text.find('[');
  const std::size_t close = text.find(']');
  if (open == std::string::npos || close == std::string::npos || close < open) return text;
  return text.substr(open + 1, close - open - 1);
}

}  // namespace learnedindex::sys
