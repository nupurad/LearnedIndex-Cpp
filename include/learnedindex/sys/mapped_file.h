// =============================================================================
// sys/mapped_file.h — read-only memory-mapped files.
//
// mmap() maps a file into the address space without reading it. Pages are
// loaded lazily, on first access, from the OS page cache. Consequences for a
// deployed index:
//   * "loading" a 100 MB model is O(1): only the header is touched;
//   * several processes serving the same model share one physical copy;
//   * memory the OS needs back can simply be dropped (the file is the
//     backing store), with no swap.
//
// On systems without POSIX mmap, the file is read into an aligned buffer
// instead (same interface, is_mapped() == false).
// =============================================================================
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "learnedindex/detail/platform.h"

namespace learnedindex::sys {

class MappedFile {
 public:
  enum class Access {
    kRandom,      // madvise(MADV_RANDOM): no read-ahead (index lookups)
    kSequential,  // madvise(MADV_SEQUENTIAL): aggressive read-ahead (full scans)
  };

  // Maps `path` read-only. Throws ModelFileError(kIo) on failure (including
  // an empty file, which cannot be mapped).
  static std::shared_ptr<const MappedFile> open(const std::string& path,
                                                Access access = Access::kRandom);

  // Reads `path` fully into memory (the portable fallback; also used by the
  // benchmark to compare against mmap).
  static std::shared_ptr<const MappedFile> read_into_memory(const std::string& path);

  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const unsigned char* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool is_mapped() const noexcept { return mapped_; }

 private:
  MappedFile() = default;

  const unsigned char* data_ = nullptr;
  std::size_t size_ = 0;
  bool mapped_ = false;
  AlignedVector<unsigned char> buffer_;  // used only when not mapped
};

}  // namespace learnedindex::sys
