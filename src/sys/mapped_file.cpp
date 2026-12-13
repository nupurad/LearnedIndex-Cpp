// =============================================================================
// sys/mapped_file.cpp — POSIX mmap implementation with a read() fallback.
// =============================================================================
#include "learnedindex/sys/mapped_file.h"

#include <cerrno>
#include <cstring>
#include <fstream>

#include "learnedindex/errors.h"

#if defined(__unix__) || defined(__APPLE__)
#define LI_HAVE_MMAP 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace learnedindex::sys {

namespace {
[[noreturn]] void io_error(const std::string& what, const std::string& path) {
  throw ModelFileError(ModelErrorCode::kIo, what + " '" + path + "': " + std::strerror(errno));
}
}  // namespace

std::shared_ptr<const MappedFile> MappedFile::open(const std::string& path, Access access) {
#if defined(LI_HAVE_MMAP)
  // Step 1: open and find the size.
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) io_error("cannot open", path);
  struct stat st {};
  if (fstat(fd, &st) != 0) {
    ::close(fd);
    io_error("cannot stat", path);
  }
  if (st.st_size <= 0) {
    ::close(fd);
    throw ModelFileError(ModelErrorCode::kFormat, "'" + path + "' is empty");
  }
  const auto size = static_cast<std::size_t>(st.st_size);

  // Step 2: map it read-only and private. The descriptor can be closed right
  // away: the mapping keeps its own reference to the file.
  void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) io_error("cannot mmap", path);

  // Step 3: tell the kernel the access pattern. Lookups touch pages at
  // random, so read-ahead would only waste I/O and page cache.
  (void)madvise(p, size, access == Access::kRandom ? MADV_RANDOM : MADV_SEQUENTIAL);

  std::shared_ptr<MappedFile> f(new MappedFile());
  f->data_ = static_cast<const unsigned char*>(p);
  f->size_ = size;
  f->mapped_ = true;
  return f;
#else
  (void)access;
  return read_into_memory(path);
#endif
}

std::shared_ptr<const MappedFile> MappedFile::read_into_memory(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) io_error("cannot open", path);
  const auto end = in.tellg();
  if (end <= 0) throw ModelFileError(ModelErrorCode::kFormat, "'" + path + "' is empty");
  std::shared_ptr<MappedFile> f(new MappedFile());
  f->buffer_.resize(static_cast<std::size_t>(end));
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(f->buffer_.data()), static_cast<std::streamsize>(end))) {
    io_error("cannot read", path);
  }
  f->data_ = f->buffer_.data();
  f->size_ = f->buffer_.size();
  return f;
}

MappedFile::~MappedFile() {
#if defined(LI_HAVE_MMAP)
  if (mapped_ && data_ != nullptr) munmap(const_cast<unsigned char*>(data_), size_);
#endif
}

}  // namespace learnedindex::sys
