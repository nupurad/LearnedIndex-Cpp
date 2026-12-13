// =============================================================================
// detail/byte_io.h — little-endian serialisation helpers for the model file.
//
// ByteWriter appends trivially-copyable values to a growing buffer.
// ByteReader reads them back with a bounds check on EVERY access, so a
// truncated or malicious file raises ModelFileError(kFormat) instead of
// reading past the end of the mapping. Values are copied with memcpy, so
// unaligned positions are fine.
//
// The format is little-endian by definition. Every platform this project
// targets (AArch64, x86-64, Android arm64-v8a) is little-endian, so values
// are written as they are in memory; the loader rejects big-endian hosts.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "learnedindex/errors.h"

namespace learnedindex::detail {

class ByteWriter {
 public:
  // Appends one value.
  template <class T>
  void put(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>, "put() needs a trivially copyable type");
    const std::size_t at = buf_.size();
    buf_.resize(at + sizeof(T));
    std::memcpy(buf_.data() + at, &v, sizeof(T));
  }

  // Appends n values from an array.
  template <class T>
  void put_array(const T* v, std::size_t n) {
    static_assert(std::is_trivially_copyable_v<T>, "put_array() needs a trivially copyable type");
    if (n == 0) return;
    const std::size_t at = buf_.size();
    buf_.resize(at + n * sizeof(T));
    std::memcpy(buf_.data() + at, v, n * sizeof(T));
  }

  // Appends zero bytes until size() is a multiple of `alignment`.
  void align(std::size_t alignment) {
    const std::size_t rem = buf_.size() % alignment;
    if (rem != 0) buf_.resize(buf_.size() + (alignment - rem), 0);
  }

  // Overwrites a value previously written at byte offset `at`.
  template <class T>
  void patch(std::size_t at, const T& v) {
    std::memcpy(buf_.data() + at, &v, sizeof(T));
  }

  std::size_t size() const noexcept { return buf_.size(); }
  const unsigned char* data() const noexcept { return buf_.data(); }
  std::vector<unsigned char>& bytes() noexcept { return buf_; }

 private:
  std::vector<unsigned char> buf_;
};

class ByteReader {
 public:
  ByteReader(const unsigned char* data, std::size_t size, const char* what)
      : data_(data), size_(size), what_(what) {}

  // Reads one value; throws ModelFileError(kFormat) if it would overrun.
  template <class T>
  T get() {
    static_assert(std::is_trivially_copyable_v<T>, "get() needs a trivially copyable type");
    require(sizeof(T));
    T v;
    std::memcpy(&v, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }

  // Reads n values into out[0, n).
  template <class T>
  void get_array(T* out, std::size_t n) {
    static_assert(std::is_trivially_copyable_v<T>, "get_array() needs a trivially copyable type");
    if (n == 0) return;
    if (n > size_ / sizeof(T)) fail("array length " + std::to_string(n) + " exceeds section");
    require(n * sizeof(T));
    std::memcpy(out, data_ + pos_, n * sizeof(T));
    pos_ += n * sizeof(T);
  }

  // A count read from the file is checked against what could possibly fit,
  // before anything is allocated for it (defends against a huge bogus count).
  std::uint64_t get_count(std::size_t element_bytes) {
    const auto n = get<std::uint64_t>();
    if (element_bytes != 0 && n > (size_ - pos_) / element_bytes) {
      fail("count " + std::to_string(n) + " exceeds the remaining section bytes");
    }
    return n;
  }

  std::size_t remaining() const noexcept { return size_ - pos_; }

  [[noreturn]] void fail(const std::string& why) const {
    throw ModelFileError(ModelErrorCode::kFormat, std::string(what_) + ": " + why);
  }

 private:
  void require(std::size_t bytes) const {
    if (bytes > size_ - pos_) fail("unexpected end of data");
  }

  const unsigned char* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
  const char* what_;  // section name, for error messages
};

}  // namespace learnedindex::detail
