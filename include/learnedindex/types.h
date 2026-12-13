// =============================================================================
// types.h — vocabulary types shared by every index in the library.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace learnedindex {

// A key is a signed 64-bit integer. The Java original used `long`, and signed
// keys are kept so generated datasets and model arithmetic match it exactly.
using Key = std::int64_t;

// A position is an index into the sorted key array. 32 bits is enough for
// about 2.1 billion keys and halves the memory of position arrays compared
// with size_t. The Java original used `int` for the same purpose.
using Position = std::int32_t;

// Value returned by every lookup() when the key is not present.
inline constexpr Position kNotFound = -1;

// Largest number of keys an index can hold: a position must fit in Position.
inline constexpr std::size_t kMaxKeys =
    static_cast<std::size_t>(std::numeric_limits<Position>::max());

// -----------------------------------------------------------------------------
// KeyView — a non-owning, read-only view of a contiguous sorted key array.
//
// C++17 has no std::span, so this is a minimal equivalent. Indexes store a
// KeyView rather than copying the keys: the keys are the data, the index is
// only a structure that points into them (exactly how a learned index sits on
// top of a sorted column in a database).
//
// Lifetime rule: the array a KeyView points at must outlive every index that
// was built from it.
// -----------------------------------------------------------------------------
class KeyView {
 public:
  // An empty view.
  constexpr KeyView() noexcept = default;

  // View over [data, data + size).
  constexpr KeyView(const Key* data, std::size_t size) noexcept
      : data_(data), size_(size) {}

  // Implicit conversion from a vector, so callers can pass `keys` directly.
  KeyView(const std::vector<Key>& keys) noexcept  // NOLINT(google-explicit-constructor)
      : data_(keys.data()), size_(keys.size()) {}

  // Raw pointer to the first key (hot loops index through this).
  constexpr const Key* data() const noexcept { return data_; }
  // Number of keys in the view.
  constexpr std::size_t size() const noexcept { return size_; }
  // True when the view contains no keys.
  constexpr bool empty() const noexcept { return size_ == 0; }
  // Unchecked element access, like std::vector::operator[].
  constexpr const Key& operator[](std::size_t i) const noexcept { return data_[i]; }
  // Iterators, so standard algorithms (std::lower_bound, ...) work on a view.
  constexpr const Key* begin() const noexcept { return data_; }
  constexpr const Key* end() const noexcept { return data_ + size_; }

 private:
  const Key* data_ = nullptr;  // first key (not owned)
  std::size_t size_ = 0;       // number of keys
};

// -----------------------------------------------------------------------------
// Checks the preconditions that every index's build() shares:
//   * at least one key,
//   * no more keys than a Position can address,
//   * keys in non-decreasing order.
// Throws std::invalid_argument with a descriptive message otherwise.
// Defined in src/data_generator.cpp.
// -----------------------------------------------------------------------------
void validate_sorted_keys(KeyView keys);

}  // namespace learnedindex
