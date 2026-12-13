// =============================================================================
// golden.h — helpers for comparing against values captured from the original
// Java implementation (java.util.Random, DataGenerator, RMI error stats).
// =============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "learnedindex/types.h"

namespace learnedindex::test {

// 64-bit FNV-1a-style fingerprint of a key array, computed exactly like the
// Java capture program: h ^= v; h *= prime (both with 64-bit wrap-around).
inline std::int64_t fingerprint(const std::vector<Key>& keys) {
  std::uint64_t h = 1469598103934665603ULL;
  for (const Key v : keys) {
    h ^= static_cast<std::uint64_t>(v);
    h *= 1099511628211ULL;
  }
  std::int64_t out;
  std::memcpy(&out, &h, sizeof out);
  return out;
}

// Raw IEEE-754 bits of a double, like Java's Double.doubleToRawLongBits.
inline std::int64_t double_bits(double d) {
  std::int64_t out;
  std::memcpy(&out, &d, sizeof out);
  return out;
}

}  // namespace learnedindex::test
