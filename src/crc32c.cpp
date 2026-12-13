// =============================================================================
// crc32c.cpp — CRC-32C: slicing-by-8 software version + hardware versions.
// =============================================================================
#include "learnedindex/detail/crc32c.h"

#include <array>
#include <cstring>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define LI_CRC_HW_ARM 1
#elif defined(__SSE4_2__)
#include <nmmintrin.h>
#define LI_CRC_HW_X86 1
#endif

namespace learnedindex::detail {

namespace {

// Reflected Castagnoli polynomial.
constexpr std::uint32_t kPoly = 0x82F63B78u;

// Eight 256-entry tables. Table 0 is the classic byte-at-a-time table;
// table k advances a byte that sits k positions earlier, which lets the loop
// consume 8 bytes per step with 8 independent lookups.
using Tables = std::array<std::array<std::uint32_t, 256>, 8>;

constexpr Tables make_tables() {
  Tables t{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1u) ? (c >> 1) ^ kPoly : (c >> 1);
    t[0][i] = c;
  }
  for (std::size_t k = 1; k < 8; ++k) {
    for (std::size_t i = 0; i < 256; ++i) {
      t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFFu];
    }
  }
  return t;
}

constexpr Tables kTables = make_tables();  // built at compile time

}  // namespace

std::uint32_t crc32c_portable(const void* data, std::size_t size, std::uint32_t crc) noexcept {
  const auto* p = static_cast<const unsigned char*>(data);
  std::uint32_t c = ~crc;  // standard pre-inversion
  // Step 1: 8 bytes at a time (slicing-by-8). Little-endian load.
  while (size >= 8) {
    std::uint64_t word;
    std::memcpy(&word, p, 8);
    const std::uint32_t lo = static_cast<std::uint32_t>(word) ^ c;
    const auto hi = static_cast<std::uint32_t>(word >> 32);
    c = kTables[7][lo & 0xFFu] ^ kTables[6][(lo >> 8) & 0xFFu] ^ kTables[5][(lo >> 16) & 0xFFu] ^
        kTables[4][lo >> 24] ^ kTables[3][hi & 0xFFu] ^ kTables[2][(hi >> 8) & 0xFFu] ^
        kTables[1][(hi >> 16) & 0xFFu] ^ kTables[0][hi >> 24];
    p += 8;
    size -= 8;
  }
  // Step 2: the tail, one byte at a time.
  while (size-- > 0) c = (c >> 8) ^ kTables[0][(c ^ *p++) & 0xFFu];
  return ~c;  // standard post-inversion
}

std::uint32_t crc32c(const void* data, std::size_t size, std::uint32_t crc) noexcept {
#if defined(LI_CRC_HW_ARM) || defined(LI_CRC_HW_X86)
  const auto* p = static_cast<const unsigned char*>(data);
  std::uint32_t c = ~crc;
  // 8 bytes per instruction, then the tail byte by byte.
  while (size >= 8) {
    std::uint64_t word;
    std::memcpy(&word, p, 8);
#if defined(LI_CRC_HW_ARM)
    c = __crc32cd(c, word);
#else
    c = static_cast<std::uint32_t>(_mm_crc32_u64(c, word));
#endif
    p += 8;
    size -= 8;
  }
  while (size-- > 0) {
#if defined(LI_CRC_HW_ARM)
    c = __crc32cb(c, *p++);
#else
    c = _mm_crc32_u8(c, *p++);
#endif
  }
  return ~c;
#else
  return crc32c_portable(data, size, crc);
#endif
}

const char* crc32c_implementation() noexcept {
#if defined(LI_CRC_HW_ARM)
  return "hardware (ARMv8 CRC32)";
#elif defined(LI_CRC_HW_X86)
  return "hardware (SSE4.2)";
#else
  return "software (slicing-by-8)";
#endif
}

}  // namespace learnedindex::detail
