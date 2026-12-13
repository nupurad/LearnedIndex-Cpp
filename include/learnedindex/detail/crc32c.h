// =============================================================================
// detail/crc32c.h — CRC-32C (Castagnoli), used to detect corrupted model files.
//
// CRC-32C rather than the zlib CRC-32 because both ARMv8 (CRC32C* instructions)
// and x86 SSE4.2 (crc32 instruction) compute it in hardware. Builds whose
// target guarantees those instructions (__ARM_FEATURE_CRC32, e.g. with
// -march=armv8-a+crc or any Apple Silicon target; or __SSE4_2__) use them;
// other builds use a portable slicing-by-8 table implementation. Both give
// identical results.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>

namespace learnedindex::detail {

// CRC-32C of data[0, size). Pass a previous result as `crc` to continue a
// running checksum over several buffers. crc32c("123456789") == 0xE3069283.
std::uint32_t crc32c(const void* data, std::size_t size, std::uint32_t crc = 0) noexcept;

// The portable implementation (always compiled; used by tests to check the
// hardware path).
std::uint32_t crc32c_portable(const void* data, std::size_t size, std::uint32_t crc = 0) noexcept;

// "hardware (ARMv8 CRC32)", "hardware (SSE4.2)" or "software (slicing-by-8)".
const char* crc32c_implementation() noexcept;

}  // namespace learnedindex::detail
