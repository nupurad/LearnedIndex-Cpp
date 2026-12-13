// =============================================================================
// model_file.h — the on-disk format of a deployed learned index (".lim").
//
// Design goals, in order:
//   1. Zero-copy load. Large arrays (stage-2 table, keys) start on 64-byte
//      boundaries in the file. Since mmap returns page-aligned memory, they
//      are aligned in memory too, so lookups use them in place with no
//      parsing or copying.
//   2. Safe to load untrusted bytes. Every offset, size and count is checked
//      against the file size before use, and every section carries a CRC-32C.
//      A corrupted or truncated file gives ModelFileError, never an
//      out-of-bounds read (fuzz-tested under AddressSanitizer).
//   3. Versioned. A major-version change means an incompatible layout and is
//      rejected; minor versions may add new section kinds, which older
//      loaders skip.
//   4. Deterministic. The same model always serialises to the same bytes
//      (padding is zeroed), so files can be diffed and content-hashed.
//
// Layout (format 1.0, all integers little-endian):
//
//   offset 0     Header, 64 bytes
//     0  char[8]  magic "LIDXMODL"
//     8  u16      version_major (1)          10 u16  version_minor (0)
//     12 u32      header_bytes (64)          16 u32  router kind (RouterKind)
//     20 u32      flags (bit 0: keys stored) 24 u64  num_keys
//     32 u64      num_stage2                 40 u32  section_count
//     44 u32      CRC-32C of the key array (even when the keys are not
//                 stored: it validates keys supplied at load time)
//     48 u64      file_bytes                 56 u32  reserved (0)
//     60 u32      CRC-32C of header bytes [0, 60) followed by the section
//                 table (checked on every load, before the table is used)
//
//   offset 64    Section table: section_count entries of 32 bytes
//     0 u32 kind   4 u32 reserved   8 u64 offset   16 u64 bytes
//     24 u32 CRC-32C of the section bytes   28 u32 reserved
//
//   Sections, each starting at a multiple of 64:
//     META    router kind, training config, ErrorStats
//     ROUTER  stage-1 parameters (router-specific, see each policy's save())
//     STAGE2  num_stage2 x 32-byte records, exactly FastStage2Model's layout
//     KEYS    num_keys x int64 (optional)
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>

#include "learnedindex/types.h"

namespace learnedindex {

// Which stage-1 router a FastRMI uses (stored in the file header).
enum class RouterKind : std::uint32_t {
  kLinear = 0,       // FastLinearRMI
  kNeuralF64 = 1,    // FastNeuralRMI
  kNeuralF32 = 2,    // FastNeuralRMIF32
  kNeuralW8A16 = 3,  // FastNeuralRMIW8A16
};

const char* to_string(RouterKind kind) noexcept;

namespace model_format {
inline constexpr char kMagic[8] = {'L', 'I', 'D', 'X', 'M', 'O', 'D', 'L'};
inline constexpr std::uint16_t kVersionMajor = 1;
inline constexpr std::uint16_t kVersionMinor = 0;
inline constexpr std::size_t kHeaderBytes = 64;
inline constexpr std::size_t kSectionEntryBytes = 32;
inline constexpr std::size_t kSectionAlign = 64;
inline constexpr std::size_t kStage2RecordBytes = 32;
inline constexpr std::uint32_t kFlagHasKeys = 1u << 0;
inline constexpr std::uint32_t kMaxSections = 16;

enum class Section : std::uint32_t { kMeta = 1, kRouter = 2, kStage2 = 3, kKeys = 4 };
}  // namespace model_format

struct SaveOptions {
  // Store the sorted keys in the file, making it self-contained. Otherwise
  // the application must pass the same keys to load() (checked by CRC-32C).
  bool include_keys = true;
};

struct LoadOptions {
  // mmap the file (zero-copy, O(1) load). Otherwise read it into memory.
  bool use_mmap = true;
  // Verify every section's CRC-32C. This reads the whole file, O(size).
  // The header CRC and all structural checks always run.
  bool verify_checksums = true;
  // Keys for a file saved without them. They must outlive the index.
  KeyView keys{};
  // Check that the supplied keys match the stored fingerprint (O(n)).
  bool verify_supplied_keys = true;
};

}  // namespace learnedindex
