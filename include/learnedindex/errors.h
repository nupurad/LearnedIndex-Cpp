// =============================================================================
// errors.h — the exception type thrown when a model file cannot be used.
//
// Every failure carries a machine-readable code, so the C API can map it to
// a status value without parsing message strings.
// =============================================================================
#pragma once

#include <stdexcept>
#include <string>

namespace learnedindex {

enum class ModelErrorCode {
  kIo,             // the file could not be opened, read, written or mapped
  kFormat,         // not a model file, or structurally invalid (bad sizes/offsets)
  kVersion,        // a model file, but of an unsupported format version
  kChecksum,       // a CRC32C check failed: the file is corrupted
  kKeysMismatch,   // the keys supplied at load time are not the ones it was built on
  kUnsupported,    // valid file, but this platform cannot use it (e.g. big-endian)
};

class ModelFileError : public std::runtime_error {
 public:
  ModelFileError(ModelErrorCode code, const std::string& message)
      : std::runtime_error(message), code_(code) {}
  ModelErrorCode code() const noexcept { return code_; }

 private:
  ModelErrorCode code_;
};

}  // namespace learnedindex
