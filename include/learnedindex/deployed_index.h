// =============================================================================
// deployed_index.h — a FastRMI whose router type is chosen at RUN time, which
// can be saved to and loaded from a model file.
//
// The rest of the library is statically typed (FastRMI<LinearStage1>,
// FastRMI<NeuralW8A16Stage1>, ...). A deployment needs one type that can hold
// whichever model a file contains. DeployedIndex holds a std::variant of the
// four FastRMI types. Dispatch costs one switch per call (per batch for
// lookup_batch), not per key inside a batch. This is also the object behind
// the C API's li_index handle.
// =============================================================================
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "learnedindex/fast_rmi.h"
#include "learnedindex/model_file.h"
#include "learnedindex/sys/mapped_file.h"
#include "learnedindex/types.h"

namespace learnedindex {

class DeployedIndex {
 public:
  using Variant = std::variant<FastLinearRMI, FastNeuralRMI, FastNeuralRMIF32, FastNeuralRMIW8A16>;

  struct BuildConfig {
    RouterKind router = RouterKind::kLinear;
    std::size_t num_stage2 = 10000;
    NeuralStage1::Config neural{};  // used by the neural routers
    std::size_t threads = 1;        // build threads (the model is the same for any value)
  };

  // Trains a new index over `keys`. The index takes ownership of the keys.
  static DeployedIndex build(std::vector<Key> keys, const BuildConfig& config);

  // Opens a model file (see model_file.h for the checks performed).
  static DeployedIndex load(const std::string& path, const LoadOptions& options = {});

  // Writes the model atomically (to path + ".tmp", then renamed over path).
  void save(const std::string& path, const SaveOptions& options = {}) const;

  // Lookups. lookup_batch splits work over `threads` threads (optionally
  // pinned to `cpus`); each thread uses the software-pipelined batch path.
  Position lookup(Key key) const noexcept;
  void lookup_batch(const Key* keys, std::size_t count, Position* out, std::size_t threads = 1,
                    const std::vector<int>& cpus = {}) const;

  RouterKind router() const noexcept { return static_cast<RouterKind>(index_.index()); }
  std::size_t size() const noexcept;  // number of keys
  std::size_t num_stage2() const noexcept;
  std::size_t memory_bytes() const noexcept;  // model bytes (router + stage-2 table)
  std::string name() const;
  ErrorStats error_stats() const noexcept;
  KeyView keys() const noexcept;
  // True when the stage-2 table (and keys, if stored) are served straight
  // from an mmap'd file.
  bool is_memory_mapped() const noexcept { return file_ && file_->is_mapped(); }

  // Access to the concrete index (tests, benchmark).
  const Variant& variant() const noexcept { return index_; }

 private:
  explicit DeployedIndex(Variant index) : index_(std::move(index)) {}

  // Calls f(concrete FastRMI) without std::visit. std::visit may throw
  // bad_variant_access (for a valueless variant), which a noexcept function
  // must not risk. The variant here is never valueless: it is constructed
  // whole and never reassigned.
  template <class F>
  decltype(auto) dispatch(F&& f) const noexcept {
    switch (index_.index()) {
      case 0:
        return f(*std::get_if<0>(&index_));
      case 1:
        return f(*std::get_if<1>(&index_));
      case 2:
        return f(*std::get_if<2>(&index_));
      default:
        return f(*std::get_if<3>(&index_));
    }
  }

  Variant index_;
  std::vector<Key> owned_keys_;                  // keys passed to build()
  std::shared_ptr<const sys::MappedFile> file_;  // the model file, when loaded
};

}  // namespace learnedindex
