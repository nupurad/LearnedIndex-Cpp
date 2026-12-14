// =============================================================================
// c_api.cpp — the C boundary: handles, status codes, no exceptions escaping.
//
// Every exported function follows one pattern:
//   return guard([&] { ...C++ code that may throw...; return LI_OK; });
// guard() catches every exception, maps it to an li_status, and stores its
// message in a thread-local string for li_last_error().
// =============================================================================
#define LEARNEDINDEX_C_BUILDING 1
#include "learnedindex/c_api.h"

#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "learnedindex/deployed_index.h"
#include "learnedindex/errors.h"

// The handle is just a DeployedIndex. The C side only sees `li_index*`.
struct li_index {
  learnedindex::DeployedIndex index;
};

namespace {

namespace li = learnedindex;

// Per-thread error message: concurrent callers never see each other's errors.
thread_local std::string g_last_error;

li_status fail(li_status status, const std::string& message) {
  g_last_error = message;
  return status;
}

// Maps an exception to a status. The order matters: most specific first.
template <class Fn>
li_status guard(Fn&& fn) noexcept {
  try {
    g_last_error.clear();
    return fn();
  } catch (const li::ModelFileError& e) {
    switch (e.code()) {
      case li::ModelErrorCode::kIo:
        return fail(LI_ERR_IO, e.what());
      case li::ModelErrorCode::kFormat:
        return fail(LI_ERR_FORMAT, e.what());
      case li::ModelErrorCode::kVersion:
        return fail(LI_ERR_VERSION, e.what());
      case li::ModelErrorCode::kChecksum:
        return fail(LI_ERR_CHECKSUM, e.what());
      case li::ModelErrorCode::kKeysMismatch:
        return fail(LI_ERR_KEYS_MISMATCH, e.what());
      case li::ModelErrorCode::kUnsupported:
        return fail(LI_ERR_UNSUPPORTED, e.what());
    }
    return fail(LI_ERR_INTERNAL, e.what());
  } catch (const std::invalid_argument& e) {
    return fail(LI_ERR_INVALID_ARGUMENT, e.what());
  } catch (const std::bad_alloc&) {
    return fail(LI_ERR_OUT_OF_MEMORY, "out of memory");
  } catch (const std::exception& e) {
    return fail(LI_ERR_INTERNAL, e.what());
  } catch (...) {
    return fail(LI_ERR_INTERNAL, "unknown error");
  }
}

// A versioned struct is usable if the caller's struct_size covers at least
// the fields of the first release.
template <class T>
bool struct_ok(const T* p, std::size_t min_size) {
  return p != nullptr && p->struct_size >= min_size && p->struct_size <= sizeof(T) * 4;
}

}  // namespace

extern "C" {

uint32_t li_version(void) {
  // Must match project(VERSION) in CMakeLists.txt; checked by a unit test.
  return (0u << 16) | (5u << 8) | 0u;  // 0.5.0 (Phase 4)
}

const char* li_status_string(li_status status) {
  switch (status) {
    case LI_OK:
      return "LI_OK";
    case LI_ERR_INVALID_ARGUMENT:
      return "LI_ERR_INVALID_ARGUMENT";
    case LI_ERR_IO:
      return "LI_ERR_IO";
    case LI_ERR_FORMAT:
      return "LI_ERR_FORMAT";
    case LI_ERR_VERSION:
      return "LI_ERR_VERSION";
    case LI_ERR_CHECKSUM:
      return "LI_ERR_CHECKSUM";
    case LI_ERR_KEYS_MISMATCH:
      return "LI_ERR_KEYS_MISMATCH";
    case LI_ERR_UNSUPPORTED:
      return "LI_ERR_UNSUPPORTED";
    case LI_ERR_OUT_OF_MEMORY:
      return "LI_ERR_OUT_OF_MEMORY";
    case LI_ERR_INTERNAL:
      return "LI_ERR_INTERNAL";
  }
  return "LI_ERR_UNKNOWN_STATUS";
}

const char* li_last_error(void) { return g_last_error.c_str(); }

void li_build_config_init(li_build_config* config) {
  if (config == nullptr) return;
  std::memset(config, 0, sizeof *config);
  config->struct_size = sizeof *config;
  config->router = LI_ROUTER_LINEAR;
  config->num_stage2 = 10000;
  config->hidden_size = 16;
  config->epochs = 100;
  config->threads = 1;
}

li_status li_index_build(const int64_t* keys, uint64_t count, const li_build_config* config,
                         li_index** out_index) {
  return guard([&] {
    // Step 1: argument checks (before any allocation).
    if (out_index == nullptr) return fail(LI_ERR_INVALID_ARGUMENT, "out_index is NULL");
    *out_index = nullptr;
    if (keys == nullptr || count == 0)
      return fail(LI_ERR_INVALID_ARGUMENT, "keys is NULL or empty");
    if (!struct_ok(config, sizeof(li_build_config))) {
      return fail(LI_ERR_INVALID_ARGUMENT,
                  "config is NULL or not initialised (li_build_config_init)");
    }
    if (config->router > static_cast<uint32_t>(LI_ROUTER_NEURAL_W8A16)) {
      return fail(LI_ERR_INVALID_ARGUMENT, "unknown router " + std::to_string(config->router));
    }
    // Step 2: translate the C config into the C++ one.
    li::DeployedIndex::BuildConfig cfg;
    cfg.router = static_cast<li::RouterKind>(config->router);
    cfg.num_stage2 = static_cast<std::size_t>(config->num_stage2);
    cfg.neural.hidden_size = config->hidden_size;
    cfg.neural.epochs = static_cast<int>(config->epochs);
    cfg.threads = config->threads == 0 ? 1 : config->threads;
    // Step 3: copy the keys into the index and train it. (Unsorted keys
    // raise std::invalid_argument -> LI_ERR_INVALID_ARGUMENT.)
    std::vector<int64_t> owned(keys, keys + count);
    auto* handle = new li_index{li::DeployedIndex::build(std::move(owned), cfg)};
    *out_index = handle;
    return LI_OK;
  });
}

li_status li_index_save(const li_index* index, const char* path, int include_keys) {
  return guard([&] {
    if (index == nullptr || path == nullptr)
      return fail(LI_ERR_INVALID_ARGUMENT, "index or path is NULL");
    li::SaveOptions opt;
    opt.include_keys = include_keys != 0;
    index->index.save(path, opt);
    return LI_OK;
  });
}

void li_load_options_init(li_load_options* options) {
  if (options == nullptr) return;
  std::memset(options, 0, sizeof *options);
  options->struct_size = sizeof *options;
  options->use_mmap = 1;
  options->verify_checksums = 1;
}

li_status li_index_load(const char* path, const li_load_options* options, li_index** out_index) {
  return guard([&] {
    if (out_index == nullptr) return fail(LI_ERR_INVALID_ARGUMENT, "out_index is NULL");
    *out_index = nullptr;
    if (path == nullptr) return fail(LI_ERR_INVALID_ARGUMENT, "path is NULL");
    li::LoadOptions opt;
    if (options != nullptr) {
      if (!struct_ok(options, sizeof(li_load_options))) {
        return fail(LI_ERR_INVALID_ARGUMENT, "options not initialised (li_load_options_init)");
      }
      opt.use_mmap = options->use_mmap != 0;
      opt.verify_checksums = options->verify_checksums != 0;
      if (options->keys != nullptr) opt.keys = li::KeyView(options->keys, options->key_count);
    }
    auto* handle = new li_index{li::DeployedIndex::load(path, opt)};
    *out_index = handle;
    return LI_OK;
  });
}

li_status li_index_lookup(const li_index* index, int64_t key, int32_t* out_position) {
  // The hot single-key path does no allocation and cannot throw, so it skips
  // the guard (and its thread-local write) entirely.
  if (index == nullptr || out_position == nullptr) {
    return fail(LI_ERR_INVALID_ARGUMENT, "index or out_position is NULL");
  }
  *out_position = index->index.lookup(key);
  return LI_OK;
}

li_status li_index_lookup_batch(const li_index* index, const int64_t* keys, uint64_t count,
                                int32_t* out_positions, uint32_t threads) {
  return guard([&] {
    if (index == nullptr) return fail(LI_ERR_INVALID_ARGUMENT, "index is NULL");
    if (count == 0) return LI_OK;
    if (keys == nullptr || out_positions == nullptr) {
      return fail(LI_ERR_INVALID_ARGUMENT, "keys or out_positions is NULL");
    }
    index->index.lookup_batch(keys, static_cast<std::size_t>(count), out_positions,
                              threads == 0 ? 1 : threads);
    return LI_OK;
  });
}

li_status li_index_get_info(const li_index* index, li_index_info* out_info) {
  return guard([&] {
    if (index == nullptr || !struct_ok(out_info, sizeof(li_index_info))) {
      return fail(LI_ERR_INVALID_ARGUMENT, "index is NULL or out_info.struct_size not set");
    }
    const auto stats = index->index.error_stats();
    out_info->router = static_cast<uint32_t>(index->index.router());
    out_info->key_count = index->index.size();
    out_info->num_stage2 = index->index.num_stage2();
    out_info->model_bytes = index->index.memory_bytes();
    out_info->memory_mapped = index->index.is_memory_mapped() ? 1 : 0;
    out_info->avg_search_window = stats.average_window_size;
    out_info->max_search_window = stats.max_window_size;
    return LI_OK;
  });
}

void li_index_free(li_index* index) { delete index; }

}  // extern "C"
