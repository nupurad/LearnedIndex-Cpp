/* ============================================================================
 * c_api.h — stable C interface to LearnedIndex (liblearnedindex_c).
 *
 * Design (the conventions of runtime SDKs such as Qualcomm QNN / Genie):
 *   - Opaque handles: callers only ever hold an `li_index*`; its layout is
 *     private, so it can change without breaking compiled applications.
 *   - Every fallible call returns an li_status. No C++ exception ever crosses
 *     this boundary. On failure, li_last_error() returns a human-readable
 *     message for the calling thread.
 *   - Versioned structs: configuration structs begin with `struct_size`, so a
 *     newer library can tell which fields an older caller knew about. Always
 *     initialise them with the matching *_init() function.
 *   - Only the li_* symbols are exported from the shared library. Every C++
 *     symbol is hidden (linker version script), so the library cannot clash
 *     with the application's own C++ runtime or STL.
 *   - Thread safety: an li_index is immutable once built or loaded. Any number
 *     of threads may call the lookup functions on it concurrently.
 *     li_index_free() must not race with other calls on the same handle.
 *
 * Positions are 0-based int32 indexes into the sorted key array, or -1 when
 * the key is absent.
 * ========================================================================== */
#ifndef LEARNEDINDEX_C_API_H
#define LEARNEDINDEX_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(LEARNEDINDEX_C_BUILDING)
#    define LI_API __declspec(dllexport)
#  else
#    define LI_API __declspec(dllimport)
#  endif
#else
#  define LI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- version ------------------------------------------------------------- */

/* Library version as (major << 16) | (minor << 8) | patch. */
LI_API uint32_t li_version(void);

/* ---- status codes ---------------------------------------------------------- */

typedef enum li_status {
  LI_OK = 0,
  LI_ERR_INVALID_ARGUMENT = 1, /* null pointer, empty or unsorted keys, bad config */
  LI_ERR_IO = 2,               /* file could not be opened / read / written / mapped */
  LI_ERR_FORMAT = 3,           /* not a model file, or structurally invalid */
  LI_ERR_VERSION = 4,          /* unsupported model-file format version */
  LI_ERR_CHECKSUM = 5,         /* model file is corrupted (CRC-32C mismatch) */
  LI_ERR_KEYS_MISMATCH = 6,    /* supplied keys are not the ones the model was built on */
  LI_ERR_UNSUPPORTED = 7,      /* valid request this platform cannot serve */
  LI_ERR_OUT_OF_MEMORY = 8,
  LI_ERR_INTERNAL = 9
} li_status;

/* Static, never-null description of a status code, e.g. "LI_ERR_CHECKSUM". */
LI_API const char* li_status_string(li_status status);

/* Message describing the most recent failed call on THIS thread ("" if none).
 * Valid until the next li_* call on the same thread. */
LI_API const char* li_last_error(void);

/* ---- building ------------------------------------------------------------- */

typedef enum li_router {
  LI_ROUTER_LINEAR = 0,       /* linear regression router (fastest to build) */
  LI_ROUTER_NEURAL_F64 = 1,   /* 2-layer ReLU network, double precision */
  LI_ROUTER_NEURAL_F32 = 2,   /* same network, float32 SIMD inference */
  LI_ROUTER_NEURAL_W8A16 = 3  /* same network, int8 weights / int16 activations */
} li_router;

/* Struct fields that hold enum values are declared as fixed-width uint32_t,
 * not as the enum type: the size of a C enum is compiler-dependent (e.g.
 * -fshort-enums), and an out-of-range value must be rejectable without
 * undefined behaviour on the C++ side. */
typedef struct li_build_config {
  uint32_t struct_size;    /* = sizeof(li_build_config); set by li_build_config_init */
  uint32_t router;         /* an li_router value */
  uint64_t num_stage2;     /* stage-2 models (default 10000) */
  uint32_t hidden_size;    /* neural routers: hidden units (default 16) */
  uint32_t epochs;         /* neural routers: SGD epochs (default 100) */
  uint32_t threads;        /* build threads; 0 = 1 (the model is identical for any value) */
} li_build_config;

/* Fills `config` with defaults (including struct_size). */
LI_API void li_build_config_init(li_build_config* config);

typedef struct li_index li_index; /* opaque */

/* Builds an index over `count` keys, which must be sorted ascending. The keys
 * are copied: the caller's buffer may be freed afterwards. */
LI_API li_status li_index_build(const int64_t* keys, uint64_t count, const li_build_config* config,
                                li_index** out_index);

/* ---- model files ---------------------------------------------------------- */

/* Writes the model atomically. With include_keys != 0 the file is
 * self-contained; otherwise the same keys must be passed to li_index_load. */
LI_API li_status li_index_save(const li_index* index, const char* path, int include_keys);

typedef struct li_load_options {
  uint32_t struct_size;      /* = sizeof(li_load_options); set by li_load_options_init */
  int use_mmap;              /* 1 (default): zero-copy mmap; 0: read into memory */
  int verify_checksums;      /* 1 (default): verify every section's CRC-32C */
  const int64_t* keys;       /* keys for a file saved without them (borrowed: */
  uint64_t key_count;        /*   must outlive the index), else NULL / 0 */
} li_load_options;

LI_API void li_load_options_init(li_load_options* options);

/* Opens a model file. `options` may be NULL for defaults. */
LI_API li_status li_index_load(const char* path, const li_load_options* options,
                               li_index** out_index);

/* ---- lookups --------------------------------------------------------------- */

/* *out_position = position of `key`, or -1 if absent. */
LI_API li_status li_index_lookup(const li_index* index, int64_t key, int32_t* out_position);

/* out_positions[i] = position of keys[i] (or -1), for i < count. Uses
 * software-pipelined batches, split over `threads` threads (0 = 1). */
LI_API li_status li_index_lookup_batch(const li_index* index, const int64_t* keys, uint64_t count,
                                       int32_t* out_positions, uint32_t threads);

/* ---- introspection ----------------------------------------------------------- */

typedef struct li_index_info {
  uint32_t struct_size;      /* set by the caller to sizeof(li_index_info) */
  uint32_t router;           /* an li_router value */
  uint64_t key_count;
  uint64_t num_stage2;
  uint64_t model_bytes;      /* router + stage-2 table */
  int memory_mapped;         /* 1 if served zero-copy from an mmap'd file */
  double avg_search_window;  /* mean error-window size over non-empty buckets */
  int64_t max_search_window;
} li_index_info;

LI_API li_status li_index_get_info(const li_index* index, li_index_info* out_info);

/* Releases an index (NULL is allowed and ignored). */
LI_API void li_index_free(li_index* index);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LEARNEDINDEX_C_API_H */
