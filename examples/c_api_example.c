/* ============================================================================
 * c_api_example.c — end-to-end use of the C API from plain C11.
 *
 * Builds a quantised (W8A16) learned index, saves it as a self-contained
 * model file, maps it back zero-copy, runs single and multithreaded batch
 * lookups, and exercises the error path. CTest runs it as a test (exit code 0
 * = pass), which also proves that c_api.h compiles as C, not only as C++.
 *
 * Usage: li_c_example [model-path]
 * ========================================================================== */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "learnedindex/c_api.h"

/* Calls an li_* function; on failure prints status + message and exits 1. */
#define CHECK(call)                                                                              \
  do {                                                                                           \
    li_status status_ = (call);                                                                  \
    if (status_ != LI_OK) {                                                                      \
      fprintf(stderr, "%s failed: %s: %s\n", #call, li_status_string(status_), li_last_error()); \
      return 1;                                                                                  \
    }                                                                                            \
  } while (0)

/* Fails the example with a message if `cond` is false. */
#define REQUIRE(cond)                                                         \
  do {                                                                        \
    if (!(cond)) {                                                            \
      fprintf(stderr, "requirement failed: %s (line %d)\n", #cond, __LINE__); \
      return 1;                                                               \
    }                                                                         \
  } while (0)

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "example.lim";
  const uint64_t n = 200000;
  uint64_t i;

  /* Step 1: sorted, unique keys (strictly increasing, uneven gaps). */
  int64_t* keys = (int64_t*)malloc(n * sizeof *keys);
  int32_t* out = (int32_t*)malloc(n * sizeof *out);
  REQUIRE(keys != NULL && out != NULL);
  for (i = 0; i < n; ++i) keys[i] = (int64_t)(i * 1000 + (i % 7) * 13);

  /* Step 2: build a W8A16-quantised neural RMI on 2 threads. */
  li_build_config cfg;
  li_build_config_init(&cfg);
  cfg.router = LI_ROUTER_NEURAL_W8A16;
  cfg.num_stage2 = 2000;
  cfg.epochs = 20;
  cfg.threads = 2;
  li_index* built = NULL;
  CHECK(li_index_build(keys, n, &cfg, &built));

  /* Step 3: single lookups: a hit and a miss. */
  int32_t pos = 0;
  CHECK(li_index_lookup(built, keys[12345], &pos));
  REQUIRE(pos == 12345);
  CHECK(li_index_lookup(built, keys[12345] + 1, &pos));
  REQUIRE(pos == -1);

  /* Step 4: save a self-contained model file, then drop the built index. */
  CHECK(li_index_save(built, path, 1));
  li_index_free(built);

  /* Step 5: map it back (zero-copy) and inspect it. */
  li_index* loaded = NULL;
  CHECK(li_index_load(path, NULL, &loaded));
  li_index_info info;
  memset(&info, 0, sizeof info);
  info.struct_size = sizeof info;
  CHECK(li_index_get_info(loaded, &info));
  REQUIRE(info.router == (uint32_t)LI_ROUTER_NEURAL_W8A16);
  REQUIRE(info.key_count == n);
  REQUIRE(info.memory_mapped == 1);

  /* Step 6: multithreaded batch lookups of every key. */
  CHECK(li_index_lookup_batch(loaded, keys, n, out, 4));
  for (i = 0; i < n; ++i) REQUIRE(out[i] == (int32_t)i);

  /* Step 7: the error path: a missing file gives LI_ERR_IO and a message,
   * and leaves the output handle NULL. */
  li_index* missing = (li_index*)1;
  li_status s = li_index_load("/nonexistent/dir/model.lim", NULL, &missing);
  REQUIRE(s == LI_ERR_IO);
  REQUIRE(missing == NULL);
  REQUIRE(strlen(li_last_error()) > 0);

  printf(
      "c_api_example OK: %s, %llu keys, %llu stage-2 models, %llu model bytes, "
      "avg window %.1f, library %u.%u.%u\n",
      path, (unsigned long long)info.key_count, (unsigned long long)info.num_stage2,
      (unsigned long long)info.model_bytes, info.avg_search_window, li_version() >> 16,
      (li_version() >> 8) & 0xFFu, li_version() & 0xFFu);

  li_index_free(loaded);
  free(out);
  free(keys);
  return 0;
}
