/* Minimal consumer of the installed C API: build, look up, report. */
#include <stdio.h>

#include "learnedindex/c_api.h"

int main(void) {
  int64_t keys[1000];
  int i;
  for (i = 0; i < 1000; ++i) keys[i] = (int64_t)i * 3;

  li_build_config cfg;
  li_build_config_init(&cfg);
  cfg.num_stage2 = 16;
  li_index* idx = NULL;
  if (li_index_build(keys, 1000, &cfg, &idx) != LI_OK) {
    fprintf(stderr, "build failed: %s\n", li_last_error());
    return 1;
  }
  int32_t pos = -2;
  li_index_lookup(idx, 300, &pos); /* key 300 is at position 100 */
  li_index_free(idx);
  printf("C consumer: position %d (expected 100)\n", pos);
  return pos == 100 ? 0 : 1;
}
