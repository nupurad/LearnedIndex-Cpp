// =============================================================================
// The C API's contract: status codes for every failure mode, thread-local
// error messages, versioned structs, and no exceptions crossing the boundary.
// (The happy path is also covered from plain C by examples/c_api_example.c.)
// =============================================================================
#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "learnedindex/c_api.h"
#include "learnedindex/data_generator.h"

namespace {

std::string temp_path(const std::string& tag) {
  return ::testing::TempDir() + "li_capi_" + tag + ".lim";
}

// Builds a small linear index through the C API.
li_index* build_small(const std::vector<int64_t>& keys) {
  li_build_config cfg;
  li_build_config_init(&cfg);
  cfg.num_stage2 = 64;
  li_index* idx = nullptr;
  EXPECT_EQ(li_index_build(keys.data(), keys.size(), &cfg, &idx), LI_OK) << li_last_error();
  return idx;
}

}  // namespace

TEST(CApi, VersionMatchesTheProject) {
  EXPECT_EQ(li_version(), (static_cast<uint32_t>(LEARNEDINDEX_VERSION_MAJOR) << 16) |
                              (static_cast<uint32_t>(LEARNEDINDEX_VERSION_MINOR) << 8) |
                              static_cast<uint32_t>(LEARNEDINDEX_VERSION_PATCH));
}

TEST(CApi, InvalidArgumentsReturnStatusAndMessage) {
  const auto keys = learnedindex::data::sequential(1000, 0);
  li_build_config cfg;
  li_build_config_init(&cfg);
  li_index* idx = reinterpret_cast<li_index*>(0x1);

  EXPECT_EQ(li_index_build(nullptr, 10, &cfg, &idx), LI_ERR_INVALID_ARGUMENT);
  EXPECT_EQ(idx, nullptr);  // out-handle cleared on failure
  EXPECT_GT(std::strlen(li_last_error()), 0u);

  li_build_config uninit{};  // struct_size == 0: never initialised
  EXPECT_EQ(li_index_build(keys.data(), keys.size(), &uninit, &idx), LI_ERR_INVALID_ARGUMENT);

  std::vector<int64_t> unsorted = {3, 1, 2};
  EXPECT_EQ(li_index_build(unsorted.data(), unsorted.size(), &cfg, &idx), LI_ERR_INVALID_ARGUMENT);
  EXPECT_NE(std::string(li_last_error()).find("ascending"), std::string::npos);

  cfg.router = 42;  // out-of-range router value, as a C caller could pass
  EXPECT_EQ(li_index_build(keys.data(), keys.size(), &cfg, &idx), LI_ERR_INVALID_ARGUMENT);

  int32_t pos;
  EXPECT_EQ(li_index_lookup(nullptr, 1, &pos), LI_ERR_INVALID_ARGUMENT);
  EXPECT_EQ(li_index_save(nullptr, "x", 1), LI_ERR_INVALID_ARGUMENT);
  EXPECT_EQ(li_index_load(nullptr, nullptr, &idx), LI_ERR_INVALID_ARGUMENT);
  li_index_free(nullptr);  // allowed no-op
}

TEST(CApi, FileErrorsMapToStatusCodes) {
  const auto keys = learnedindex::data::uniform(5000, 0, 1'000'000'000LL, 41);
  li_index* idx = build_small(keys);
  const std::string path = temp_path("errors");
  ASSERT_EQ(li_index_save(idx, path.c_str(), 1), LI_OK);

  li_index* loaded = nullptr;
  EXPECT_EQ(li_index_load((path + ".nope").c_str(), nullptr, &loaded), LI_ERR_IO);

  // Corrupt a byte of the stage-2 section: CRC mismatch.
  std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
  f.seekp(-100, std::ios::end);  // inside the keys section
  f.put('\x7F');
  f.close();
  EXPECT_EQ(li_index_load(path.c_str(), nullptr, &loaded), LI_ERR_CHECKSUM);
  EXPECT_NE(std::string(li_last_error()).find("checksum"), std::string::npos);

  // Model-only file loaded without keys / with the right keys.
  ASSERT_EQ(li_index_save(idx, path.c_str(), 0), LI_OK);
  EXPECT_EQ(li_index_load(path.c_str(), nullptr, &loaded), LI_ERR_KEYS_MISMATCH);
  li_load_options opt;
  li_load_options_init(&opt);
  opt.keys = keys.data();
  opt.key_count = keys.size();
  ASSERT_EQ(li_index_load(path.c_str(), &opt, &loaded), LI_OK) << li_last_error();
  int32_t pos = -2;
  EXPECT_EQ(li_index_lookup(loaded, keys[77], &pos), LI_OK);
  EXPECT_EQ(pos, 77);

  li_index_info info{};
  EXPECT_EQ(li_index_get_info(loaded, &info), LI_ERR_INVALID_ARGUMENT);  // struct_size unset
  info.struct_size = sizeof info;
  ASSERT_EQ(li_index_get_info(loaded, &info), LI_OK);
  EXPECT_EQ(info.key_count, keys.size());
  EXPECT_EQ(info.memory_mapped, 1);

  li_index_free(loaded);
  li_index_free(idx);
  std::remove(path.c_str());
}

TEST(CApi, LastErrorIsPerThread) {
  li_index* idx = nullptr;
  ASSERT_EQ(li_index_load("/definitely/missing.lim", nullptr, &idx), LI_ERR_IO);
  const std::string mine = li_last_error();
  std::string other = "unset";
  std::thread([&] { other = li_last_error(); }).join();
  EXPECT_FALSE(mine.empty());
  EXPECT_TRUE(other.empty());  // a fresh thread has seen no error
}

TEST(CApi, StatusStringsAndBatchEdgeCases) {
  for (int s = LI_OK; s <= LI_ERR_INTERNAL; ++s) {
    EXPECT_EQ(std::strncmp(li_status_string(static_cast<li_status>(s)), "LI_", 3), 0);
  }
  const auto keys = learnedindex::data::sequential(2000, 10);
  li_index* idx = build_small(keys);
  EXPECT_EQ(li_index_lookup_batch(idx, nullptr, 0, nullptr, 4), LI_OK);  // empty batch
  EXPECT_EQ(li_index_lookup_batch(idx, nullptr, 5, nullptr, 4), LI_ERR_INVALID_ARGUMENT);
  std::vector<int32_t> out(keys.size());
  ASSERT_EQ(li_index_lookup_batch(idx, keys.data(), keys.size(), out.data(), 3), LI_OK);
  for (std::size_t i = 0; i < keys.size(); ++i) ASSERT_EQ(out[i], static_cast<int32_t>(i));
  li_index_free(idx);
}
