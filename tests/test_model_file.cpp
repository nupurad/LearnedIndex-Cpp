// =============================================================================
// Model files: round trips for every router, zero-copy loading, determinism,
// model-only files, and robustness against corrupted and truncated input
// (every byte flipped, every truncation length). Run under ASan to prove
// that bad files never cause an out-of-bounds access.
// =============================================================================
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "learnedindex/detail/crc32c.h"
#include "learnedindex/learnedindex.h"

namespace li = learnedindex;
namespace mf = learnedindex::model_format;

namespace {

// A unique temporary path per test (removed by the fixture).
std::string temp_path(const std::string& tag) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  std::string name = std::string(info->test_suite_name()) + "_" + info->name() + "_" + tag;
  for (char& c : name) {
    if (c == '/') c = '_';  // parameterised test names contain '/'
  }
  return ::testing::TempDir() + "li_" + name + ".lim";
}

std::vector<unsigned char> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_file(const std::string& path, const std::vector<unsigned char>& bytes, std::size_t n) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(n));
}

li::DeployedIndex::BuildConfig config_for(li::RouterKind kind, std::size_t stage2) {
  li::DeployedIndex::BuildConfig cfg;
  cfg.router = kind;
  cfg.num_stage2 = stage2;
  cfg.neural.epochs = 5;  // quick: accuracy is irrelevant here
  cfg.neural.train_samples = 4096;
  return cfg;
}

// Expects `fn` to throw ModelFileError with the given code.
template <class Fn>
void expect_model_error(li::ModelErrorCode code, Fn&& fn) {
  try {
    fn();
    ADD_FAILURE() << "expected ModelFileError";
  } catch (const li::ModelFileError& e) {
    EXPECT_EQ(static_cast<int>(e.code()), static_cast<int>(code)) << e.what();
  }
}

}  // namespace

class ModelFileRoundTrip : public ::testing::TestWithParam<li::RouterKind> {};

TEST_P(ModelFileRoundTrip, LoadedIndexAnswersIdenticallyAndZeroCopy) {
  const auto keys = li::data::lognormal(50'000, 14.0, 2.0, 21);
  const auto built = li::DeployedIndex::build(keys, config_for(GetParam(), 512));
  const std::string path = temp_path(li::to_string(GetParam()));
  built.save(path);

  const auto loaded = li::DeployedIndex::load(path);
  EXPECT_EQ(loaded.router(), GetParam());
  EXPECT_EQ(loaded.name(), built.name());
  EXPECT_EQ(loaded.size(), keys.size());
  EXPECT_EQ(loaded.error_stats().to_string(), built.error_stats().to_string());
  EXPECT_TRUE(loaded.is_memory_mapped());
  // Zero-copy: the stage-2 table and keys are used in place in the mapping.
  std::visit([](const auto& rmi) { EXPECT_TRUE(rmi.is_external()); }, loaded.variant());
  EXPECT_NE(loaded.keys().data(), built.keys().data());

  const auto queries = li::data::sample_queries_with_misses(keys, 30'000, 0.3, 22);
  for (const li::Key q : queries) ASSERT_EQ(loaded.lookup(q), built.lookup(q)) << q;
  std::remove(path.c_str());
}

INSTANTIATE_TEST_SUITE_P(AllRouters, ModelFileRoundTrip,
                         ::testing::Values(li::RouterKind::kLinear, li::RouterKind::kNeuralF64,
                                           li::RouterKind::kNeuralF32,
                                           li::RouterKind::kNeuralW8A16),
                         [](const auto& param_info) {
                           std::string name = li::to_string(param_info.param);
                           for (char& c : name) {
                             if (c == '-') c = '_';
                           }
                           return name;
                         });

TEST(ModelFile, BytesAreDeterministic) {
  // Same model -> same bytes; and load + save reproduces the file exactly.
  const auto keys = li::data::uniform(20'000, 0, 1'000'000'000'000LL, 23);
  const auto a = li::DeployedIndex::build(keys, config_for(li::RouterKind::kNeuralW8A16, 256));
  const auto b = li::DeployedIndex::build(keys, config_for(li::RouterKind::kNeuralW8A16, 256));
  const std::string pa = temp_path("a"), pb = temp_path("b"), pc = temp_path("c");
  a.save(pa);
  b.save(pb);
  li::DeployedIndex::load(pa).save(pc);
  EXPECT_EQ(read_file(pa), read_file(pb));
  EXPECT_EQ(read_file(pa), read_file(pc));
  for (const auto& p : {pa, pb, pc}) std::remove(p.c_str());
}

TEST(ModelFile, ReadIntoMemoryFallbackWorks) {
  const auto keys = li::data::sequential(10'000, 5);
  const auto built = li::DeployedIndex::build(keys, config_for(li::RouterKind::kLinear, 64));
  const std::string path = temp_path("copy");
  built.save(path);
  li::LoadOptions opt;
  opt.use_mmap = false;
  const auto loaded = li::DeployedIndex::load(path, opt);
  EXPECT_FALSE(loaded.is_memory_mapped());
  for (const li::Key k : keys) ASSERT_EQ(loaded.lookup(k), built.lookup(k));
  std::remove(path.c_str());
}

TEST(ModelFile, ModelOnlyFileNeedsTheRightKeys) {
  const auto keys = li::data::uniform(20'000, 0, 1'000'000'000LL, 24);
  const auto built = li::DeployedIndex::build(keys, config_for(li::RouterKind::kLinear, 128));
  const std::string path = temp_path("model_only");
  li::SaveOptions so;
  so.include_keys = false;
  built.save(path, so);
  // A model-only file is much smaller: no 8-byte-per-key section.
  EXPECT_LT(read_file(path).size(), keys.size() * sizeof(li::Key) / 4);

  // No keys supplied.
  expect_model_error(li::ModelErrorCode::kKeysMismatch, [&] { li::DeployedIndex::load(path); });
  // Same count, different keys: caught by the stored CRC-32C fingerprint.
  auto other = keys;
  other.back() += 1;
  li::LoadOptions wrong;
  wrong.keys = other;
  expect_model_error(li::ModelErrorCode::kKeysMismatch,
                     [&] { li::DeployedIndex::load(path, wrong); });
  // The right keys.
  li::LoadOptions right;
  right.keys = keys;
  const auto loaded = li::DeployedIndex::load(path, right);
  for (std::size_t i = 0; i < keys.size(); i += 7) {
    ASSERT_EQ(loaded.lookup(keys[i]), static_cast<li::Position>(i));
  }
  std::remove(path.c_str());
}

TEST(ModelFile, VersionMagicAndHeaderChecks) {
  const auto keys = li::data::sequential(1000, 0);
  const auto built = li::DeployedIndex::build(keys, config_for(li::RouterKind::kLinear, 16));
  const std::string path = temp_path("hdr");
  built.save(path);
  const auto good = read_file(path);

  // Unsupported major version (with a correct header CRC): kVersion.
  auto v2 = good;
  const std::uint16_t major2 = 2;
  std::memcpy(v2.data() + 8, &major2, 2);
  write_file(path, v2, v2.size());
  expect_model_error(li::ModelErrorCode::kVersion, [&] { li::DeployedIndex::load(path); });

  // Not a model file.
  auto bad_magic = good;
  bad_magic[0] = 'X';
  write_file(path, bad_magic, bad_magic.size());
  expect_model_error(li::ModelErrorCode::kFormat, [&] { li::DeployedIndex::load(path); });

  // A changed key count: the header CRC catches it.
  auto bad_count = good;
  bad_count[24] ^= 0x01;
  write_file(path, bad_count, bad_count.size());
  expect_model_error(li::ModelErrorCode::kChecksum, [&] { li::DeployedIndex::load(path); });

  // Missing file / unwritable destination.
  expect_model_error(li::ModelErrorCode::kIo, [&] { li::DeployedIndex::load(path + ".missing"); });
  expect_model_error(li::ModelErrorCode::kIo, [&] { built.save("/nonexistent-dir/x.lim"); });
  std::remove(path.c_str());
}

// Builds a small W8A16 model file (exercises the most complex router parser)
// and returns its bytes.
std::vector<unsigned char> small_model_bytes(const std::string& path) {
  const auto keys = li::data::lognormal(400, 14.0, 2.0, 25);
  const auto built = li::DeployedIndex::build(keys, config_for(li::RouterKind::kNeuralW8A16, 16));
  built.save(path);
  return read_file(path);
}

TEST(ModelFileFuzz, EveryFlippedByteIsDetectedOrHarmless) {
  const std::string path = temp_path("fuzz");
  const auto good = small_model_bytes(path);

  // Bytes covered by a checksum: header + table, and every section.
  std::vector<bool> covered(good.size(), false);
  std::uint32_t sections;
  std::memcpy(&sections, good.data() + 40, 4);
  const std::size_t table_end = mf::kHeaderBytes + sections * mf::kSectionEntryBytes;
  for (std::size_t i = 0; i < table_end; ++i) covered[i] = true;
  for (std::uint32_t s = 0; s < sections; ++s) {
    std::uint64_t off, bytes;
    const std::size_t entry = mf::kHeaderBytes + std::size_t{s} * mf::kSectionEntryBytes;
    std::memcpy(&off, good.data() + entry + 8, 8);
    std::memcpy(&bytes, good.data() + entry + 16, 8);
    for (std::uint64_t i = off; i < off + bytes; ++i) covered[i] = true;
  }

  std::size_t detected = 0;
  for (std::size_t i = 0; i < good.size(); ++i) {
    auto bad = good;
    bad[i] ^= 0xFF;
    write_file(path, bad, bad.size());
    try {
      const auto idx = li::DeployedIndex::load(path);  // verify_checksums = true
      // Loading may only succeed when the flipped byte is unused padding.
      ASSERT_FALSE(covered[i]) << "corruption at byte " << i << " was not detected";
      (void)idx.lookup(0);
    } catch (const li::ModelFileError&) {
      ++detected;
    }
  }
  // Nearly every byte is covered (only inter-section padding is not).
  EXPECT_GT(detected, good.size() * 9 / 10);
  std::remove(path.c_str());
}

TEST(ModelFileFuzz, UncheckedLoadsOfCorruptFilesNeverCrash) {
  // With section checksums disabled, a corrupt file may load and give wrong
  // answers, but structural validation must still prevent any out-of-bounds
  // access (meaningful under AddressSanitizer).
  const std::string path = temp_path("fuzz_nocrc");
  const auto good = small_model_bytes(path);
  li::LoadOptions opt;
  opt.verify_checksums = false;
  std::size_t rejected = 0;
  for (std::size_t i = 0; i < good.size(); i += 3) {
    auto bad = good;
    bad[i] ^= 0x5A;
    write_file(path, bad, bad.size());
    try {
      const auto idx = li::DeployedIndex::load(path, opt);
      for (const li::Key q : {li::Key{0}, li::Key{-1}, std::numeric_limits<li::Key>::max(),
                              idx.keys()[idx.size() / 2]}) {
        const li::Position p = idx.lookup(q);
        ASSERT_GE(p, li::kNotFound);
        ASSERT_LT(p, static_cast<li::Position>(idx.size()));
      }
    } catch (const li::ModelFileError&) {
      ++rejected;  // rejected by structural validation: also fine
    }
  }
  // Structural checks alone (no CRCs) still reject a share of corruptions.
  EXPECT_GT(rejected, 0u);
  std::remove(path.c_str());
}

TEST(ModelFileFuzz, EveryTruncationIsRejected) {
  const std::string path = temp_path("trunc");
  const auto good = small_model_bytes(path);
  for (std::size_t len = 0; len < good.size(); ++len) {
    write_file(path, good, len);
    EXPECT_THROW(li::DeployedIndex::load(path), li::ModelFileError) << "length " << len;
  }
  std::remove(path.c_str());
}

TEST(Crc32c, KnownVectorAndHardwareMatchesSoftware) {
  const char* check = "123456789";
  EXPECT_EQ(li::detail::crc32c(check, 9), 0xE3069283u);
  EXPECT_EQ(li::detail::crc32c_portable(check, 9), 0xE3069283u);
  std::vector<unsigned char> buf(10'003);
  for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<unsigned char>(i * 131 + 7);
  for (std::size_t len : {0u, 1u, 7u, 8u, 9u, 63u, 10'003u}) {
    EXPECT_EQ(li::detail::crc32c(buf.data(), len), li::detail::crc32c_portable(buf.data(), len));
  }
  // Chaining two halves equals one pass.
  EXPECT_EQ(li::detail::crc32c(buf.data() + 5000, 5003, li::detail::crc32c(buf.data(), 5000)),
            li::detail::crc32c(buf.data(), buf.size()));
}
