// =============================================================================
// deployed_index.cpp — build / save / load of runtime-typed FastRMI models.
// =============================================================================
#include "learnedindex/deployed_index.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <type_traits>
#include <utility>

#include "learnedindex/detail/byte_io.h"
#include "learnedindex/detail/crc32c.h"
#include "learnedindex/errors.h"
#include "learnedindex/parallel.h"

namespace learnedindex {

namespace mf = model_format;

const char* to_string(RouterKind kind) noexcept {
  switch (kind) {
    case RouterKind::kLinear:
      return "linear";
    case RouterKind::kNeuralF64:
      return "neural-f64";
    case RouterKind::kNeuralF32:
      return "neural-f32";
    case RouterKind::kNeuralW8A16:
      return "neural-w8a16";
  }
  return "unknown";
}

namespace {

// The file stores FastStage2Model records verbatim, so the struct layout is
// part of the format. These asserts turn an accidental layout change into a
// compile error instead of silently corrupt models.
static_assert(sizeof(FastStage2Model) == mf::kStage2RecordBytes, "stage-2 record size");
static_assert(offsetof(FastStage2Model, slope) == 0, "stage-2 layout");
static_assert(offsetof(FastStage2Model, intercept) == 8, "stage-2 layout");
static_assert(offsetof(FastStage2Model, min_error) == 16, "stage-2 layout");
static_assert(offsetof(FastStage2Model, max_error) == 20, "stage-2 layout");

// True on little-endian hosts (the only byte order the format supports).
bool host_is_little_endian() noexcept {
  const std::uint16_t probe = 1;
  unsigned char first;
  std::memcpy(&first, &probe, 1);
  return first == 1;
}

// ---- training configuration in the META section ---------------------------
// Linear routers have no configuration; their META block holds zeros, so
// every file has the same META layout.
void write_config(detail::ByteWriter& w, const LinearStage1::Config& /*c*/) {
  for (int i = 0; i < 6; ++i) w.put(std::uint64_t{0});
}
void write_config(detail::ByteWriter& w, const NeuralStage1::Config& c) {
  w.put(static_cast<std::uint64_t>(c.hidden_size));
  w.put(static_cast<std::int64_t>(c.epochs));
  w.put(static_cast<std::uint64_t>(c.batch_size));
  w.put(c.learning_rate);
  w.put(static_cast<std::uint64_t>(c.train_samples));
  w.put(c.seed);
}
void read_config(detail::ByteReader& r, LinearStage1::Config& /*c*/) {
  for (int i = 0; i < 6; ++i) (void)r.get<std::uint64_t>();
}
void read_config(detail::ByteReader& r, NeuralStage1::Config& c) {
  c.hidden_size = static_cast<std::size_t>(r.get<std::uint64_t>());
  c.epochs = static_cast<int>(r.get<std::int64_t>());
  c.batch_size = static_cast<std::size_t>(r.get<std::uint64_t>());
  c.learning_rate = r.get<double>();
  c.train_samples = static_cast<std::size_t>(r.get<std::uint64_t>());
  c.seed = r.get<std::int64_t>();
}

// One entry of the section table.
struct SectionEntry {
  mf::Section kind;
  std::uint64_t offset;
  std::uint64_t bytes;
  std::uint32_t crc;
};

// ---------------------------------------------------------------------------
// Serialisation of one concrete FastRMI.
// ---------------------------------------------------------------------------
template <class Stage1>
std::vector<unsigned char> serialize(const FastRMI<Stage1>& rmi, RouterKind kind,
                                     const SaveOptions& options) {
  const KeyView keys = rmi.keys();
  const std::size_t n = keys.size();
  const std::size_t S = rmi.num_stage2_models();
  const std::uint32_t section_count = options.include_keys ? 4u : 3u;

  // Step 1: reserve the header and the section table; fill them in last.
  detail::ByteWriter w;
  w.bytes().resize(mf::kHeaderBytes + section_count * mf::kSectionEntryBytes, 0);
  w.align(mf::kSectionAlign);
  std::vector<SectionEntry> table;

  // Helper: run `write_payload` as one 64-byte-aligned, checksummed section.
  auto section = [&](mf::Section kind_tag, auto&& write_payload) {
    w.align(mf::kSectionAlign);
    const std::size_t offset = w.size();
    write_payload();
    const std::size_t bytes = w.size() - offset;
    table.push_back({kind_tag, offset, bytes, detail::crc32c(w.data() + offset, bytes)});
  };

  // Step 2: META: router kind, training config, statistics.
  section(mf::Section::kMeta, [&] {
    w.put(static_cast<std::uint32_t>(kind));
    w.put(std::uint32_t{0});
    write_config(w, rmi.config());
    const ErrorStats st = rmi.error_stats();
    w.put(static_cast<std::uint64_t>(st.non_empty_buckets));
    w.put(st.average_window_size);
    w.put(st.max_window_size);
  });

  // Step 3: ROUTER: the stage-1 parameters, written by the policy itself.
  section(mf::Section::kRouter, [&] { rmi.stage1().save(w); });

  // Step 4: STAGE2: field by field, with explicit zero padding, so the
  // bytes are deterministic (struct padding is otherwise unspecified).
  section(mf::Section::kStage2, [&] {
    const FastStage2Model* m = rmi.stage2_data();
    for (std::size_t i = 0; i < S; ++i) {
      w.put(m[i].slope);
      w.put(m[i].intercept);
      w.put(m[i].min_error);
      w.put(m[i].max_error);
      w.put(std::uint64_t{0});
    }
  });

  // Step 5: KEYS (optional).
  if (options.include_keys) {
    section(mf::Section::kKeys, [&] { w.put_array(keys.data(), n); });
  }

  // Step 6: section table.
  for (std::size_t i = 0; i < table.size(); ++i) {
    const std::size_t at = mf::kHeaderBytes + i * mf::kSectionEntryBytes;
    w.patch(at + 0, static_cast<std::uint32_t>(table[i].kind));
    w.patch(at + 4, std::uint32_t{0});
    w.patch(at + 8, table[i].offset);
    w.patch(at + 16, table[i].bytes);
    w.patch(at + 24, table[i].crc);
    w.patch(at + 28, std::uint32_t{0});
  }

  // Step 7: header. Its CRC covers header bytes [0, 60) AND the section
  // table, so every byte that is interpreted is checksummed (only the zero
  // padding between sections is not).
  std::memcpy(w.bytes().data(), mf::kMagic, sizeof mf::kMagic);
  w.patch(8, mf::kVersionMajor);
  w.patch(10, mf::kVersionMinor);
  w.patch(12, static_cast<std::uint32_t>(mf::kHeaderBytes));
  w.patch(16, static_cast<std::uint32_t>(kind));
  w.patch(20, options.include_keys ? mf::kFlagHasKeys : 0u);
  w.patch(24, static_cast<std::uint64_t>(n));
  w.patch(32, static_cast<std::uint64_t>(S));
  w.patch(40, section_count);
  w.patch(44, detail::crc32c(keys.data(), n * sizeof(Key)));
  w.patch(48, static_cast<std::uint64_t>(w.size()));
  w.patch(56, std::uint32_t{0});
  const std::size_t table_end = mf::kHeaderBytes + section_count * mf::kSectionEntryBytes;
  w.patch(60, detail::crc32c(w.data() + mf::kHeaderBytes, table_end - mf::kHeaderBytes,
                             detail::crc32c(w.data(), 60)));
  return std::move(w.bytes());
}

// ---------------------------------------------------------------------------
// Parsing: header + section table into a validated description.
// ---------------------------------------------------------------------------
struct ParsedFile {
  RouterKind kind{};
  std::uint64_t num_keys = 0;
  std::uint64_t num_stage2 = 0;
  std::uint32_t keys_crc = 0;
  bool has_keys = false;
  const SectionEntry* meta = nullptr;
  const SectionEntry* router = nullptr;
  const SectionEntry* stage2 = nullptr;
  const SectionEntry* keys = nullptr;
  std::vector<SectionEntry> sections;
};

[[noreturn]] void format_error(const std::string& why) {
  throw ModelFileError(ModelErrorCode::kFormat, "model file: " + why);
}

void parse_layout(const unsigned char* base, std::size_t size, bool verify, ParsedFile& out) {
  // ---- header ---------------------------------------------------------------
  if (size < mf::kHeaderBytes) format_error("too small for a header");
  if (std::memcmp(base, mf::kMagic, sizeof mf::kMagic) != 0)
    format_error("bad magic (not a .lim model)");
  detail::ByteReader h(base, mf::kHeaderBytes, "header");
  (void)h.get<std::uint64_t>();  // magic, already checked
  const auto major = h.get<std::uint16_t>();
  const auto minor = h.get<std::uint16_t>();
  if (major != mf::kVersionMajor) {
    throw ModelFileError(ModelErrorCode::kVersion,
                         "model file: format version " + std::to_string(major) + "." +
                             std::to_string(minor) + " is not supported (this library reads " +
                             std::to_string(mf::kVersionMajor) + ".x)");
  }
  const auto header_bytes = h.get<std::uint32_t>();
  const auto kind = h.get<std::uint32_t>();
  const auto flags = h.get<std::uint32_t>();
  out.num_keys = h.get<std::uint64_t>();
  out.num_stage2 = h.get<std::uint64_t>();
  const auto section_count = h.get<std::uint32_t>();
  out.keys_crc = h.get<std::uint32_t>();
  const auto file_bytes = h.get<std::uint64_t>();

  if (header_bytes != mf::kHeaderBytes) format_error("unexpected header size");
  if (kind > static_cast<std::uint32_t>(RouterKind::kNeuralW8A16))
    format_error("unknown router kind");
  if ((flags & ~mf::kFlagHasKeys) != 0) format_error("unknown flags");
  if (out.num_keys == 0 || out.num_keys > kMaxKeys) format_error("invalid key count");
  if (out.num_stage2 == 0 || out.num_stage2 > std::numeric_limits<std::uint32_t>::max()) {
    format_error("invalid stage-2 model count");
  }
  if (section_count == 0 || section_count > mf::kMaxSections) format_error("invalid section count");
  if (file_bytes != size) format_error("file is truncated or has trailing bytes");
  out.kind = static_cast<RouterKind>(kind);
  out.has_keys = (flags & mf::kFlagHasKeys) != 0;

  // ---- header + table checksum ----------------------------------------------
  // Always checked (it is tiny), before any table entry is trusted. The
  // section count is bounded above, so table_end cannot overflow.
  const std::size_t table_end =
      mf::kHeaderBytes + std::size_t{section_count} * mf::kSectionEntryBytes;
  if (table_end > size) format_error("section table exceeds file");
  std::uint32_t stored_header_crc;
  std::memcpy(&stored_header_crc, base + 60, 4);
  if (detail::crc32c(base + mf::kHeaderBytes, table_end - mf::kHeaderBytes,
                     detail::crc32c(base, 60)) != stored_header_crc) {
    throw ModelFileError(ModelErrorCode::kChecksum, "model file: header checksum mismatch");
  }

  // ---- section table --------------------------------------------------------
  detail::ByteReader t(base + mf::kHeaderBytes, table_end - mf::kHeaderBytes, "section table");
  out.sections.reserve(section_count);
  for (std::uint32_t i = 0; i < section_count; ++i) {
    SectionEntry e{};
    e.kind = static_cast<mf::Section>(t.get<std::uint32_t>());
    (void)t.get<std::uint32_t>();
    e.offset = t.get<std::uint64_t>();
    e.bytes = t.get<std::uint64_t>();
    e.crc = t.get<std::uint32_t>();
    (void)t.get<std::uint32_t>();
    // Bounds, written so that no addition can overflow.
    if (e.offset % mf::kSectionAlign != 0) format_error("misaligned section");
    if (e.offset < table_end || e.offset > size || e.bytes > size - e.offset) {
      format_error("section outside the file");
    }
    if (verify && detail::crc32c(base + e.offset, static_cast<std::size_t>(e.bytes)) != e.crc) {
      throw ModelFileError(ModelErrorCode::kChecksum,
                           "model file: checksum mismatch in section " +
                               std::to_string(static_cast<std::uint32_t>(e.kind)));
    }
    out.sections.push_back(e);
  }

  // ---- required sections, each at most once ---------------------------------
  // Unknown kinds are skipped: a newer minor version may add sections.
  for (const SectionEntry& e : out.sections) {
    const SectionEntry** slot = nullptr;
    switch (e.kind) {
      case mf::Section::kMeta:
        slot = &out.meta;
        break;
      case mf::Section::kRouter:
        slot = &out.router;
        break;
      case mf::Section::kStage2:
        slot = &out.stage2;
        break;
      case mf::Section::kKeys:
        slot = &out.keys;
        break;
    }
    if (slot == nullptr) continue;
    if (*slot != nullptr) format_error("duplicate section");
    *slot = &e;
  }
  if (!out.meta || !out.router || !out.stage2) format_error("missing a required section");
  if (out.has_keys != (out.keys != nullptr)) format_error("keys flag and sections disagree");
  if (out.stage2->bytes != out.num_stage2 * mf::kStage2RecordBytes)
    format_error("stage-2 size mismatch");
  if (out.keys && out.keys->bytes != out.num_keys * sizeof(Key)) format_error("keys size mismatch");
}

// Builds the concrete FastRMI for one router type from a parsed file.
template <class Stage1>
FastRMI<Stage1> assemble(const unsigned char* base, const ParsedFile& pf, KeyView keys,
                         std::shared_ptr<const void> backing) {
  typename FastRMI<Stage1>::Parts parts;
  parts.num_stage2 = static_cast<std::size_t>(pf.num_stage2);

  // META: router kind (must agree with the header), config, statistics.
  detail::ByteReader meta(base + pf.meta->offset, static_cast<std::size_t>(pf.meta->bytes), "META");
  if (meta.get<std::uint32_t>() != static_cast<std::uint32_t>(pf.kind)) {
    meta.fail("router kind differs from the header");
  }
  (void)meta.get<std::uint32_t>();
  read_config(meta, parts.config);
  parts.stats.non_empty_buckets = static_cast<std::size_t>(meta.get<std::uint64_t>());
  parts.stats.average_window_size = meta.get<double>();
  parts.stats.max_window_size = meta.get<std::int64_t>();

  // ROUTER: parsed by the policy; it must consume the section exactly.
  detail::ByteReader router(base + pf.router->offset, static_cast<std::size_t>(pf.router->bytes),
                            "ROUTER");
  parts.stage1.load(router);
  if (router.remaining() != 0) router.fail("trailing bytes");

  // STAGE2 and KEYS are used in place: zero-copy. Sections are 64-byte
  // aligned within the file, and the file starts on a page (mmap) or a
  // 64-byte boundary (read fallback), so the arrays are correctly aligned.
  parts.stage2 = reinterpret_cast<const FastStage2Model*>(base + pf.stage2->offset);
  parts.keys = keys;
  parts.backing = std::move(backing);
  return FastRMI<Stage1>::from_parts(std::move(parts));
}

void write_file_atomically(const std::string& path, const std::vector<unsigned char>& bytes) {
  // Write to a temporary name, then rename: readers never see a partial
  // file, and a crash mid-write leaves the previous model intact.
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw ModelFileError(ModelErrorCode::kIo, "cannot create '" + tmp + "'");
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) throw ModelFileError(ModelErrorCode::kIo, "cannot write '" + tmp + "'");
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    throw ModelFileError(ModelErrorCode::kIo, "cannot rename '" + tmp + "' to '" + path + "'");
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// DeployedIndex
// ---------------------------------------------------------------------------
DeployedIndex DeployedIndex::build(std::vector<Key> keys, const BuildConfig& config) {
  // Construct the requested alternative; keys move into the index first, so
  // the KeyView the model keeps points at their final location.
  Variant v = [&]() -> Variant {
    switch (config.router) {
      case RouterKind::kLinear:
        return Variant(std::in_place_index<0>, config.num_stage2);
      case RouterKind::kNeuralF64:
        return Variant(std::in_place_index<1>, config.num_stage2, config.neural);
      case RouterKind::kNeuralF32:
        return Variant(std::in_place_index<2>, config.num_stage2, config.neural);
      case RouterKind::kNeuralW8A16:
        return Variant(std::in_place_index<3>, config.num_stage2, config.neural);
    }
    throw std::invalid_argument("unknown router kind");
  }();
  DeployedIndex d(std::move(v));
  d.owned_keys_ = std::move(keys);
  const KeyView view(d.owned_keys_.data(), d.owned_keys_.size());
  std::visit([&](auto& rmi) { rmi.build(view, config.threads); }, d.index_);
  return d;
}

void DeployedIndex::save(const std::string& path, const SaveOptions& options) const {
  const std::vector<unsigned char> bytes =
      std::visit([&](const auto& rmi) { return serialize(rmi, router(), options); }, index_);
  write_file_atomically(path, bytes);
}

DeployedIndex DeployedIndex::load(const std::string& path, const LoadOptions& options) {
  if (!host_is_little_endian()) {
    throw ModelFileError(ModelErrorCode::kUnsupported, "model files require a little-endian host");
  }
  // Step 1: map (or read) the file.
  std::shared_ptr<const sys::MappedFile> file =
      options.use_mmap ? sys::MappedFile::open(path) : sys::MappedFile::read_into_memory(path);
  const unsigned char* base = file->data();

  // Step 2: validate the layout (and section CRCs if requested).
  ParsedFile pf;
  parse_layout(base, file->size(), options.verify_checksums, pf);

  // Step 3: the keys, either in the file or supplied by the caller.
  KeyView keys;
  if (pf.has_keys) {
    keys = KeyView(reinterpret_cast<const Key*>(base + pf.keys->offset),
                   static_cast<std::size_t>(pf.num_keys));
  } else {
    if (options.keys.size() != pf.num_keys) {
      throw ModelFileError(ModelErrorCode::kKeysMismatch,
                           "model file has no keys: supply the " + std::to_string(pf.num_keys) +
                               " keys it was built on (got " + std::to_string(options.keys.size()) +
                               ")");
    }
    if (options.verify_supplied_keys &&
        detail::crc32c(options.keys.data(), options.keys.size() * sizeof(Key)) != pf.keys_crc) {
      throw ModelFileError(ModelErrorCode::kKeysMismatch,
                           "supplied keys differ from the keys the model was built on");
    }
    keys = options.keys;
  }

  // Step 4: assemble the concrete index, which keeps the mapping alive.
  std::shared_ptr<const void> backing = file;
  auto make = [&]() -> Variant {
    switch (pf.kind) {
      case RouterKind::kLinear:
        return Variant(std::in_place_index<0>, assemble<LinearStage1>(base, pf, keys, backing));
      case RouterKind::kNeuralF64:
        return Variant(std::in_place_index<1>, assemble<NeuralStage1>(base, pf, keys, backing));
      case RouterKind::kNeuralF32:
        return Variant(std::in_place_index<2>, assemble<NeuralF32Stage1>(base, pf, keys, backing));
      case RouterKind::kNeuralW8A16:
        return Variant(std::in_place_index<3>,
                       assemble<NeuralW8A16Stage1>(base, pf, keys, backing));
    }
    format_error("unknown router kind");
  };
  DeployedIndex d(make());
  d.file_ = std::move(file);
  return d;
}

Position DeployedIndex::lookup(Key key) const noexcept {
  return dispatch([key](const auto& rmi) { return rmi.lookup(key); });
}

void DeployedIndex::lookup_batch(const Key* keys, std::size_t count, Position* out,
                                 std::size_t threads, const std::vector<int>& cpus) const {
  dispatch([&](const auto& rmi) { parallel_lookup(rmi, keys, count, out, threads, cpus); });
}

std::size_t DeployedIndex::size() const noexcept {
  return dispatch([](const auto& rmi) { return rmi.keys().size(); });
}
std::size_t DeployedIndex::num_stage2() const noexcept {
  return dispatch([](const auto& rmi) { return rmi.num_stage2_models(); });
}
std::size_t DeployedIndex::memory_bytes() const noexcept {
  return dispatch([](const auto& rmi) { return rmi.memory_bytes(); });
}
std::string DeployedIndex::name() const {
  return dispatch([](const auto& rmi) { return rmi.name(); });
}
ErrorStats DeployedIndex::error_stats() const noexcept {
  return dispatch([](const auto& rmi) { return rmi.error_stats(); });
}
KeyView DeployedIndex::keys() const noexcept {
  return dispatch([](const auto& rmi) { return rmi.keys(); });
}

}  // namespace learnedindex
