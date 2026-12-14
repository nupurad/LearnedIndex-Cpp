// =============================================================================
// benchmark.cpp — the li_bench program.
//
// For each synthetic dataset (sequential, uniform, lognormal) it:
//   1. generates the keys and a stream of hit-only queries,
//   2. builds every index and times the build,
//   3. checks every index's answers against binary search (any mismatch is
//      reported and flags that index's timing as unreliable),
//   4. warms caches and branch predictors, then times `--repeats` passes over
//      all queries and reports the best one in nanoseconds per lookup,
//   5. reports the exact memory each index owns.
//
// The timing loop is a function template instantiated once per index type,
// so lookup() is a direct, inlinable call. One extra row runs the linear RMI
// through the virtual IIndex interface, to measure the cost of dynamic
// dispatch.
//
// Rows are grouped by phase:
//   Phase 1  the faithful Java port;
//   Phase 2  memory layout / SIMD / quantisation (with "[batch]" rows: 16
//            queries at a time with software prefetching, i.e. throughput);
//   Phase 3  Linux: the same structures on 2 MB transparent huge pages, and
//            the std::map node-layout experiment;
//   Phase 4  deployment: multithreaded (deterministic) build, model file
//            size / save / load (mmap vs copy, with and without CRC
//            verification), and multithreaded lookup throughput.
//
// Phase 3 also makes the run itself more trustworthy and explainable:
//   * the process pins itself to the fastest CPU core (--cpu N / --no-pin);
//   * hardware counters (perf_event_open) are read around every timed
//     measurement and printed per lookup. Where the kernel forbids them, the
//     kernel's own per-thread usage figures (getrusage) are reported instead;
//   * the timed loops live in non-inlined functions named timed_*_pass, so
//     Valgrind's callgrind can restrict its cache simulation to them
//     (tools/callgrind_lookup.sh).
// =============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "learnedindex/detail/crc32c.h"
#include "learnedindex/learnedindex.h"

namespace li = learnedindex;
namespace sys = learnedindex::sys;

#if defined(__GNUC__) || defined(__clang__)
#define LI_NOINLINE __attribute__((noinline))
#else
#define LI_NOINLINE
#endif

namespace {

// ---------------------------------------------------------------------------
// Benchmark configuration (defaults match the Java harness).
// ---------------------------------------------------------------------------
struct Options {
  std::size_t num_keys = 5'000'000;     // --n
  std::size_t num_queries = 2'000'000;  // --queries
  std::size_t warmup = 1'000'000;       // --warmup
  std::size_t repeats = 3;              // --repeats: timed passes, best one reported
  std::size_t rmi_stage2 = 10'000;      // stage-2 models in both RMIs
  std::size_t btree_order = 256;        // B+tree fan-out
  std::size_t nn_hidden = 16;           // NeuralRMI hidden units
  std::int64_t seed = 0xC0FFEE;         // dataset / query seed
  int cpu = -1;                         // --cpu N (-1 = fastest core)
  bool pin = true;                      // --no-pin disables pinning
  bool counters = true;                 // --no-counters disables perf_event
  std::string only;                     // --only PATTERN: run matching rows only
  std::string dataset;                  // --dataset NAME: run one dataset only
  std::size_t max_threads = 0;          // --threads N (0 = all allowed CPUs)
  std::vector<int> cpus;                // CPUs allowed at start-up (before pinning)
};

// ---------------------------------------------------------------------------
// do_not_optimize — stops the compiler from deleting work whose result is
// otherwise unused. The empty asm block claims to read `value` and touch
// memory, so the computation that produced it must really happen.
// ---------------------------------------------------------------------------
template <class T>
inline void do_not_optimize(const T& value) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "r,m"(value) : "memory");
#else
  static volatile T sink;
  sink = value;
#endif
}

// Wall-clock helper: nanoseconds from a monotonic clock.
using Clock = std::chrono::steady_clock;
double elapsed_ns(Clock::time_point start) {
  return static_cast<double>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

// ---------------------------------------------------------------------------
// The timed loops. Kept out of line (noinline) for two reasons: profilers
// can attribute cost to them by name, and callgrind can be told to simulate
// caches only inside them (--toggle-collect='*timed_*_pass*'). lookup() is
// still inlined *into* them, so measuring them costs nothing extra.
// ---------------------------------------------------------------------------
template <class Index>
LI_NOINLINE std::int64_t timed_lookup_pass(const Index& index, const li::Key* queries,
                                           std::size_t count) {
  // XOR-fold the answers so no lookup can be removed as dead code.
  std::int64_t sink = 0;
  for (std::size_t i = 0; i < count; ++i) sink ^= index.lookup(queries[i]);
  return sink;
}

template <class Index>
LI_NOINLINE void timed_batch_pass(const Index& index, const li::Key* queries, std::size_t count,
                                  li::Position* out) {
  index.lookup_batch(queries, count, out);
}

// Shell-style match where '*' matches any run of characters. --only uses it,
// so "std::map" selects exactly that row and "S+Tree*" selects a family.
bool glob_match(const char* pattern, const char* text) {
  if (*pattern == '\0') return *text == '\0';
  if (*pattern == '*') {
    // '*' either matches nothing, or swallows one more character of text.
    return glob_match(pattern + 1, text) || (*text != '\0' && glob_match(pattern, text + 1));
  }
  return *text == *pattern && glob_match(pattern + 1, text + 1);
}

// ---------------------------------------------------------------------------
// Everything one dataset run shares.
// ---------------------------------------------------------------------------
struct Run {
  const Options& opt;
  li::KeyView keys;                            // the keys indexes are built on
  const std::vector<li::Key>& queries;         // hit-only query stream
  const std::vector<li::Position>& reference;  // correct answers (binary search)
  sys::PerfCounterGroup* perf;                 // null when counters are off/unavailable
  sys::ThreadUsage* disturbance;               // accumulated usage during timed passes

  bool selected(const std::string& label) const {
    return opt.only.empty() || glob_match(opt.only.c_str(), label.c_str());
  }
};

// ---------------------------------------------------------------------------
// Runs `repeats` timed passes of `pass` (a callable doing one full pass over
// the queries) and returns the best ns per lookup. Hardware counters and
// kernel usage are collected around all passes together; the counter line is
// printed per lookup (averaged over every timed pass).
// ---------------------------------------------------------------------------
template <class Pass>
double measure(const Run& run, Pass&& pass) {
  const std::size_t q = run.queries.size();
  const sys::ThreadUsage before = sys::thread_usage();
  if (run.perf) run.perf->start();

  double best = 0.0;
  for (std::size_t rep = 0; rep < run.opt.repeats; ++rep) {
    const auto start = Clock::now();
    pass();
    const double ns = elapsed_ns(start) / static_cast<double>(q);
    best = (rep == 0) ? ns : std::min(best, ns);
  }

  if (run.perf) run.perf->stop();
  const sys::ThreadUsage after = sys::thread_usage();
  run.disturbance->minor_faults += after.minor_faults - before.minor_faults;
  run.disturbance->major_faults += after.major_faults - before.major_faults;
  run.disturbance->voluntary_switches += after.voluntary_switches - before.voluntary_switches;
  run.disturbance->involuntary_switches += after.involuntary_switches - before.involuntary_switches;
  return best;
}

// Prints the per-lookup hardware-event line under a table row.
void print_counters(const Run& run) {
  if (!run.perf) return;
  const double lookups = static_cast<double>(run.queries.size() * run.opt.repeats);
  double cycles = std::nan("");
  double instr = std::nan("");
  std::string line = "        per lookup:";
  char buf[64];
  for (const auto& s : run.perf->read()) {
    const double v = s.value / lookups;
    if (s.event == sys::PerfEvent::kCycles) cycles = v;
    if (s.event == sys::PerfEvent::kInstructions) instr = v;
    std::snprintf(buf, sizeof buf, "  %s %.2f", sys::to_string(s.event), v);
    line += buf;
  }
  if (!std::isnan(cycles) && !std::isnan(instr) && cycles > 0) {
    std::snprintf(buf, sizeof buf, "  IPC %.2f", instr / cycles);
    line += buf;
  }
  std::printf("%s\n", line.c_str());
}

void print_row(const std::string& label, double build_ms, double ns, std::size_t bytes) {
  char build[32];
  if (build_ms < 0) {
    std::snprintf(build, sizeof build, "%s", "-");
  } else {
    std::snprintf(build, sizeof build, "%.2f", build_ms);
  }
  std::printf(" %-48s | %12s | %14.2f | %12.1f\n", label.c_str(), build, ns,
              static_cast<double>(bytes) / 1024.0);
}

// ---------------------------------------------------------------------------
// The measurement for one index (constructed by the caller, so the caller
// can read error statistics from it afterwards without rebuilding).
// ---------------------------------------------------------------------------
template <class Index>
void bench_one(Index& index, const std::string& label, const Run& run) {
  if (!run.selected(label)) return;
  const std::size_t q = run.queries.size();

  // Step 1: build, timed.
  const auto build_start = Clock::now();
  index.build(run.keys);
  const double build_ms = elapsed_ns(build_start) / 1e6;

  // Step 2: correctness. Every answer must match plain binary search.
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < q; ++i) {
    const li::Position got = index.lookup(run.queries[i]);
    if (got != run.reference[i]) {
      if (mismatches < 5) {
        std::fprintf(stderr, "  !! mismatch in %s at query[%zu]=%lld : got %d, expected %d\n",
                     label.c_str(), i, static_cast<long long>(run.queries[i]), got,
                     run.reference[i]);
      }
      ++mismatches;
    }
  }
  if (mismatches > 0) {
    std::fprintf(stderr, "  !! %s had %zu total mismatches - TIMING BELOW IS UNRELIABLE\n",
                 label.c_str(), mismatches);
  }

  // Step 3: warm-up: caches, branch predictor and TLB see the workload first.
  std::int64_t sink = 0;
  for (std::size_t i = 0; i < run.opt.warmup; ++i) sink ^= index.lookup(run.queries[i % q]);

  // Step 4: the timed passes (best reported), with counters around them.
  const double ns = measure(run, [&] { sink ^= timed_lookup_pass(index, run.queries.data(), q); });
  do_not_optimize(sink);

  // Step 5: report.
  print_row(label, build_ms, ns, index.memory_bytes());
  print_counters(run);
}

template <class Index>
void bench_one(Index& index, const Run& run) {
  bench_one(index, index.name(), run);
}

// ---------------------------------------------------------------------------
// Batched variant: the index is already built (by bench_one), so callers
// invoke this only when the base row was selected; the "[batch]" row itself
// can still be filtered out by --only. The "ns per lookup" here is amortised
// throughput, not single-query latency.
// ---------------------------------------------------------------------------
template <class Index>
void bench_batch(const Index& index, const std::string& base_label, const Run& run) {
  const std::string label = base_label + " [batch]";
  if (!run.selected(label)) return;
  const std::size_t q = run.queries.size();
  std::vector<li::Position> out(q);

  // Step 1: correctness of the batched path.
  index.lookup_batch(run.queries.data(), q, out.data());
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < q; ++i)
    mismatches += static_cast<std::size_t>(out[i] != run.reference[i]);
  if (mismatches > 0) {
    std::fprintf(stderr, "  !! %s had %zu mismatches - TIMING BELOW IS UNRELIABLE\n", label.c_str(),
                 mismatches);
  }

  // Step 2: warm-up (one partial pass), then the timed passes.
  index.lookup_batch(run.queries.data(), std::min(run.opt.warmup, q), out.data());
  const double ns =
      measure(run, [&] { timed_batch_pass(index, run.queries.data(), q, out.data()); });
  do_not_optimize(out[q / 2]);

  print_row(label, -1.0, ns, index.memory_bytes());
  print_counters(run);
}

// Prints a group heading inside a dataset table.
void section(const char* title) { std::printf(" -- %s\n", title); }

// "X.X of Y.Y MB in huge pages" for one buffer.
std::string thp_report(const void* p, std::size_t bytes) {
  char buf[96];
  std::snprintf(buf, sizeof buf, "%.1f MB mapping, %.1f MB in 2 MB pages",
                static_cast<double>(bytes) / (1 << 20),
                static_cast<double>(sys::huge_page_bytes(p)) / (1 << 20));
  return buf;
}

// ---------------------------------------------------------------------------
// Phase 4: deployment measurements for one dataset.
// ---------------------------------------------------------------------------

// Best-of-`reps` wall time of fn(), in milliseconds.
template <class Fn>
double best_ms(int reps, Fn&& fn) {
  double best = 0.0;
  for (int r = 0; r < reps; ++r) {
    const auto t = Clock::now();
    fn();
    const double ms = elapsed_ns(t) / 1e6;
    best = (r == 0) ? ms : std::min(best, ms);
  }
  return best;
}

// Bit-for-bit equality of two doubles (distinguishes -0.0 from +0.0, and
// treats identical NaN payloads as equal, unlike ==).
bool same_bits(double a, double b) {
  std::uint64_t x;
  std::uint64_t y;
  std::memcpy(&x, &a, sizeof x);
  std::memcpy(&y, &b, sizeof y);
  return x == y;
}

// True when two FastRMIs hold the same stage-2 models (padding ignored).
template <class Rmi>
bool same_model(const Rmi& a, const Rmi& b) {
  for (std::size_t m = 0; m < a.num_stage2_models(); ++m) {
    const auto& x = a.stage2_data()[m];
    const auto& y = b.stage2_data()[m];
    if (!same_bits(x.slope, y.slope) || !same_bits(x.intercept, y.intercept) ||
        x.min_error != y.min_error || x.max_error != y.max_error) {
      return false;
    }
  }
  return a.error_stats().to_string() == b.error_stats().to_string();
}

// Thread counts to sweep: 1, 2, 4, ... up to the limit (and the limit itself).
std::vector<std::size_t> thread_sweep(std::size_t limit) {
  std::vector<std::size_t> out;
  for (std::size_t t = 1; t < limit; t *= 2) out.push_back(t);
  out.push_back(limit);
  return out;
}

void run_deployment(const char* dataset, const std::vector<li::Key>& keys,
                    const std::vector<li::Key>& queries, const std::vector<li::Position>& reference,
                    const Options& opt) {
  const std::size_t max_t = opt.max_threads > 0 ? opt.max_threads : opt.cpus.size();
  const std::vector<std::size_t> sweep = thread_sweep(std::max<std::size_t>(1, max_t));
  std::printf("\n -- Phase 4: deployment (parallel build, model file, mmap, threads)\n");

  // The main thread is pinned to one core, and threads it creates inherit
  // that one-CPU mask. Widen it to every allowed CPU for the build sweep
  // (re-pinned at the end), or all build threads would share a single core.
  sys::set_thread_affinity(opt.cpus);
  const int main_cpu = opt.pin ? (opt.cpu >= 0 ? opt.cpu : sys::fastest_cpu()) : -1;

  // ---- 1. Parallel build: time per thread count, and identical models ------
  std::string line = "   build, FastRMI linear:  ";
  li::FastLinearRMI reference_model(opt.rmi_stage2);
  bool identical = true;
  char buf[96];
  for (const std::size_t t : sweep) {
    li::FastLinearRMI m(opt.rmi_stage2);
    const double ms = best_ms(3, [&] { m.build(keys, t); });
    if (t == 1) {
      reference_model.build(keys, 1);
    } else {
      identical = identical && same_model(reference_model, m);
    }
    std::snprintf(buf, sizeof buf, "%zuT %.1f ms   ", t, ms);
    line += buf;
  }
  std::printf("%s(models identical: %s)\n", line.c_str(), identical ? "yes" : "NO");

  li::NeuralStage1::Config nn_cfg;
  nn_cfg.hidden_size = opt.nn_hidden;
  li::FastNeuralRMIW8A16 w8_1(opt.rmi_stage2, nn_cfg), w8_n(opt.rmi_stage2, nn_cfg);
  const double w8_ms_1 = best_ms(1, [&] { w8_1.build(keys, 1); });
  const double w8_ms_n = best_ms(1, [&] { w8_n.build(keys, sweep.back()); });
  std::printf(
      "   build, FastRMI w8a16:   1T %.1f ms   %zuT %.1f ms   (models identical: %s; "
      "router SGD is serial)\n",
      w8_ms_1, sweep.back(), w8_ms_n, same_model(w8_1, w8_n) ? "yes" : "NO");
  if (main_cpu >= 0) sys::pin_current_thread(main_cpu);  // back to the timing core

  // ---- 2. Model file: size and save time ------------------------------------
  li::DeployedIndex::BuildConfig cfg;
  cfg.router = li::RouterKind::kNeuralW8A16;
  cfg.num_stage2 = opt.rmi_stage2;
  cfg.neural = nn_cfg;
  cfg.threads = sweep.back();
  const li::DeployedIndex deployed = li::DeployedIndex::build(keys, cfg);
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path();
  const std::string with_keys = (dir / (std::string("li_bench_") + dataset + ".lim")).string();
  const std::string model_only =
      (dir / (std::string("li_bench_") + dataset + "_model.lim")).string();
  li::SaveOptions no_keys;
  no_keys.include_keys = false;
  const double save_ms = best_ms(3, [&] { deployed.save(with_keys); });
  deployed.save(model_only, no_keys);
  std::printf("   model file (w8a16):     %.2f MB with keys, %.1f KB model-only;  save %.2f ms\n",
              static_cast<double>(fs::file_size(with_keys)) / (1 << 20),
              static_cast<double>(fs::file_size(model_only)) / 1024.0, save_ms);

  // ---- 3. Load: mmap vs read+copy, with and without CRC verification -------
  li::LoadOptions mmap_fast;
  mmap_fast.verify_checksums = false;
  li::LoadOptions mmap_verify;  // defaults: mmap + verify
  li::LoadOptions copy_verify;
  copy_verify.use_mmap = false;
  const double load_mmap = best_ms(5, [&] { (void)li::DeployedIndex::load(with_keys, mmap_fast); });
  const double load_mmap_crc =
      best_ms(5, [&] { (void)li::DeployedIndex::load(with_keys, mmap_verify); });
  const double load_copy_crc =
      best_ms(5, [&] { (void)li::DeployedIndex::load(with_keys, copy_verify); });
  std::printf(
      "   load:                   mmap %.3f ms | mmap + CRC-32C %.2f ms | read + copy + CRC %.2f ms"
      "   (CRC: %s)\n",
      load_mmap, load_mmap_crc, load_copy_crc, li::detail::crc32c_implementation());

  // ---- 4. Multithreaded lookup throughput on the loaded (mapped) model -----
  const li::DeployedIndex loaded = li::DeployedIndex::load(with_keys, mmap_fast);
  std::vector<li::Position> out(queries.size());
  loaded.lookup_batch(queries.data(), queries.size(), out.data(), 1);
  const bool correct = std::equal(out.begin(), out.end(), reference.begin());
  line = "   lookups/s (batched):    ";
  double one_thread = 0.0;
  for (const std::size_t t : sweep) {
    const double ms = best_ms(static_cast<int>(opt.repeats), [&] {
      loaded.lookup_batch(queries.data(), queries.size(), out.data(), t, opt.cpus);
    });
    const double mops = static_cast<double>(queries.size()) / (ms * 1e3);  // millions/s
    if (t == 1) one_thread = mops;
    std::snprintf(buf, sizeof buf, "%zuT %.0f M  ", t, mops);
    line += buf;
  }
  const double last = static_cast<double>(queries.size()) /
                      (best_ms(static_cast<int>(opt.repeats),
                               [&] {
                                 loaded.lookup_batch(queries.data(), queries.size(), out.data(),
                                                     sweep.back(), opt.cpus);
                               }) *
                       1e3);
  std::printf("%s(%.1fx on %zu threads; loaded model correct: %s)\n", line.c_str(),
              last / one_thread, sweep.back(), correct ? "yes" : "NO");

  fs::remove(with_keys);
  fs::remove(model_only);
}

// ---------------------------------------------------------------------------
// Runs every index on one dataset.
// ---------------------------------------------------------------------------
void run_dataset(const char* name, const std::vector<li::Key>& keys, const Options& opt,
                 sys::PerfCounterGroup* perf) {
  if (!opt.dataset.empty() && opt.dataset != name) return;

  // Hit-only queries with the same seed as the Java harness (seed + 1).
  const std::vector<li::Key> queries =
      li::data::sample_queries(keys, opt.num_queries, opt.seed + 1);

  // Ground truth from the simplest correct index: binary search.
  li::SortedArrayIndex oracle;
  oracle.build(keys);
  std::vector<li::Position> reference(queries.size());
  for (std::size_t i = 0; i < queries.size(); ++i) reference[i] = oracle.lookup(queries[i]);

  sys::ThreadUsage disturbance;
  const Run run{opt, keys, queries, reference, perf, &disturbance};

  std::printf("------------------------------------------------------------\n");
  std::printf(" Dataset: %-12s   actual key count: %zu\n", name, keys.size());
  std::printf("------------------------------------------------------------\n");
  std::printf(" %-48s | %12s | %14s | %12s\n", "Index", "Build (ms)", "Lookup (ns)", "Memory (KB)");
  std::printf(
      "------------------------------------------------------------"
      "--------------------------------------------\n");

  // One statically-typed run per index: each call is a separate template
  // instantiation with its own fully inlined hot loop.
  li::NeuralStage1::Config nn_cfg;
  nn_cfg.hidden_size = opt.nn_hidden;

  section("Phase 1: faithful port");
  li::SortedArrayIndex sorted;
  bench_one(sorted, run);
  li::BPlusTree btree(opt.btree_order);
  bench_one(btree, run);
  li::StdMapIndex map_index;
  bench_one(map_index, run);
  li::RecursiveModelIndex rmi(opt.rmi_stage2);
  bench_one(rmi, run);
  li::NeuralRMI nrmi(opt.rmi_stage2, nn_cfg);
  bench_one(nrmi, run);
  // Same linear RMI, but every lookup goes through a virtual call on IIndex.
  // The gap to the RMI row above is the cost of dynamic dispatch.
  const std::unique_ptr<li::IIndex> rmi_virtual =
      li::make_index<li::RecursiveModelIndex>(opt.rmi_stage2);
  bench_one(*rmi_virtual, rmi_virtual->name() + " [virtual]", run);

  section("Phase 2: memory layout + SIMD + quantisation");
  li::BranchlessSearchIndex branchless;
  bench_one(branchless, run);
  li::SPlusTree splus;
  bench_one(splus, run);
  if (run.selected(splus.name())) bench_batch(splus, splus.name(), run);
  li::FastLinearRMI fast_rmi(opt.rmi_stage2);
  bench_one(fast_rmi, run);
  if (run.selected(fast_rmi.name())) bench_batch(fast_rmi, fast_rmi.name(), run);
  li::FastNeuralRMI fast_nn(opt.rmi_stage2, nn_cfg);
  bench_one(fast_nn, run);
  li::FastNeuralRMIF32 fast_f32(opt.rmi_stage2, nn_cfg);
  bench_one(fast_f32, run);
  li::FastNeuralRMIW8A16 fast_w8(opt.rmi_stage2, nn_cfg);
  bench_one(fast_w8, run);
  if (run.selected(fast_w8.name())) bench_batch(fast_w8, fast_w8.name(), run);

  // ---- Phase 3: the same structures on 2 MB pages --------------------------
  // The keys are copied into a 2 MB-aligned, MADV_HUGEPAGE buffer. Indexes
  // that search the caller's keys (binary search, FastRMI) then work on
  // huge pages too; the S+tree puts its own node array in huge pages.
  section("Phase 3: 2 MB transparent huge pages + node-layout experiment");
  sys::PageVector<li::Key, 64> huge_keys{sys::PageAllocator<li::Key, 64>(sys::PageSize::kHuge)};
  huge_keys.assign(keys.begin(), keys.end());
  const Run huge_run{
      opt, li::KeyView(huge_keys.data(), huge_keys.size()), queries, reference, perf, &disturbance};
  const std::string tag = " [2M-page keys]";

  li::BranchlessSearchIndex branchless_huge;
  bench_one(branchless_huge, branchless_huge.name() + tag, huge_run);
  li::SPlusTree splus_huge(sys::PageSize::kHuge);
  bench_one(splus_huge, huge_run);
  if (huge_run.selected(splus_huge.name())) bench_batch(splus_huge, splus_huge.name(), huge_run);
  li::FastLinearRMI fast_rmi_huge(opt.rmi_stage2);
  bench_one(fast_rmi_huge, fast_rmi_huge.name() + tag, huge_run);
  if (huge_run.selected(fast_rmi_huge.name() + tag)) {
    bench_batch(fast_rmi_huge, fast_rmi_huge.name() + tag, huge_run);
  }
  // The std::map vs java.util.TreeMap experiment: same red-black tree, with
  // nodes placed differently in memory.
  li::StdMapIndex map_tree_order(li::MapLayout::kTreeOrderCopy);  // malloc, tree order
  bench_one(map_tree_order, run);
  li::ArenaMapIndex map_arena;  // bump arena, key order
  bench_one(map_arena, run);
  li::ArenaMapIndex map_arena_tree(li::MapLayout::kTreeOrderCopy);  // bump arena, tree order
  bench_one(map_arena_tree, run);

  // ---- Diagnostics ----------------------------------------------------------
  std::printf("\n");
  const auto stats = [&](const char* label, const auto& index) {
    if (run.selected(index.name())) {
      std::printf("   %-32s %s\n", label, index.error_stats().to_string().c_str());
    }
  };
  stats("bound stats  RMI (P1)", rmi);
  stats("             NeuralRMI (P1)", nrmi);
  stats("             FastRMI", fast_rmi);
  stats("             FastNeural f64", fast_nn);
  stats("             FastNeural f32", fast_f32);
  stats("             FastNeural w8a16", fast_w8);
  std::printf("   huge pages   keys:                %s\n",
              thp_report(huge_keys.data(), huge_keys.size() * sizeof(li::Key)).c_str());
  if (splus_huge.height() > 0) {
    std::printf("                S+tree nodes:        %s\n",
                thp_report(splus_huge.data(), splus_huge.memory_bytes()).c_str());
  }
  if (opt.only.empty() || glob_match(opt.only.c_str(), "deployment")) {
    run_deployment(name, keys, queries, reference, opt);
  }
  if (!perf) {
    std::printf(
        "   kernel usage during all timed passes: %ld minor / %ld major page faults, "
        "%ld involuntary / %ld voluntary context switches\n",
        disturbance.minor_faults, disturbance.major_faults, disturbance.involuntary_switches,
        disturbance.voluntary_switches);
  }
  std::printf("\n");
}

// Parses a positive integer flag value; exits with a message on bad input.
std::size_t parse_count(const char* flag, const char* text) {
  char* end = nullptr;
  const unsigned long long v = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0' || v == 0) {
    std::fprintf(stderr, "Bad value for %s: '%s' (expected a positive integer)\n", flag, text);
    std::exit(2);
  }
  return static_cast<std::size_t>(v);
}

void print_usage(const char* argv0) {
  std::printf(
      "Usage: %s [options]\n"
      "  --n KEYS         keys per dataset                  (default 5000000)\n"
      "  --queries Q      timed lookups per index           (default 2000000)\n"
      "  --warmup W       untimed warm-up lookups           (default 1000000)\n"
      "  --repeats R      timed passes; best reported       (default 3)\n"
      "  --cpu N          pin to CPU N                      (default: fastest core)\n"
      "  --no-pin         do not pin the benchmark thread\n"
      "  --no-counters    do not read hardware counters\n"
      "  --only PATTERN   run only rows whose label matches PATTERN ('*' = wildcard)\n"
      "  --dataset NAME   run only sequential | uniform | lognormal\n"
      "  --threads N      max threads for the Phase-4 sweep (default: all allowed CPUs)\n",
      argv0);
}

Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    const bool has_value = i + 1 < argc;
    if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
      print_usage(argv[0]);
      std::exit(0);
    } else if (std::strcmp(a, "--n") == 0 && has_value) {
      opt.num_keys = parse_count(a, argv[++i]);
    } else if (std::strcmp(a, "--queries") == 0 && has_value) {
      opt.num_queries = parse_count(a, argv[++i]);
    } else if (std::strcmp(a, "--warmup") == 0 && has_value) {
      opt.warmup = parse_count(a, argv[++i]);
    } else if (std::strcmp(a, "--repeats") == 0 && has_value) {
      opt.repeats = parse_count(a, argv[++i]);
    } else if (std::strcmp(a, "--cpu") == 0 && has_value) {
      opt.cpu = std::atoi(argv[++i]);
    } else if (std::strcmp(a, "--no-pin") == 0) {
      opt.pin = false;
    } else if (std::strcmp(a, "--no-counters") == 0) {
      opt.counters = false;
    } else if (std::strcmp(a, "--only") == 0 && has_value) {
      opt.only = argv[++i];
    } else if (std::strcmp(a, "--dataset") == 0 && has_value) {
      opt.dataset = argv[++i];
    } else if (std::strcmp(a, "--threads") == 0 && has_value) {
      opt.max_threads = parse_count(a, argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", a);
      print_usage(argv[0]);
      std::exit(2);
    }
  }
  return opt;
}

// Compiler identification for the report header.
const char* compiler_string() {
#if defined(__clang__)
  return "Clang " __clang_version__;
#elif defined(__GNUC__)
  return "GCC " __VERSION__;
#elif defined(_MSC_VER)
  return "MSVC";
#else
  return "unknown";
#endif
}

}  // namespace

// The whole program, called from main() inside a try block.
int run(int argc, char** argv) {
  Options opt = parse_args(argc, argv);
  // Remember every CPU we may use BEFORE pinning the main thread: worker
  // threads of the Phase-4 sweep are spread over these.
  opt.cpus = sys::allowed_cpus();

#ifndef LEARNEDINDEX_BUILD_TYPE
#define LEARNEDINDEX_BUILD_TYPE "unknown"
#endif
#ifndef LEARNEDINDEX_SYSTEM_PROCESSOR
#define LEARNEDINDEX_SYSTEM_PROCESSOR "unknown"
#endif

  // ---- Step 1: pin to one core before anything is allocated or timed ---------
  std::string pin_status = "not pinned (--no-pin)";
  if (opt.pin) {
    const int cpu = opt.cpu >= 0 ? opt.cpu : sys::fastest_cpu();
    std::string err;
    if (sys::pin_current_thread(cpu, &err)) {
      const long khz = sys::cpu_max_freq_khz(cpu);
      pin_status = "CPU " + std::to_string(cpu) +
                   (khz > 0 ? " (max " + std::to_string(khz / 1000) + " MHz)" : " (cpufreq n/a)") +
                   (opt.cpu >= 0 ? "" : ", auto-selected fastest core");
    } else {
      pin_status = "pinning failed: " + err;
    }
  }

  // ---- Step 2: hardware counters, if the kernel allows them ----------------
  std::unique_ptr<sys::PerfCounterGroup> perf;
  std::string perf_status = "off (--no-counters)";
  if (opt.counters) {
    perf = std::make_unique<sys::PerfCounterGroup>();
    if (perf->available()) {
      perf_status = "on (" + std::to_string(perf->events().size()) + " events" +
                    (perf->error().empty() ? "" : "; some unavailable: " + perf->error()) + ")";
    } else {
      perf_status = "unavailable: " + perf->error() + " -> reporting getrusage instead";
      perf.reset();
    }
  }

  std::printf("\n============================================================\n");
  std::printf(" LearnedIndex benchmark (C++)\n");
  std::printf("   compiler / build:    %s / %s\n", compiler_string(), LEARNEDINDEX_BUILD_TYPE);
  std::printf("   target processor:    %s\n", LEARNEDINDEX_SYSTEM_PROCESSOR);
  std::printf("   SIMD kernels:        %s\n", li::simd::isa_name());
  std::printf("   pinned to:           %s\n", pin_status.c_str());
  std::printf("   hardware counters:   %s\n", perf_status.c_str());
  std::printf("   transparent hugepg:  %s\n", sys::transparent_hugepage_mode().c_str());
  std::printf("   keys per dataset:    %zu\n", opt.num_keys);
  std::printf("   queries per measure: %zu\n", opt.num_queries);
  std::printf("   warmup lookups:      %zu\n", opt.warmup);
  std::printf("   timed passes:        %zu (best reported)\n", opt.repeats);
  std::printf("   RMI stage-2 models:  %zu\n", opt.rmi_stage2);
  std::printf("   NN hidden size:      %zu\n", opt.nn_hidden);
  std::printf("   B+tree order:        %zu\n", opt.btree_order);
  if (!opt.only.empty()) std::printf("   rows filter:         \"%s\"\n", opt.only.c_str());
  std::printf("============================================================\n\n");

  // ---- Step 3: the three datasets (same parameters and seeds as Java) ------
  const auto want = [&](const char* name) { return opt.dataset.empty() || opt.dataset == name; };
  if (want("sequential"))
    run_dataset("sequential", li::data::sequential(opt.num_keys, 1'000'000), opt, perf.get());
  if (want("uniform")) {
    run_dataset("uniform", li::data::uniform(opt.num_keys, 0, 1'000'000'000'000LL, opt.seed), opt,
                perf.get());
  }
  if (want("lognormal"))
    run_dataset("lognormal", li::data::lognormal(opt.num_keys, 14.0, 2.0, opt.seed), opt,
                perf.get());
  return 0;
}

int main(int argc, char** argv) {
  // Report any exception instead of letting it escape main() (which would
  // call std::terminate with no message).
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "li_bench: error: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "li_bench: unknown error\n");
  }
  return 1;
}
