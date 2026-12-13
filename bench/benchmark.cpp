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
//            the std::map node-layout experiment.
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
#include <memory>
#include <string>
#include <vector>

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
  li::KeyView keys;                         // the keys indexes are built on
  const std::vector<li::Key>& queries;      // hit-only query stream
  const std::vector<li::Position>& reference;  // correct answers (binary search)
  sys::PerfCounterGroup* perf;              // null when counters are off/unavailable
  sys::ThreadUsage* disturbance;            // accumulated usage during timed passes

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
  for (std::size_t i = 0; i < q; ++i) mismatches += static_cast<std::size_t>(out[i] != run.reference[i]);
  if (mismatches > 0) {
    std::fprintf(stderr, "  !! %s had %zu mismatches - TIMING BELOW IS UNRELIABLE\n",
                 label.c_str(), mismatches);
  }

  // Step 2: warm-up (one partial pass), then the timed passes.
  index.lookup_batch(run.queries.data(), std::min(run.opt.warmup, q), out.data());
  const double ns = measure(run, [&] { timed_batch_pass(index, run.queries.data(), q, out.data()); });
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
// Runs every index on one dataset.
// ---------------------------------------------------------------------------
void run_dataset(const char* name, const std::vector<li::Key>& keys, const Options& opt,
                 sys::PerfCounterGroup* perf) {
  if (!opt.dataset.empty() && opt.dataset != name) return;

  // Hit-only queries with the same seed as the Java harness (seed + 1).
  const std::vector<li::Key> queries = li::data::sample_queries(keys, opt.num_queries, opt.seed + 1);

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
  std::printf(" %-48s | %12s | %14s | %12s\n", "Index", "Build (ms)", "Lookup (ns)",
              "Memory (KB)");
  std::printf("------------------------------------------------------------"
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
  const std::unique_ptr<li::IIndex> rmi_virtual = li::make_index<li::RecursiveModelIndex>(opt.rmi_stage2);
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
  const Run huge_run{opt, li::KeyView(huge_keys.data(), huge_keys.size()), queries, reference,
                     perf, &disturbance};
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
  li::ArenaMapIndex map_arena;                                     // bump arena, key order
  bench_one(map_arena, run);
  li::ArenaMapIndex map_arena_tree(li::MapLayout::kTreeOrderCopy); // bump arena, tree order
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
  if (!perf) {
    std::printf("   kernel usage during all timed passes: %ld minor / %ld major page faults, "
                "%ld involuntary / %ld voluntary context switches\n",
                disturbance.minor_faults, disturbance.major_faults,
                disturbance.involuntary_switches, disturbance.voluntary_switches);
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
      "  --dataset NAME   run only sequential | uniform | lognormal\n",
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

int main(int argc, char** argv) {
  const Options opt = parse_args(argc, argv);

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
  if (want("sequential")) run_dataset("sequential", li::data::sequential(opt.num_keys, 1'000'000), opt, perf.get());
  if (want("uniform")) {
    run_dataset("uniform", li::data::uniform(opt.num_keys, 0, 1'000'000'000'000LL, opt.seed), opt, perf.get());
  }
  if (want("lognormal")) run_dataset("lognormal", li::data::lognormal(opt.num_keys, 14.0, 2.0, opt.seed), opt, perf.get());
  return 0;
}
