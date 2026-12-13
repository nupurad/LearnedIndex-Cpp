// =============================================================================
// benchmark.cpp — the li_bench program.
//
// For each synthetic dataset (sequential, uniform, lognormal) it:
//   1. generates the keys and a stream of hit-only queries,
//   2. builds every index and times the build,
//   3. checks every index's answers against binary search (any mismatch is
//      reported and flags that index's timing as unreliable),
//   4. warms caches and branch predictors, then times a pass over all queries
//      and reports nanoseconds per lookup,
//   5. reports the exact memory each index owns.
//
// The timing loop is a function template instantiated once per index type,
// so lookup() is a direct, inlinable call. One extra row runs the linear RMI
// through the virtual IIndex interface, to measure the cost of dynamic
// dispatch.
//
// Rows are grouped by phase. Phase 1 holds the faithful Java port. Phase 2
// holds the memory-layout / SIMD / quantisation work. Indexes that offer
// lookup_batch() get an extra "[batch]" row: the same queries answered 16 at
// a time with software prefetching (a throughput measurement).
// =============================================================================
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "learnedindex/learnedindex.h"

namespace li = learnedindex;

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
// The measurement for one index. Templated on the concrete index type, so
// `index.lookup()` below is a direct call the optimiser can inline.
// The index is constructed by the caller and survives this call, so the
// caller can read error statistics from it afterwards without rebuilding.
// ---------------------------------------------------------------------------
template <class Index>
void bench_one(Index& index, const std::string& label, li::KeyView keys,
               const std::vector<li::Key>& queries, const std::vector<li::Position>& reference,
               const Options& opt) {
  const std::size_t q = queries.size();

  // Step 1: build, timed.
  const auto build_start = Clock::now();
  index.build(keys);
  const double build_ms = elapsed_ns(build_start) / 1e6;

  // Step 2: correctness. Every answer must match plain binary search.
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < q; ++i) {
    const li::Position got = index.lookup(queries[i]);
    if (got != reference[i]) {
      if (mismatches < 5) {
        std::fprintf(stderr, "  !! mismatch in %s at query[%zu]=%lld : got %d, expected %d\n",
                     label.c_str(), i, static_cast<long long>(queries[i]), got, reference[i]);
      }
      ++mismatches;
    }
  }
  if (mismatches > 0) {
    std::fprintf(stderr, "  !! %s had %zu total mismatches - TIMING BELOW IS UNRELIABLE\n",
                 label.c_str(), mismatches);
  }

  // Step 3: warm-up, so the timed pass sees warm caches, a trained branch
  // predictor, and populated TLB entries.
  std::int64_t sink = 0;
  for (std::size_t i = 0; i < opt.warmup; ++i) sink ^= index.lookup(queries[i % q]);

  // Step 4: the timed passes. Results are XOR-folded into `sink`, so no
  // lookup can be removed as dead code. The fastest of `repeats` passes is
  // reported: the minimum is the least disturbed by other activity on the
  // machine (interrupts, frequency changes, noisy neighbours in a VM).
  double ns_per_lookup = 0.0;
  for (std::size_t rep = 0; rep < opt.repeats; ++rep) {
    const auto lookup_start = Clock::now();
    for (std::size_t i = 0; i < q; ++i) sink ^= index.lookup(queries[i]);
    const double ns = elapsed_ns(lookup_start) / static_cast<double>(q);
    ns_per_lookup = (rep == 0) ? ns : std::min(ns_per_lookup, ns);
  }
  do_not_optimize(sink);

  // Step 5: report one table row.
  const double mem_kb = static_cast<double>(index.memory_bytes()) / 1024.0;
  std::printf(" %-48s | %12.2f | %14.2f | %12.1f\n", label.c_str(), build_ms, ns_per_lookup,
              mem_kb);
}

// Overload without a separate label: use the index's own name.
template <class Index>
void bench_one(Index& index, li::KeyView keys, const std::vector<li::Key>& queries,
               const std::vector<li::Position>& reference, const Options& opt) {
  bench_one(index, index.name(), keys, queries, reference, opt);
}

// ---------------------------------------------------------------------------
// Batched variant: the index is already built (by bench_one). Queries are
// answered through lookup_batch() in chunks, so the "ns per lookup" here is
// amortised throughput, not single-query latency.
// ---------------------------------------------------------------------------
template <class Index>
void bench_batch(const Index& index, li::KeyView /*keys*/, const std::vector<li::Key>& queries,
                 const std::vector<li::Position>& reference, const Options& opt) {
  const std::size_t q = queries.size();
  const std::string label = index.name() + " [batch]";
  std::vector<li::Position> out(q);

  // Step 1: correctness of the batched path.
  index.lookup_batch(queries.data(), q, out.data());
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < q; ++i) mismatches += static_cast<std::size_t>(out[i] != reference[i]);
  if (mismatches > 0) {
    std::fprintf(stderr, "  !! %s had %zu mismatches - TIMING BELOW IS UNRELIABLE\n",
                 label.c_str(), mismatches);
  }

  // Step 2: warm-up (one partial pass), then the timed passes (best kept).
  const std::size_t warm = std::min(opt.warmup, q);
  index.lookup_batch(queries.data(), warm, out.data());
  double ns_per_lookup = 0.0;
  for (std::size_t rep = 0; rep < opt.repeats; ++rep) {
    const auto start = Clock::now();
    index.lookup_batch(queries.data(), q, out.data());
    const double ns = elapsed_ns(start) / static_cast<double>(q);
    ns_per_lookup = (rep == 0) ? ns : std::min(ns_per_lookup, ns);
  }
  do_not_optimize(out.data());
  do_not_optimize(out[q / 2]);

  const double mem_kb = static_cast<double>(index.memory_bytes()) / 1024.0;
  std::printf(" %-48s | %12s | %14.2f | %12.1f\n", label.c_str(), "-", ns_per_lookup, mem_kb);
}

// Prints a group heading inside a dataset table.
void section(const char* title) { std::printf(" -- %s\n", title); }

// ---------------------------------------------------------------------------
// Runs every index on one dataset.
// ---------------------------------------------------------------------------
void run_dataset(const char* name, const std::vector<li::Key>& keys, const Options& opt) {
  // Hit-only queries with the same seed as the Java harness (seed + 1).
  const std::vector<li::Key> queries = li::data::sample_queries(keys, opt.num_queries, opt.seed + 1);

  // Ground truth from the simplest correct index: binary search.
  li::SortedArrayIndex oracle;
  oracle.build(keys);
  std::vector<li::Position> reference(queries.size());
  for (std::size_t i = 0; i < queries.size(); ++i) reference[i] = oracle.lookup(queries[i]);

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
  bench_one(sorted, keys, queries, reference, opt);

  li::BPlusTree btree(opt.btree_order);
  bench_one(btree, keys, queries, reference, opt);

  li::StdMapIndex map_index;
  bench_one(map_index, keys, queries, reference, opt);

  li::RecursiveModelIndex rmi(opt.rmi_stage2);
  bench_one(rmi, keys, queries, reference, opt);

  li::NeuralRMI nrmi(opt.rmi_stage2, nn_cfg);
  bench_one(nrmi, keys, queries, reference, opt);

  // Same linear RMI, but every lookup goes through a virtual call on IIndex.
  // The gap to the RMI row above is the cost of dynamic dispatch.
  const std::unique_ptr<li::IIndex> rmi_virtual =
      li::make_index<li::RecursiveModelIndex>(opt.rmi_stage2);
  bench_one(*rmi_virtual, rmi_virtual->name() + " [virtual]", keys, queries, reference, opt);

  section("Phase 2: memory layout + SIMD + quantisation");
  li::BranchlessSearchIndex branchless;
  bench_one(branchless, keys, queries, reference, opt);

  li::SPlusTree splus;
  bench_one(splus, keys, queries, reference, opt);
  bench_batch(splus, keys, queries, reference, opt);

  li::FastLinearRMI fast_rmi(opt.rmi_stage2);
  bench_one(fast_rmi, keys, queries, reference, opt);
  bench_batch(fast_rmi, keys, queries, reference, opt);

  li::FastNeuralRMI fast_nn(opt.rmi_stage2, nn_cfg);
  bench_one(fast_nn, keys, queries, reference, opt);

  li::FastNeuralRMIF32 fast_f32(opt.rmi_stage2, nn_cfg);
  bench_one(fast_f32, keys, queries, reference, opt);

  li::FastNeuralRMIW8A16 fast_w8(opt.rmi_stage2, nn_cfg);
  bench_one(fast_w8, keys, queries, reference, opt);
  bench_batch(fast_w8, keys, queries, reference, opt);

  // Error-bound statistics, read from the indexes already built above.
  std::printf("\n");
  std::printf("   bound stats  RMI (P1)          %s\n", rmi.error_stats().to_string().c_str());
  std::printf("                NeuralRMI (P1)    %s\n", nrmi.error_stats().to_string().c_str());
  std::printf("                FastRMI           %s\n", fast_rmi.error_stats().to_string().c_str());
  std::printf("                FastNeural f64    %s\n", fast_nn.error_stats().to_string().c_str());
  std::printf("                FastNeural f32    %s\n", fast_f32.error_stats().to_string().c_str());
  std::printf("                FastNeural w8a16  %s\n", fast_w8.error_stats().to_string().c_str());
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
      "Usage: %s [--n KEYS] [--queries Q] [--warmup W] [--repeats R]\n"
      "  --n        keys per dataset            (default 5000000)\n"
      "  --queries  timed lookups per index     (default 2000000)\n"
      "  --warmup   untimed warm-up lookups     (default 1000000)\n"
      "  --repeats  timed passes; best reported (default 3)\n",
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

  std::printf("\n============================================================\n");
  std::printf(" LearnedIndex benchmark (C++)\n");
  std::printf("   compiler / build:    %s / %s\n", compiler_string(), LEARNEDINDEX_BUILD_TYPE);
  std::printf("   target processor:    %s\n", LEARNEDINDEX_SYSTEM_PROCESSOR);
  std::printf("   SIMD kernels:        %s\n", li::simd::isa_name());
  std::printf("   keys per dataset:    %zu\n", opt.num_keys);
  std::printf("   queries per measure: %zu\n", opt.num_queries);
  std::printf("   warmup lookups:      %zu\n", opt.warmup);
  std::printf("   timed passes:        %zu (best reported)\n", opt.repeats);
  std::printf("   RMI stage-2 models:  %zu\n", opt.rmi_stage2);
  std::printf("   NN hidden size:      %zu\n", opt.nn_hidden);
  std::printf("   B+tree order:        %zu\n", opt.btree_order);
  std::printf("============================================================\n\n");

  // The three datasets, with the same parameters and seeds as the Java code.
  run_dataset("sequential", li::data::sequential(opt.num_keys, 1'000'000), opt);
  run_dataset("uniform", li::data::uniform(opt.num_keys, 0, 1'000'000'000'000LL, opt.seed), opt);
  run_dataset("lognormal", li::data::lognormal(opt.num_keys, 14.0, 2.0, opt.seed), opt);
  return 0;
}
