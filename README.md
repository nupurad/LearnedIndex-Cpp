# LearnedIndex

[![CI](https://github.com/nupurad/LearnedIndex-Cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/nupurad/LearnedIndex-Cpp/actions/workflows/ci.yml)

A C++17 implementation of the **Recursive Model Index (RMI)** from
Kraska et al., *"The Case for Learned Index Structures"* (SIGMOD 2018),
benchmarked against traditional and hardware-tuned indexes on synthetic
key distributions. It builds with CMake and is developed and
measured on Linux (AArch64 and x86-64).

The thesis: a B-tree is just a function `key -> position`, and you can
train a model to compute it. On read-only sorted integer keys, a two-stage
RMI answers lookups several times faster than a classic B+tree, using a
fraction of the memory. Against a cache-aware, SIMD-searched tree the
picture is more nuanced. The RMI wins when its model fits the key
distribution and loses when it does not, and this project measures both
cases.

The project started in Java. **Phase 1** is a C++ port, verified to
reproduce the Java results **bit for bit**: same datasets, same trained
models, same error bounds (see [Verification](#verification)). **Phase 2**
reworks memory layout and search for the hardware. It adds a pointer-free
cache-aligned S+tree, a cache-tuned RMI with batched, prefetching lookups,
ARM NEON / x86 AVX2 kernels, and float32 and int8 (W8A16) quantised neural
routers. **Phase 3** adds the Linux systems layer:
- hardware counters through `perf_event_open`;
- CPU pinning to the fastest core;
- 2 MB transparent huge pages;
- sanitizer presets;
- a callgrind tool for simulated per-lookup cache misses.

It also answers a question Phase 1 left open: why `std::map` was slower
than Java's `TreeMap`. **Phase 4** makes the index deployable like an
on-device ML model:
- a versioned, checksummed binary model file, loaded zero-copy with
  `mmap`;
- a stable C API in a shared library that exports only `li_*` symbols;
- multithreaded lookups;
- a parallel training build that is bit-identical to the serial one.

**Phase 5** adds the platform and CI work:
- an Android arm64-v8a cross-compile preset;
- GitHub Actions CI on Linux x86-64 and arm64, macOS and Android;
- enforced clang-format and clang-tidy;
- release packages on every tag.

Every earlier structure is kept as a baseline, so each optimisation has a
measured before/after.

## What's in here

| Path | Role |
| --- | --- |
| `include/learnedindex/rmi.h`, `src/rmi.cpp` | The main contribution. `RecursiveModelIndexT<Stage1>` is one template for both variants: `RecursiveModelIndex` (linear router) and `NeuralRMI` (neural router). |
| `include/learnedindex/two_layer_neural_net.h`, `src/two_layer_neural_net.cpp` | From-scratch 2-layer MLP (1 ReLU hidden layer), mini-batch SGD with hand-written backprop and He init. No dependencies. |
| `include/learnedindex/linear_regression.h`, `src/linear_regression.cpp` | Closed-form least squares, mean-centred for stability with large int64 keys. |
| `include/learnedindex/btree_index.h`, `src/btree_index.cpp` | Bulk-loaded, read-only B+tree. |
| `include/learnedindex/sorted_array_index.h` | `std::lower_bound` baseline. |
| `include/learnedindex/std_map_index.h` | `std::map` (red-black tree) baseline, with a counting allocator for exact memory. |
| `include/learnedindex/index.h` | Static index "concept" (`is_index_v`) and the virtual `IIndex` interface + `IndexAdapter`. |
| `include/learnedindex/splus_tree.h`, `src/splus_tree.cpp` | **Phase 2.** Pointer-free static B+tree: one 128-byte-aligned array, 16-key nodes, NEON/AVX2 node search, batched lookups. |
| `include/learnedindex/fast_rmi.h`, `src/fast_rmi.cpp` | **Phase 2.** `FastRMI<Stage1>`: cache-line-aligned stage-2 records, exact error bounds, branchless last-mile search, software-pipelined `lookup_batch`. |
| `include/learnedindex/quantized_router.h`, `src/quantized_router.cpp` | **Phase 2.** Post-training-quantised neural routers: float32 (SIMD) and W8A16 integer (int8 weights, int16 activations, int32 accumulators). |
| `include/learnedindex/branchless_search_index.h` | **Phase 2.** Branchless, prefetching binary search over the plain array. |
| `include/learnedindex/detail/simd.h` | **Phase 2.** NEON / AVX2 / scalar kernels, each bit-identical to its scalar reference. |
| `include/learnedindex/detail/platform.h`, `detail/search.h` | **Phase 2.** Aligned allocator, prefetch helper, branchless `lower_bound`. |
| `include/learnedindex/sys/perf_counters.h`, `src/sys/perf_counters.cpp` | **Phase 3.** `perf_event_open` counter group: cycles, instructions, branch, L1D, LLC and dTLB misses. Multiplex-scaled, with readable errors when the kernel refuses. |
| `include/learnedindex/sys/cpu.h`, `src/sys/cpu.cpp` | **Phase 3.** Affinity, fastest-core detection (cpufreq), pinning, `getrusage` per-thread usage. |
| `include/learnedindex/sys/huge_pages.h`, `src/sys/huge_pages.cpp` | **Phase 3.** 2 MB-aligned `mmap` + `MADV_HUGEPAGE` allocator, and `/proc/self/smaps` check of what the kernel granted. |
| `include/learnedindex/arena_map_index.h` | **Phase 3.** `std::pmr::map` in a bump arena (no malloc headers), for the std::map / TreeMap investigation. |
| `include/learnedindex/deployed_index.h`, `src/deployed_index.cpp` | **Phase 4.** Runtime-typed FastRMI (`std::variant` of the four routers): build, `save()`, zero-copy `load()`. |
| `include/learnedindex/model_file.h` | **Phase 4.** The `.lim` model-file format (byte-level layout documented in the header), save/load options. |
| `include/learnedindex/c_api.h`, `src/c_api.cpp` | **Phase 4.** Stable C API: opaque handles, status codes, thread-local error messages, versioned structs. Built as `liblearnedindex_c.so`. |
| `include/learnedindex/parallel.h` | **Phase 4.** `parallel_for` / `parallel_lookup` on `std::thread`, with optional pinning and exception propagation. |
| `include/learnedindex/sys/mapped_file.h`, `detail/crc32c.h`, `detail/byte_io.h`, `errors.h` | **Phase 4.** `mmap` wrapper, CRC-32C (hardware or slicing-by-8), bounds-checked readers, typed file errors. |
| `examples/c_api_example.c` | **Phase 4.** End-to-end use of the C API from plain C11 (also a CTest test). |
| `cmake/learnedindex_c.map`, `cmake/CheckExports.cmake` | **Phase 4.** Linker version script, and a test that only `li_*` symbols are exported. |
| `.github/workflows/ci.yml`, `release.yml` | **Phase 5.** CI matrix (format, tidy, Linux x86-64/arm64 GCC/Clang/scalar/AVX2, macOS, ASan/TSan, Android) and release packaging on tags. |
| `.clang-format`, `.clang-tidy`, `tools/check_format.sh`, `tools/run_clang_tidy.sh` | **Phase 5.** Enforced code style (clang-format 18.1.8, pinned) and a curated static-analysis policy (LLVM 18). |
| `tools/android_run.sh` | **Phase 5.** Pushes the Android build to a phone over `adb` and runs the tests and benchmark. |
| `tests/package_consumer/` | **Phase 5.** A separate CMake project that builds against the *installed* package (C and C++). |
| `tools/callgrind_lookup.sh` | **Phase 3.** Simulated per-lookup cache/branch misses where hardware counters are unavailable. |
| `tools/treemap_experiment/TreeMapLayout.java` | **Phase 3.** Java-side harness for the TreeMap experiment (not part of the library). |
| `include/learnedindex/java_random.h`, `src/java_random.cpp` | Bit-exact port of `java.util.Random`. |
| `include/learnedindex/detail/fdlibm.h`, `src/fdlibm.cpp` | Port of fdlibm `log`/`exp` (Java's `StrictMath`), needed for exact gaussians. |
| `include/learnedindex/data_generator.h`, `src/data_generator.cpp` | Synthetic keys: sequential, uniform, lognormal; query streams. |
| `bench/benchmark.cpp` | `li_bench`: build/lookup/memory benchmark with cross-checking. |
| `tests/` | GoogleTest suite + C example + export check (176 tests), run through CTest. |

## Architecture: how the RMI works

A lookup runs in three steps:

1. **Stage 1: router.** A single model (linear regression in
   `RecursiveModelIndex`, a 2-layer neural net in `NeuralRMI`) predicts a
   rough position for the key. That prediction is used only to pick a
   stage-2 model:
   `m = floor(stage1(key) * num_stage2 / n)`.
2. **Stage 2: leaf model.** Linear model `m` predicts a precise position.
   Each stage-2 model was trained only on the keys routed to it, so it
   specialises in a narrow slice of the distribution.
3. **Bounded local search.** During training, every stage-2 model records
   its worst signed prediction error. A lookup binary-searches only
   `[pred + min_error, pred + max_error]`, which is guaranteed to contain
   every key from the training set.

The neural router exists for the same reason as in the paper: one straight
line cannot follow a curved CDF (lognormal), so a linear router leaves many
buckets empty and overloads a few. The network can bend, filling more
buckets and shrinking the error windows.

## C++ design notes

- **Static dispatch in the hot path.** Each index is a concrete class with
  `build / lookup / name / memory_bytes`. The benchmark loop is a function
  template, so `lookup()` is a direct call the compiler can inline. Virtual
  dispatch is still available (`IIndex` + `IndexAdapter<T>`) for run-time
  selection, and the benchmark measures its cost as a separate row.
- **Policy-based RMI.** Java had two almost identical RMI classes. Here a
  single class template takes the stage-1 model as a policy
  (`LinearStage1`, `NeuralStage1`). The heavy `build()` is compiled once
  in `src/rmi.cpp` (explicit instantiation + `extern template`), while
  `lookup()` stays inline in the header.
- **Non-owning key storage.** Indexes hold a `KeyView` (a C++17 stand-in
  for `std::span<const int64_t>`) into the caller's sorted array instead of
  copying it. The keys are the data; the index is only a structure over them.
- **Packed stage-2 records.** Everything a lookup needs from a leaf model
  (slope, intercept, min/max error) sits in one 24-byte `Stage2Model`, so a
  lookup touches one record. Cold data (error statistics) is computed at
  build time and stored separately.
- **Allocation-light training.** Keys are bucketed with a stable counting
  sort into two flat CSR-style arrays: 2 allocations instead of Java's
  20,000 per-bucket arrays.
- **Measured memory.** Every `memory_bytes()` comes from `sizeof` and
  container capacities, and `std::map` uses a counting allocator. The Java
  version could only estimate JVM object overheads.
- **Reproducible floating point.** The library is built with
  `-ffp-contract=off`. AArch64 compilers otherwise fuse `a*b+c` into FMA
  instructions, which round differently and would make trained models
  differ between ARM and x86 builds.
- **Strict build.** `-Wall -Wextra -Wpedantic -Wconversion
  -Wsign-conversion -Wold-style-cast ...` (clean), ISO C++17 with no GNU
  extensions, and an installable, exported CMake package
  (`find_package(LearnedIndex)` -> `LearnedIndex::learnedindex`).

## Build and run

Requires CMake >= 3.21 and a C++17 compiler (GCC >= 9 or Clang >= 10).
GoogleTest is used from the system if available, otherwise downloaded
(pinned version and checksum).

```bash
# Configure + build an optimised build (all benchmark numbers use this)
cmake --preset release
cmake --build --preset release -j

# Run the tests
ctest --preset release

# Run the benchmark (default 5M keys per dataset)
./build/release/li_bench
./build/release/li_bench --n 1000000 --queries 2000000 --repeats 3
```

Other presets: `debug`, `relwithdebinfo` (for profiling),
`release-scalar` (SIMD disabled, the A/B baseline for the NEON/AVX2
kernels) and `release-avx2` (x86-64 only). SIMD is selected at compile
time. NEON is always on for AArch64, since it is part of the ARMv8-A
baseline (Android arm64-v8a included). On x86-64, AVX2 is opt-in with
`-DLEARNEDINDEX_ENABLE_AVX2=ON`, and `-DLEARNEDINDEX_FORCE_SCALAR=ON`
disables intrinsics everywhere. Sanitizer presets: `debug-asan`
(AddressSanitizer + UBSan, `-Werror`) and `debug-tsan` (ThreadSanitizer,
for the multithreaded code planned in Phase 4). Use them as
`cmake --preset debug-asan && cmake --build --preset debug-asan -j &&
ctest --preset debug-asan`. Without presets:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

Using the C API (`liblearnedindex_c`, built by default):

```c
#include "learnedindex/c_api.h"

li_build_config cfg;
li_build_config_init(&cfg);                     /* versioned struct: always init */
cfg.router = LI_ROUTER_NEURAL_W8A16;
cfg.threads = 4;

li_index* idx = NULL;
if (li_index_build(keys, n, &cfg, &idx) != LI_OK) {
  fprintf(stderr, "%s\n", li_last_error());   /* per-thread error message */
}
li_index_save(idx, "keys.lim", 1);              /* self-contained model file */
li_index_free(idx);

li_index_load("keys.lim", NULL, &idx);           /* mmap: O(1), zero-copy */
li_index_lookup_batch(idx, queries, q, positions, 4);
```

See `examples/c_api_example.c` for a complete program. With CMake:
`find_package(LearnedIndex)` then link `LearnedIndex::learnedindex_c` (C)
or `LearnedIndex::learnedindex` (C++, static).

`li_bench` options added in Phase 3:

```bash
li_bench --cpu 7            # pin to CPU 7 (default: fastest core, auto-detected)
li_bench --no-pin           # let the scheduler move the thread
li_bench --no-counters      # skip perf_event_open
li_bench --dataset uniform --only 'S+Tree*'   # one dataset, rows matching a glob
li_bench --only deployment --threads 4         # Phase-4 deployment section only

# Simulated cache/branch misses per lookup (needs valgrind; ~1 min per row)
tools/callgrind_lookup.sh build/release/li_bench uniform 'std::map'

# Hardware counters on bare-metal Linux need perf_event_paranoid <= 2
sudo sysctl kernel.perf_event_paranoid=1
```

## Phase 1: Java vs. C++

Same machine, 1M keys, ns per lookup (Java: OpenJDK 11 after JIT warm-up;
C++: GCC 11.4 `-O3`, single pass).

| Index | sequential<br>Java / C++ | uniform<br>Java / C++ | lognormal<br>Java / C++ |
| --- | --- | --- | --- |
| Sorted array | 95.8 / 86.3 | 102.3 / 86.5 | 98.6 / 91.8 |
| B+tree (order 256) | 98.5 / 87.7 | 118.0 / 89.2 | 97.8 / 92.2 |
| TreeMap / std::map | 279.9 / 668.3 | 534.3 / 721.8 | 496.4 / 655.3 |
| RMI (linear) | 13.7 / **4.2** | 36.2 / **33.4** | 63.8 / **56.0** |
| NeuralRMI | 14.1 / **10.7** | 48.4 / **46.4** | 72.9 / **63.1** |

The RMI's measured footprint is **234.5 KB** (10,000 x 24-byte records),
against Java's estimated 625 KB. `std::map` looked 2-3x slower than Java's
`TreeMap` here. The [Phase 3 investigation](#why-was-stdmap-slower-than-javas-treemap)
explains it: the cause is the allocator, not the language. A straight port
buys little on most rows. The large gains come from the Phase-2 layout work
below.

## Phase 2: memory layout, SIMD and quantisation

### What changed, and why

- **S+tree instead of a pointer B+tree.** The Phase-1 B+tree allocates
  every node separately, and each lookup is a chain of dependent pointer
  loads. The S+tree stores all levels in one 128-byte-aligned array, with
  16 keys per node (128 B: two 64-byte lines, or one Apple M-series line).
  Child `c` of node `i` is node `i*17 + c` on the next level, so its address
  is computed, not loaded. A node is searched by counting keys `< q` with 8
  NEON compares; that count is both the child index and, at the leaf, the
  key's position. The leaf level is a copy of the keys, so no value array is
  needed: **8.3 MB instead of 12.1 MB**.
- **Branchless binary search.** `base = (base[half] < q) ? base + half : base`
  compiles to a conditional select (`CSEL`), removing ~50%-mispredicted
  branches. Both possible next probes are prefetched.
- **FastRMI.**
  - 32-byte, 64-byte-aligned stage-2 records, so no record straddles a
    cache line (24-byte records do 1 time in 4).
  - Exact integer error bounds: build and lookup share one prediction
    function, so the Phase-1 ±1 safety margin goes away and every window
    shrinks by 2.
  - Router scale precomputed.
  - Branchless last-mile search.
  - `lookup_batch()` pipelines groups of 16 queries (route + prefetch
    record → window + prefetch keys → search), so independent cache misses
    overlap.
- **Quantised routers (post-training quantisation).** The double network is
  trained once, then converted to float32 (4-lane NEON/SSE forward pass) or
  W8A16: int8 per-tensor symmetric weights, a 22-bit fixed-point input,
  int16 activations calibrated on the training sample, and int32
  accumulators via `SMLAL`. Stage-2 models and error bounds are fitted to
  the **deployed** quantised router, so quantisation can widen search
  windows but can never make a lookup wrong. Stage-2 stays in double: a
  float32 `slope*key` cannot resolve keys around 1e12.
- **Reproducible SIMD.** Each NEON/AVX2 kernel reproduces its scalar
  reference bit for bit (same lanes, same summation order, separate
  multiply and add, round-to-nearest-even). NEON, scalar and AVX2 builds
  therefore train identical models.

### Results

1M keys, 2M hit queries, best of 3 timed passes. Linux VM (AArch64, 4
cores, Apple Silicon host), GCC 11.4, `-O3`, NEON. Lookup in ns.

| Index | sequential | uniform | lognormal | Memory |
| --- | ---: | ---: | ---: | ---: |
| *Phase 1* | | | | |
| Binary search | 86.7 | 92.7 | 89.3 | 0 |
| B+tree (order 256, pointers) | 88.8 | 93.6 | 90.9 | 12,065 KB |
| std::map | 672.6 | 750.3 | 703.8 | 46,875 KB |
| RMI (linear) | 4.37 | 38.0 | 61.0 | 234.5 KB |
| NeuralRMI (f64) | 11.0 | 48.4 | 64.9 | 235.0 KB |
| *Phase 2* | | | | |
| Branchless binary search | 23.7 | 24.6 | 23.1 | 0 |
| S+tree | 14.0 | 14.8 | 14.1 | 8,301 KB |
| S+tree, batched | 7.08 | 7.14 | 7.04 | 8,301 KB |
| FastRMI (linear) | 4.44 | **10.8** | 23.1 | 312.6 KB |
| FastRMI (linear), batched | **2.66** | **6.36** | 12.3 | 312.6 KB |
| FastNeuralRMI f64 | 11.2 | 19.2 | 30.2 | 313.1 KB |
| FastNeuralRMI f32 | 6.71 | 15.0 | 33.4 | 312.9 KB |
| FastNeuralRMI w8a16 | 8.10 | 18.3 | 40.9 | 312.9 KB |
| FastNeuralRMI w8a16, batched | 7.22 | 10.1 | 17.9 | 312.9 KB |

What the numbers say:

- **Layout matters as much as the algorithm.** The same binary search goes
  from 89–93 ns to 23–25 ns once it is branchless. On the same keys, the
  S+tree is ~6.3x faster than the Phase-1 B+tree and uses 31% less memory.
- **FastRMI is 3.5x faster than the Phase-1 RMI on uniform keys** (38.0 →
  10.8 ns) and **2.6x faster on lognormal**. With batching it is the fastest
  index on sequential and uniform keys, using under 4% of the S+tree's memory.
- **On lognormal keys the S+tree beats every RMI** (14 ns vs 23 ns). The
  linear router leaves 58% of buckets empty, and a few buckets end up with
  search windows of thousands of keys. A learned index is only as good as
  its fit to the CDF.
- **Negative result, kept on purpose.** A SIMD linear scan of small RMI
  windows (up to 32 keys) was measured *2x slower* than branchless binary
  search (21 vs 10 ns on uniform keys). It reads every cache line of the
  window, while binary search reads ~log2(window) keys and prefetches them.
  The scan now only handles windows of at most 8 keys.

### SIMD: NEON vs. scalar (same code, `release-scalar` preset)

| Index | NEON | scalar | speed-up |
| --- | ---: | ---: | ---: |
| S+tree (uniform) | 14.8 | 26.3 | 1.8x |
| S+tree, batched (uniform) | 7.14 | 11.6 | 1.6x |
| FastNeuralRMI f32 (sequential / uniform / lognormal) | 6.7 / 15.0 / 33.4 | 15.1 / 24.7 / 55.9 | 1.6–2.3x |
| FastNeuralRMI w8a16 (uniform) | 18.3 | 17.9 | 1.0x |

The W8A16 kernel gains nothing from hand-written NEON. Its scalar
reference is pure integer arithmetic, which is associative, so GCC
auto-vectorises it on its own. The float32 kernel cannot be
auto-vectorised without `-ffast-math`, because reordering a float sum
changes the result, so there the intrinsics pay off.

### Quantisation: accuracy vs. cost

| Router | Weight storage | uniform: buckets / avg / max window | lognormal: buckets / avg / max window |
| --- | ---: | --- | --- |
| f64 | 384 B | 9,991 / 11.5 / 52 | 4,290 / 8.8 / 3,724 |
| f32 | 192 B | 9,991 / 11.5 / 52 | 4,290 / 8.8 / 3,722 |
| W8A16 | 96 B | 9,991 / 12.5 / 53 | 3,355 / 12.9 / 11,478 |

float32 is effectively lossless. W8A16 costs one extra slot per window on
uniform keys, but it degrades on lognormal. The cause is the input
encoding, not the int8 weights: the lognormal keys span ten orders of
magnitude, and after min-max normalisation almost all of them fall in a
tiny interval near 0. A 22-bit fixed-point grid cannot separate them, while
float32 keeps relative precision near 0. A log-domain input transform or
per-segment normalisation would fix this. Routers are tiny in any case; the
stage-2 table dominates memory.

## Phase 3: Linux systems layer

### What was added

- **CPU pinning.** `li_bench` pins itself to the allowed CPU with the
  highest `cpuinfo_max_freq` (the prime core on a big.LITTLE Snapdragon).
  Ties go to the highest-numbered CPU. The cpufreq-less VM used here
  resolves to CPU 3.
- **Hardware counters.** `PerfCounterGroup` opens cycles, instructions,
  branch misses and L1D/LLC/dTLB read misses as one `perf_event_open`
  group. It reads them atomically (`PERF_FORMAT_GROUP | PERF_FORMAT_ID`)
  and scales for multiplexing (`time_enabled / time_running`). `li_bench`
  prints the events per lookup under every row. When the kernel refuses,
  the reason is printed and kernel-reported `getrusage(RUSAGE_THREAD)`
  figures are shown instead, such as page faults and the involuntary
  context switches that disturbed timing.
- **Transparent huge pages.** `sys::PageAllocator` maps a 2 MB-aligned
  region and sets `MADV_HUGEPAGE`. This works without root in the common
  `madvise` THP mode. It is used for the key array and for the S+tree
  nodes. `li_bench` reads `/proc/self/smaps` and reports how much the kernel
  actually backed with 2 MB pages (here: all of it).
- **Sanitizer presets** (`debug-asan`, `debug-tsan`) and a **callgrind
  tool** for simulated cache misses on machines without a PMU.

**About the counters in this README.** Neither machine used here exposes
a hardware PMU. The AArch64 VM additionally sets
`kernel.perf_event_paranoid=4`, so every `perf_event_open` call is refused.
The code path is tested with software events where the kernel allows them
(x86-64 cloud container). The hardware-event test skips itself, printing
the reason, rather than passing silently. The miss counts below therefore
come from callgrind's simulator, and real per-lookup counters await a
bare-metal Linux or device run.

### Huge pages: the effect grows with the working set

ns per lookup, uniform keys, NEON, pinned, best of 3. Rows marked 2 MB use
2 MB pages for the key array, and for the S+tree also for its nodes.

| Index | 1M keys (8 MB): 4 KB / 2 MB pages | 20M keys (160 MB): 4 KB / 2 MB pages |
| --- | ---: | ---: |
| Branchless binary search | 25.2 / 23.7 | 149.8 / 129.1 (−14%) |
| S+tree | 14.6 / 13.9 | 66.8 / **52.2 (−22%)** |
| S+tree, batched | 7.07 / 6.92 | 24.2 / 20.6 (−15%) |
| FastRMI | 10.5 / 12.2 (noise) | 45.6 / 42.5 (−7%) |

At 8 MB most of the working set is still covered by the TLB, so the gain is
within noise. At 160 MB, 4 KB pages need ~40,000 TLB entries, so most
lookups pay page-table walks. 2 MB pages cut the S+tree's lookup by a
fifth. FastRMI gains least because it touches the fewest distinct pages per
lookup: one stage-2 record and one small window.

### Simulated misses per lookup (callgrind)

`tools/callgrind_lookup.sh`, uniform keys, 1M keys, 200k lookups. Modelled
core: 64 KB L1D and an 8 MB last-level cache, with 64-byte lines.

| Index | instructions | L1D misses | LL misses | branch mispredicts |
| --- | ---: | ---: | ---: | ---: |
| Binary search (Phase 1) | 206 | 9.2 | 0.28 | **11.0** |
| Branchless binary search | 281 | 9.2 | 0.28 | **1.0** |
| B+tree (Phase 1) | 218 | 10.6 | 1.36 | 13.8 |
| S+tree | 149 | **4.9** | 0.40 | **0.0** |
| RMI (Phase 1) | 104 | 2.6 | 0.26 | 2.0 |
| FastRMI | 111 | **2.5** | 0.29 | **0.23** |
| std::map | 168 | 14.9 | 4.30 | 10.8 |

The simulation explains the Phase-2 speed-ups:
- **Branchless search** executes *more* instructions but removes 10 of its 11
  mispredicts.
- **The S+tree** halves L1D misses and has no mispredicts at all.
- **FastRMI** has the fewest misses of any index.

### Why was std::map slower than Java's TreeMap?

Phase 1 measured `std::map` at 2-3x slower than `java.util.TreeMap`. Both
are red-black trees with one heap node per key. Each hypothesis below was
tested on the same machine, pinned to the same core, best of 3 passes,
1M keys, ns per lookup.

| Experiment | sequential | uniform |
| --- | ---: | ---: |
| Java TreeMap, G1 (default) | 436–471 | 480–589 |
| Java TreeMap, Epsilon GC (objects never move) | 449–515 | 447–491 |
| Java TreeMap, Parallel GC | 444–539 | 451–475 |
| `std::map` (glibc malloc, nodes in key order) | 790 | 676 |
| `std::map`, nodes re-allocated in tree order | 453 | 381 |
| `std::pmr::map` in a bump arena (no malloc header) | 637 | 363 |
| bump arena + tree order | **364** | **239** |
| `std::map` with THP for malloc (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) | 590 | 534 |
| bump arena + tree order + THP for malloc | **233** | **227** |

Findings:

1. **The gap was smaller than Phase 1 suggested.** Measured carefully
   (pinned, best of 3), TreeMap takes ~440-590 ns, so `std::map` is
   1.2-1.8x slower, not 2-3x. The Phase-1 Java number for sequential keys
   (280 ns) does not reproduce.
2. **Garbage collection is not the reason.** A copying collector can
   relocate tree nodes into traversal order. But with Epsilon, a collector
   that never moves anything, TreeMap is just as fast. Hypothesis rejected.
3. **The allocator is the reason.** A glibc malloc chunk adds a 16-byte
   header, spacing 48-byte nodes 64 bytes apart. A JVM bump-allocates
   objects with no per-object header beyond its own. Giving `std::map` a
   bump arena (`std::pmr::monotonic_buffer_resource`, 48 bytes per node)
   lands it at 363 ns on uniform keys, Java's range.
4. **Node placement matters even more.** Sorted inserts allocate nodes in
   key order, so consecutive nodes on a root-to-leaf path are far apart in
   memory. Copying the finished map re-allocates nodes depth-first, so a
   node's right child usually sits in the next cache line. That alone gives
   1.7-1.8x. With an arena and 2 MB pages as well, `std::map` reaches
   ~230 ns, about **2x faster than TreeMap**.
5. **What callgrind cannot see.** Under simulation all four `std::map`
   variants show the same ~15 L1D and ~4.4 LL misses per lookup, yet
   natively they differ by up to 2.8x. So the gains come from effects the
   simulator does not model: TLB reach (THP alone gives 19-25%) and
   hardware prefetching of adjacent lines (tree order places the next node
   in the next line). Confirming the split between those two needs real
   dTLB and prefetch counters, which `li_bench` reports automatically on a
   machine that allows them.

Takeaway: for pointer-based structures, the allocator and the allocation
order dominate lookup time. This is the same lesson as Phase 2's S+tree,
learned from the other direction.

## Phase 4: edge deployment

### What was added

- **Model file (`.lim`).** It contains:
  - a 64-byte header (magic, format version, router kind, counts, the
    key-array CRC);
  - a section table;
  - 64-byte-aligned sections: META (training config and statistics),
    ROUTER (stage-1 parameters, written by each router), STAGE2 (the
    32-byte records exactly as they sit in memory) and, optionally, KEYS.

  Every section and the header+table carry a CRC-32C. The byte-level
  layout is documented in `include/learnedindex/model_file.h`.
- **Zero-copy load.** `DeployedIndex::load` maps the file with `mmap`
  (`MADV_RANDOM`), validates every offset and size against the file size,
  then uses the stage-2 table and keys *in place*. Nothing is copied, and
  the index keeps the mapping alive through a `shared_ptr`. Startup is
  O(1) in the model size, and processes serving the same file share its
  pages.
- **Model-only files.** These omit the keys (313 KB instead of 7.9 MB at
  1M keys), like a QNN context binary that ships without the data. The
  application supplies the keys at load time, and they are checked against
  the stored CRC-32C fingerprint.
- **Deterministic bytes.** Padding is written explicitly as zeros, so the
  same model always produces the same file. Files built on AArch64 (NEON or
  scalar) and on x86-64 (Clang, or GCC with AVX2) have the same SHA-256.
- **C API** (`liblearnedindex_c.so.0`), in the style of QNN/Genie:
  - opaque `li_index*` handles and `li_status` codes;
  - `li_last_error()` per thread;
  - versioned structs (`struct_size` plus `*_init()`);
  - enums carried as fixed-width `uint32_t` in structs;
  - no exception ever crosses the boundary.

  A linker version script exports exactly the 12 `li_*` symbols (under
  symbol version `LEARNEDINDEX_C_0`) and hides every C++ and STL symbol.
  A CTest test enforces this with `nm`.
- **Parallel build.** Routing, bucketing (per-thread histograms, then a
  stable scatter) and the stage-2 fits run on N threads. The resulting
  model is **bit-identical for any thread count** (tested). Stage-1 SGD
  stays serial: reordering its floating-point sums would change the model.
- **Multithreaded lookups.** `parallel_lookup` splits queries into
  contiguous chunks on pinned threads, each using the software-pipelined
  batch path. Indexes are immutable, so readers need no locks;
  ThreadSanitizer runs over all of it.

### Results

`li_bench --only deployment`, NEON, W8A16 router unless noted, best of 3.

| | 1M keys | 10M keys |
| --- | ---: | ---: |
| Build, FastRMI linear, 1 / 2 / 4 threads | 15.1 / 9.2 / 7.5 ms | 152 / 108 / 80 ms |
| Build, FastRMI W8A16, 1 / 4 threads | 121 / 114 ms | 294 / 162 ms |
| Model file: with keys / model-only | 7.94 MB / 313 KB | 76.6 MB / 313 KB |
| Save (atomic write + rename) | 9.4 ms | 109 ms |
| **Load: `mmap`, no verification** | **0.006 ms** | **0.005 ms** |
| Load: `mmap` + CRC-32C of every section | 3.7 ms | 35 ms |
| Load: read + copy + CRC-32C | 4.6 ms | 52 ms |
| Lookups/s, batched, 1 / 2 / 4 threads (uniform) | 80 / 175 / 301 M | 31 / 63 / 111 M |

Findings:

- **Loading is free.** A mapped model is ready in ~6 µs at any size,
  ~20,000x faster than retraining the neural RMI (115 ms). Integrity
  checking is the real cost: CRC-32C reads every byte, at ~2.2 GB/s with
  the portable slicing-by-8 code. `-march=armv8-a+crc` (or any Apple
  Silicon / SSE4.2 target) switches to the hardware CRC instructions.
- **Lookups scale almost linearly.** Throughput reaches 3.6-3.9x on 4
  threads for all three datasets (sequential keys: 127 → 490 M lookups/s).
  The index is read-only and each thread writes a disjoint output range,
  so there is no sharing to contend on.
- **The build scales about 2x, as Amdahl's law predicts.** The stage-1
  linear fit (~4 ms per 1M keys, one division per key) and input validation
  are serial by design. Zero-filling 16 bytes/key of scratch space used to
  be serial too, until those arrays became uninitialised allocations whose
  first-touch page faults happen inside the parallel loops.
- **A pitfall the benchmark exposed.** A thread pinned to one core passes
  that single-CPU affinity mask to every thread it creates. The first
  version of this benchmark ran all "4" build threads on one core (no
  speed-up at all). `li_bench` now widens the mask around the build
  (`sys::set_thread_affinity`) and pins lookup workers explicitly.
- **UBSan caught an ABI bug.** A C caller may put any integer in an enum
  field, but in C++ loading an out-of-range enum is undefined behaviour,
  and C enum sizes are compiler-dependent. Struct fields that carry enum
  values are therefore `uint32_t`.

## Phase 5: platforms and CI

### Continuous integration

Every push and pull request runs `.github/workflows/ci.yml`:

| Job | Runner | What it proves |
| --- | --- | --- |
| clang-format | Ubuntu 24.04 | Every C/C++ file matches `.clang-format` (clang-format 18.1.8, pinned). |
| clang-tidy | Ubuntu 24.04 | Zero findings under the `.clang-tidy` policy (LLVM 18). |
| linux-x86_64 gcc / clang / gcc-avx2 / gcc-scalar | Ubuntu 24.04 | Build with `-Werror` and all tests, for both compilers and every x86 SIMD variant. |
| linux-arm64 gcc / clang / gcc-scalar | Ubuntu 24.04 arm64 | Same, natively on AArch64 (NEON and scalar). |
| macos-arm64-appleclang | macOS 15, Apple Silicon | Apple Clang, Mach-O exported-symbols list, `std::pmr` on Apple's libc++. |
| debug-asan / debug-tsan × x86_64 / arm64 | Ubuntu 22.04 | AddressSanitizer + UBSan and ThreadSanitizer on both architectures. |
| android-arm64-v8a | Ubuntu 24.04 + NDK r27c | Cross-compiles the library, C API, tests and benchmark for Android API 24. |

On top of the matrix:
- the gcc x86-64 job installs the package and builds
  `tests/package_consumer` against it;
- the Linux and macOS jobs upload a small `li_bench` run as an artifact,
  so every commit has comparable numbers;
- the Android job uploads ready-to-run binaries.

Pushing a `phase-*` or `v*` tag runs `.github/workflows/release.yml`. It
attaches installable packages for Linux x86-64, Linux arm64, macOS arm64
and Android arm64-v8a to a GitHub Release, each with headers, both
libraries, the CMake package files and `li_bench`.

### Android

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk-r27c      # NDK r26 or newer
cmake --preset android-arm64 && cmake --build --preset android-arm64 -j
tools/android_run.sh --bench                            # needs a phone with USB debugging
```

The preset targets arm64-v8a, API 24 (Android 7.0) and a static libc++, so
each binary is self-contained. Test discovery is skipped when
cross-compiling, because CMake cannot run an Android binary on the build
host. `tools/android_run.sh` pushes the tests, the C API example and
`li_bench` to `/data/local/tmp` and runs them there. On a Snapdragon device
this gives real NEON numbers. Android sets `perf_event_paranoid=3`, so
`li_bench` reports `getrusage` figures instead of hardware counters unless
the device is rooted. If you don't have the NDK, download the
`android-arm64-v8a-binaries` artifact from any CI run instead of building.

### Code style and static analysis

```bash
pip install clang-format==18.1.8
tools/check_format.sh            # what CI runs; --fix rewrites files
tools/run_clang_tidy.sh build    # needs compile_commands.json (every preset exports it)
```

The codebase was reformatted once, and every clang-tidy finding was fixed
or explicitly justified. The fixes that changed real code:
- `DeployedIndex` dispatches with a switch instead of `std::visit`, which
  can throw inside `noexcept` functions;
- the huge-page allocator derives its aligned pointer by pointer
  arithmetic instead of an integer-to-pointer cast, so the compiler keeps
  pointer provenance;
- bit-exact model comparisons compare the bits of doubles instead of using
  `memcmp`;
- `li_bench` catches exceptions in `main`.

The few intentional patterns, such as round-half-up via `+ 0.5` (which
build and lookup must share exactly), carry a `NOLINT` with the reason.

### What was verified before CI existed

The workflows are written but have not run on GitHub yet: the first push
runs them.
- **Built and tested locally:** every Linux job's configuration on AArch64
  (GCC 11: release, scalar, ASan/UBSan, TSan) and x86-64 (GCC 13 + AVX2,
  Clang 18), plus the clang-tidy run, the format check and the
  package-consumer build.
- **Validated by a structural check:** the workflow files themselves
  (valid YAML, every matrix variable, preset and path they reference
  exists).
- **Untested so far:** the Android job, because the NDK cannot be
  downloaded in the development environment, and the macOS job, which you
  can reproduce on a Mac with
  `cmake --preset release -DLEARNEDINDEX_WARNINGS_AS_ERRORS=ON`. The
  Android job builds without `-Werror` until that first run confirms the
  NDK build is warning-free.

## Verification

The tests pin the C++ results to values captured from the original Java
build:

- `java.util.Random`: `nextInt`, `nextInt(bound)` (both code paths),
  `nextLong`, `nextDouble`, and 1M `nextGaussian` draws, all bit-exact.
- `nextGaussian` is specified to use `StrictMath.log`, which is fdlibm.
  glibc's `std::log` differs from it in the last bit for about 7% of
  inputs, so the project carries a port of fdlibm `log`/`exp`. It is
  checked against `StrictMath` on 1M inputs each.
- Dataset fingerprints (sequential, uniform, lognormal) and query streams
  are identical.
- Linear and neural RMI `ErrorStats` match Java exactly. For the neural RMI
  this requires identical weights after 100 epochs of SGD.

The same tests and the same error statistics hold on AArch64 (GCC 11)
and x86-64 (GCC 13, Clang 18). `-ffp-contract=off` keeps the trained
models identical across architectures. This includes the Phase-2 RMIs:
the NEON, forced-scalar and x86 AVX2 builds produce identical error
statistics for all four routers, because every SIMD kernel is tested to be
bit-identical to its scalar reference.

Phase 2 adds tests for:
- SIMD-vs-scalar identity on random and adversarial inputs (`INT64_MIN/MAX`,
  duplicates, every length 0–70);
- branchless `lower_bound` vs `std::lower_bound`;
- S+tree shape for every n from 1 to 600;
- alignment of every hot array;
- batched == single lookups for every batched index;
- FastRMI windows containing every key;
- quantised-router accuracy against the double network.

The new indexes also run through the full cross-index suite.

Phase 3 adds tests for:
- pinning (and restoring the affinity mask);
- `getrusage` page-fault accounting;
- 2 MB alignment, and that the kernel really grants huge pages in
  `madvise` mode;
- S+tree answers in huge pages;
- graceful `perf_event_open` failure;
- software and hardware event counting (each skipped, with the reason
  printed, where the kernel forbids it);
- the `std::map` layout variants.

The full suite passes under ASan + UBSan and under ThreadSanitizer.

Phase 4 adds tests for:
- save/load round trips for all four routers, including zero-copy;
- byte-identical files (save twice; load and re-save);
- model-only files with missing or mismatched keys;
- version, magic and header checks;
- **every single-byte corruption** of a model file (each one is detected
  unless it falls in unused padding);
- **every truncation length**;
- unchecked loads of corrupt files never reading out of bounds (under
  ASan);
- CRC-32C against the standard check value and the portable
  implementation;
- a parallel build identical to the serial one for 2, 3, 4 and 8 threads;
- parallel lookups, exception propagation, and 8 concurrent readers;
- the C API's status codes and per-thread error messages, plus a plain-C
  end-to-end example and the exported-symbol check.

Every index is also tested with all hits, mostly-miss queries, tiny inputs
(1 to 9 keys), the full int64 range, duplicate keys and invalid input. The
suite passes under AddressSanitizer + UndefinedBehaviorSanitizer with
`-Werror`, in NEON, forced-scalar and AVX2 configurations.

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | C++17 port, CMake library + presets, GoogleTest/CTest, templated benchmark, exact memory accounting, bit-exact Java parity | **done** |
| 2 | Memory layout and SIMD: pointer-free cache-aligned S+tree, aligned stage-2 records, branchless search, prefetching and batched lookups, ARM NEON / x86 AVX2 kernels, float32 and W8A16 quantised routers | **done** |
| 3 | Linux: `perf_event_open` counters per lookup (getrusage fallback, callgrind tool), CPU pinning to the fastest core, 2 MB transparent huge pages, sanitizer presets, std::map vs TreeMap investigation | **done** |
| 4 | Edge deployment: versioned, checksummed model file loaded zero-copy with `mmap`, C API shared library (only `li_*` exported), deterministic parallel build, multithreaded lookups | **done** |
| 5 | Platform and CI: Android NDK arm64-v8a preset + `adb` runner, GitHub Actions on Linux x86-64/arm64 (GCC, Clang, SIMD variants, sanitizers), macOS and Android, enforced clang-format / clang-tidy, release packages on tags | **done** |

## License

MIT. See [LICENSE](LICENSE).

## Reference

Kraska, T., Beutel, A., Chi, E. H., Dean, J., & Polyzotis, N. (2018).
*The Case for Learned Index Structures.* Proceedings of the 2018
International Conference on Management of Data (SIGMOD '18).
