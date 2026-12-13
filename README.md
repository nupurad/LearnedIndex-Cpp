# LearnedIndex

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
routers. Every Phase-1 structure is kept as a baseline, so each optimisation
has a measured before/after.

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
| `include/learnedindex/java_random.h`, `src/java_random.cpp` | Bit-exact port of `java.util.Random`. |
| `include/learnedindex/detail/fdlibm.h`, `src/fdlibm.cpp` | Port of fdlibm `log`/`exp` (Java's `StrictMath`), needed for exact gaussians. |
| `include/learnedindex/data_generator.h`, `src/data_generator.cpp` | Synthetic keys: sequential, uniform, lognormal; query streams. |
| `bench/benchmark.cpp` | `li_bench`: build/lookup/memory benchmark with cross-checking. |
| `tests/` | GoogleTest suite (132 tests), run through CTest. |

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
disables intrinsics everywhere. Without presets:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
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
against Java's estimated 625 KB. `std::map` is slower than Java's
`TreeMap` on this machine; Phase 3 adds hardware cache and TLB counters to
explain why. A straight port buys little on most rows. The large gains come
from the Phase-2 layout work below.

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

Every index is also tested with all hits, mostly-miss queries, tiny inputs
(1 to 9 keys), the full int64 range, duplicate keys and invalid input. The
suite passes under AddressSanitizer + UndefinedBehaviorSanitizer with
`-Werror`, in NEON, forced-scalar and AVX2 configurations.

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | C++17 port, CMake library + presets, GoogleTest/CTest, templated benchmark, exact memory accounting, bit-exact Java parity | **done** |
| 2 | Memory layout and SIMD: pointer-free cache-aligned S+tree, aligned stage-2 records, branchless search, prefetching and batched lookups, ARM NEON / x86 AVX2 kernels, float32 and W8A16 quantised routers | **done** |
| 3 | Linux: `perf_event_open` cache/branch/TLB counters per lookup, CPU pinning, huge pages, sanitizer presets | planned |
| 4 | Edge deployment: versioned binary model format loaded zero-copy with `mmap`, `extern "C"` API, multithreaded lookups and parallel training | planned |
| 5 | Platform and CI: Android NDK arm64-v8a preset, GitHub Actions (x86-64 + arm64, GCC + Clang), clang-format / clang-tidy | planned |

## Reference

Kraska, T., Beutel, A., Chi, E. H., Dean, J., & Polyzotis, N. (2018).
*The Case for Learned Index Structures.* Proceedings of the 2018
International Conference on Management of Data (SIGMOD '18).
