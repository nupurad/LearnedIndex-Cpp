# LearnedIndex

A C++17 implementation of the **Recursive Model Index (RMI)** from
Kraska et al., *"The Case for Learned Index Structures"* (SIGMOD 2018),
benchmarked against three traditional indexes and a neural-network variant
on synthetic key distributions. It builds with CMake and is developed and
measured on Linux (AArch64 and x86-64).

The thesis: a B-tree is just a function `key -> position`, and you can
train a model to compute it. On read-only sorted integer keys, a two-stage
RMI answers lookups several times faster than a B+tree and uses a fraction
of the memory.

The project started in Java. This version is a port, verified to reproduce
the Java results **bit for bit**: same datasets, same trained models, same
error bounds (see [Verification against Java](#verification-against-java)).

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
| `include/learnedindex/java_random.h`, `src/java_random.cpp` | Bit-exact port of `java.util.Random`. |
| `include/learnedindex/detail/fdlibm.h`, `src/fdlibm.cpp` | Port of fdlibm `log`/`exp` (Java's `StrictMath`), needed for exact gaussians. |
| `include/learnedindex/data_generator.h`, `src/data_generator.cpp` | Synthetic keys: sequential, uniform, lognormal; query streams. |
| `bench/benchmark.cpp` | `li_bench`: build/lookup/memory benchmark with cross-checking. |
| `tests/` | GoogleTest suite (66 tests), run through CTest. |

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
./build/release/li_bench --n 1000000 --queries 2000000
```

Other presets: `debug` and `relwithdebinfo` (for profiling). Without
presets:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

## Sample output

Linux VM (AArch64, 4 cores, Apple Silicon host), GCC 11.4, `-O3`,
1M keys, 2M queries. Single run; expect a few percent of noise.

```
------------------------------------------------------------
 Dataset: uniform        actual key count: 1000000
------------------------------------------------------------
 Index                              |   Build (ms) |    Lookup (ns) |  Memory (KB)
------------------------------------------------------------------------------------------
 SortedArrayBinarySearch            |         0.24 |          86.48 |          0.0
 BPlusTree(order=256)               |         0.78 |          89.20 |      12064.9
 std::map                           |        18.32 |         721.82 |      46875.1
 RMI(stage2=10000)                  |        19.64 |          33.35 |        234.5
 NeuralRMI(stage2=10000,h=16)       |       123.65 |          46.42 |        235.0
 RMI(stage2=10000) [virtual]        |        16.70 |          33.76 |        234.5

   RMI(linear) bound stats: ErrorStats{buckets=10000, avgWindow=13.5, maxWindow=30}
   NeuralRMI   bound stats: ErrorStats{buckets=9991, avgWindow=13.5, maxWindow=54}
```

### Lookup time: Java vs. C++ (ns per lookup, same machine)

| Index | sequential<br>Java / C++ | uniform<br>Java / C++ | lognormal<br>Java / C++ |
| --- | --- | --- | --- |
| Sorted array | 95.8 / 86.3 | 102.3 / 86.5 | 98.6 / 91.8 |
| B+tree (order 256) | 98.5 / 87.7 | 118.0 / 89.2 | 97.8 / 92.2 |
| TreeMap / std::map | 279.9 / 668.3 | 534.3 / 721.8 | 496.4 / 655.3 |
| RMI (linear) | 13.7 / **4.2** | 36.2 / **33.4** | 63.8 / **56.0** |
| NeuralRMI | 14.1 / **10.7** | 48.4 / **46.4** | 72.9 / **63.1** |

Java: OpenJDK 11 with JIT warm-up. The memory column changes the most: the
RMI's measured footprint is **234.5 KB** (10,000 x 24-byte records), against
Java's estimated 625 KB. `std::map` is slower than Java's `TreeMap` on this
machine. Phase 3 adds hardware cache and TLB counters to explain why.

This is the **Phase 1** baseline: a faithful, idiomatic port with no
micro-optimisation. The B+tree still uses one heap allocation per node and
pointer-chasing lookups. Later phases change that and measure the effect.

## Verification against Java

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
models identical across architectures.

Every index is also tested with all hits, mostly-miss queries, tiny inputs
(1 to 9 keys), the full int64 range, duplicate keys and invalid input. The
suite passes under AddressSanitizer + UndefinedBehaviorSanitizer with
`-Werror`.

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | C++17 port, CMake library + presets, GoogleTest/CTest, templated benchmark, exact memory accounting, bit-exact Java parity | **done** |
| 2 | Memory layout and SIMD: flat cache-line-aligned B+tree, aligned stage-2 array, branchless search, prefetching, ARM NEON / x86 SIMD paths, float32 and int8-quantised models | planned |
| 3 | Linux: `perf_event_open` cache/branch/TLB counters per lookup, CPU pinning, huge pages, sanitizer presets | planned |
| 4 | Edge deployment: versioned binary model format loaded zero-copy with `mmap`, `extern "C"` API, multithreaded lookups and parallel training | planned |
| 5 | Platform and CI: Android NDK arm64-v8a preset, GitHub Actions (x86-64 + arm64, GCC + Clang), clang-format / clang-tidy | planned |

## Reference

Kraska, T., Beutel, A., Chi, E. H., Dean, J., & Polyzotis, N. (2018).
*The Case for Learned Index Structures.* Proceedings of the 2018
International Conference on Management of Data (SIGMOD '18).
