# LearnedIndex

A Java implementation of the **Recursive Model Index (RMI)** from
Kraska et al., *"The Case for Learned Index Structures"* (SIGMOD 2018),
benchmarked against three traditional index implementations on
synthetic key distributions.

The thesis: a B-tree is just a function `key -> position`, and you can
train an actual model to do that. On read-only sorted integer data, a
two-stage RMI delivers large lookup speedups and order-of-magnitude
memory reduction compared to standard balanced-tree indexes.

## What's in here

| File | Role |
| --- | --- |
| `RecursiveModelIndex.java` | The main contribution. Two-stage RMI: stage-1 router + array of stage-2 leaf models, each with trained min/max error bounds. |
| `LinearRegression.java` | Closed-form least-squares solver, mean-centered for numerical stability with large `long` keys. |
| `BPlusTree.java` | Hand-rolled, bulk-loaded, read-only B+tree with primitive arrays inside each node. |
| `SortedArrayIndex.java` | `Arrays.binarySearch` baseline. |
| `TreeMapIndex.java` | `java.util.TreeMap<Long, Integer>` baseline. |
| `DataGenerator.java` | Synthetic key generators: sequential, uniform, lognormal. |
| `Benchmark.java` | Sweep-and-time harness with JIT warmup and cross-correctness checks. |
| `Index.java` | Common interface: `build`, `lookup`, `name`, `estimatedMemoryBytes`. |

## Architecture: how the RMI works

A lookup runs in three steps:

1. **Stage 1 — router.** A single linear regression takes the lookup key
   and predicts a rough position. The prediction is **not** used for a
   search — it's used only as a router to pick which stage-2 model to
   ask, via `model_index = floor(stage1.predict(key) * numStage2 / N)`.
2. **Stage 2 — leaf model.** The chosen linear regression predicts a
   precise position. Each stage-2 model was trained only on the keys
   that route to it, so it specialises on a narrow slice of the
   distribution.
3. **Bounded local search.** During training, every stage-2 model
   records its worst (signed) prediction error on its training set.
   Lookup does a binary search in
   `[predicted + minError, predicted + maxError]`, which is guaranteed
   to contain the true position of any key that was in the training
   set.

Training is two passes over the data plus `numStage2` independent
linear regressions, all closed-form.

## Build and run

Requires JDK 11+ and Maven.

```bash
mvn package
java -cp target/classes com.learnedindex.Benchmark
```

Override the dataset size with `--n`:

```bash
java -cp target/classes com.learnedindex.Benchmark --n 1000000
```

## Sample output

```
============================================================
 LearnedIndex benchmark
   keys per dataset:    1000000
   queries per measure: 2000000
   warmup lookups:      1000000
   RMI stage-2 models:  10000
   B+tree order:        256
============================================================

------------------------------------------------------------
 Dataset: sequential     actual key count: 1000000
------------------------------------------------------------
 Index                          |   Build (ms) |   Lookup (ns) |  Memory (KB)
--------------------------------------------------------------------------------
 SortedArrayBinarySearch        |         0.00 |         89.13 |          0.0
 BPlusTree(order=256)           |         6.77 |         95.62 |      12047.9
 java.util.TreeMap              |        84.26 |        241.83 |      85937.6
 RMI(stage2=10000)              |        32.23 |          6.24 |        625.2

   RMI bound stats: ErrorStats{buckets=10000, avgWindow=3.0, maxWindow=3}
```

## Headline results (1M keys, M1 MacBook Air)

| Dataset | RMI lookup | vs. Binary search | vs. B+tree | RMI memory vs. B+tree |
| --- | ---: | ---: | ---: | ---: |
| Sequential | 6 ns | 14× faster | 15× faster | 19× smaller |
| Uniform | 31 ns | 2.9× faster | 3.0× faster | 19× smaller |
| Lognormal | 57 ns | 1.6× faster | 1.8× faster | 19× smaller |

The lognormal case is where the linear stage-1 router struggles — only
a fraction of stage-2 buckets are non-empty because the heavy-tailed
distribution collapses the linear router. Increasing
`RMI_STAGE2_MODELS` or replacing the stage-1 model with a feature like
`log(key)` recovers the win.

## Tuning knobs

All in `Benchmark.java`:

- `RMI_STAGE2_MODELS` — more buckets means tighter error bounds and
  faster lookups, at the cost of more memory.
- `BTREE_ORDER` — fan-out of the B+tree. 256 is a good cache-friendly
  default.
- `NUM_QUERIES` and `WARMUP_LOOKUPS` — measurement loop sizes.

## Caveats

- Read-only. Inserts/deletes invalidate the trained error bounds. The
  paper sketches an "insert buffer" extension that's not implemented
  here.
- Two-stage only. The paper recommends two as the sweet spot; deeper
  RMIs help only on extremely large or adversarial inputs.
- Linear regression at both stages. A small neural net at stage 1
  would slot in cleanly behind the same interface.

## Reference

Kraska, T., Beutel, A., Chi, E. H., Dean, J., & Polyzotis, N. (2018).
*The Case for Learned Index Structures.* Proceedings of the 2018
International Conference on Management of Data (SIGMOD '18).
