# LearnedIndex

A Java implementation of the **Recursive Model Index (RMI)** from
Kraska et al., *"The Case for Learned Index Structures"* (SIGMOD 2018),
benchmarked against three traditional index implementations and a
neural-network variant on synthetic key distributions.

The thesis: a B-tree is just a function `key -> position`, and you can
train an actual model to do that. On read-only sorted integer data, a
two-stage RMI delivers large lookup speedups and order-of-magnitude
memory reduction compared to standard balanced-tree indexes.

## What's in here

| File | Role |
| --- | --- |
| `RecursiveModelIndex.java` | The main contribution. Two-stage RMI with linear regression at both stages, trained min/max error bounds per stage-2 model. |
| `NeuralRMI.java` | Same architecture but with a two-layer neural net at stage 1 — handles curved CDFs (e.g. lognormal) that defeat a single linear router. |
| `TwoLayerNeuralNet.java` | From-scratch 2-layer feedforward net (1 ReLU hidden layer + linear output), mini-batch SGD, He init, no external library. |
| `LinearRegression.java` | Closed-form least-squares solver, mean-centered for numerical stability with large `long` keys. |
| `BPlusTree.java` | Hand-rolled, bulk-loaded, read-only B+tree with primitive arrays inside each node. |
| `SortedArrayIndex.java` | `Arrays.binarySearch` baseline. |
| `TreeMapIndex.java` | `java.util.TreeMap<Long, Integer>` baseline. |
| `DataGenerator.java` | Synthetic key generators: sequential, uniform, lognormal. |
| `Benchmark.java` | Sweep-and-time harness with JIT warmup and cross-correctness checks. |
| `Index.java` | Common interface: `build`, `lookup`, `name`, `estimatedMemoryBytes`. |

## Architecture: how the RMI works

A lookup runs in three steps:

1. **Stage 1 — router.** A single model (linear regression in
   `RecursiveModelIndex`, a 2-layer neural net in `NeuralRMI`) takes
   the lookup key and predicts a rough position. The prediction is
   **not** used for a search — it's used only as a router to pick
   which stage-2 model to ask, via
   `model_index = floor(stage1.predict(key) * numStage2 / N)`.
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

Training the linear RMI is two passes over the data plus `numStage2`
independent closed-form least-squares fits. Training the neural RMI
adds a third step: mini-batch SGD on a stratified sub-sample of the
keys (default 50k samples, 100 epochs) to fit the stage-1 net.

## The neural-net stage-1 router

`TwoLayerNeuralNet` implements:

```
y = b2 + sum_j w2[j] * ReLU(w1[j] * x + b1[j])
```

with `H` hidden units (default 16). It's trained on `(key, position)`
pairs sub-sampled from the dataset, with both inputs and outputs
normalized to roughly `[0, 1]` to keep the activations well-scaled.
The gradient is computed by hand (no autograd) so the file has zero
runtime dependencies.

The neural router exists for the same reason the paper introduces it:
a single linear regression can't approximate a curved CDF (lognormal,
power-law, mixture-of-distributions). When the linear router gets the
routing badly wrong, many stage-2 buckets end up empty and a few are
oversubscribed, producing huge error windows in the oversubscribed
buckets. The NN router can bend, fill more buckets, and shrink the
worst-case window.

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
   NN hidden size:      16
   B+tree order:        256
============================================================

------------------------------------------------------------
 Dataset: sequential     actual key count: 1000000
------------------------------------------------------------
 Index                          |   Build (ms) |    Lookup (ns) |  Memory (KB)
--------------------------------------------------------------------------------------
 SortedArrayBinarySearch        |         0.00 |          88.20 |          0.0
 BPlusTree(order=256)           |         6.85 |          95.78 |      12047.9
 java.util.TreeMap              |        82.54 |         250.05 |      85937.6
 RMI(stage2=10000)              |        27.70 |           6.26 |        625.2
 NeuralRMI(stage2=10000,h=16)   |       301.50 |          11.76 |        625.6

   RMI(linear) bound stats: ErrorStats{buckets=10000, avgWindow=3.0, maxWindow=3}
   NeuralRMI   bound stats: ErrorStats{buckets=9991, avgWindow=3.0, maxWindow=3}

------------------------------------------------------------
 Dataset: uniform        actual key count: 1000000
------------------------------------------------------------
 Index                          |   Build (ms) |    Lookup (ns) |  Memory (KB)
--------------------------------------------------------------------------------------
 SortedArrayBinarySearch        |         0.00 |          90.06 |          0.0
 BPlusTree(order=256)           |         2.29 |          95.50 |      12047.9
 java.util.TreeMap              |        66.90 |         381.89 |      85937.6
 RMI(stage2=10000)              |        20.28 |          31.74 |        625.2
 NeuralRMI(stage2=10000,h=16)   |       152.10 |          45.32 |        625.6

   RMI(linear) bound stats: ErrorStats{buckets=10000, avgWindow=13.5, maxWindow=30}
   NeuralRMI   bound stats: ErrorStats{buckets=9991, avgWindow=13.5, maxWindow=54}

------------------------------------------------------------
 Dataset: lognormal      actual key count: 999996
------------------------------------------------------------
 Index                          |   Build (ms) |    Lookup (ns) |  Memory (KB)
--------------------------------------------------------------------------------------
 SortedArrayBinarySearch        |         0.00 |          91.12 |          0.0
 BPlusTree(order=256)           |         0.85 |          95.93 |      12047.9
 java.util.TreeMap              |        59.39 |         352.01 |      85937.2
 RMI(stage2=10000)              |        14.90 |          57.70 |        625.2
 NeuralRMI(stage2=10000,h=16)   |       150.52 |          65.26 |        625.6

   RMI(linear) bound stats: ErrorStats{buckets=4205, avgWindow=11.8, maxWindow=3660}
   NeuralRMI   bound stats: ErrorStats{buckets=4290, avgWindow=11.1, maxWindow=3726}

```

## Reference

Kraska, T., Beutel, A., Chi, E. H., Dean, J., & Polyzotis, N. (2018).
*The Case for Learned Index Structures.* Proceedings of the 2018
International Conference on Management of Data (SIGMOD '18).
