# Blood vs Rust vs Python on machine learning algorithms: technical report

**Status: final measurements for the idiomatic versions.** All three languages were measured with one build of the finished programs. Fully optimised versions (Track 2) were not written, and the study has not been repeated from a fresh copy.

## Summary

- **Blood is competitive with Rust.** Out of 80 configurations, 30 showed no clear difference, Rust was faster in 35 and Blood in 15.
- **On basic numerical operations the two are level.** On the nine machine learning algorithms Rust was faster on average: Blood reached 0.74 times Rust's speed (geometric mean).
- **Most of that gap has two causes that can be changed**: a bounds check left in one kind of loop, and the design of Blood's standard sort. Neither is a general limit of the language.
- **About half of Blood's leads come from memory alignment**, not from faster code. Min-max scaling is the clearest lead that alignment does not explain.
- **Both are far faster than pure Python**: 9 to 435 times for Blood, 17 to 324 times for Rust.

These statements hold for these programs, versions and this machine. They do not show that one language is faster in general.

## What was compared

| | |
|---|---|
| Versions | Blood 0.0.27, Rust 1.101.0, CPython 3.12.3 |
| Machine | Ryzen 7 260, one pinned core, WSL2 Ubuntu 24.04 |
| Workloads | 9 numerical operations and 9 algorithms, all written from scratch, plus 3 controls that replace library functions with shared code |
| Inputs | Identical files, seeds, parameters and 64-bit floats |
| Correctness | 860 cross-language checks without failure: 836 bit-identical, 24 within 1e-9. NumPy recomputed all 86 verified configurations |
| Samples | 10 process launches for Blood and Rust, 5 for Python; medians, with 95% intervals over launches |
| "Clear difference" | The interval excludes 1 **and** the gap is larger than the noise floor: 5.1% for the basic operations, 1.3 to 2.4% for the algorithms |

Definitions, complexity and settings of every algorithm are in [algorithms.md](algorithms.md), the measurement rules in [methodology.md](methodology.md), and detailed tables and investigations in [results.md](results.md).

![Execution time](../results/figures/1_execution_time.png)

## 1. Is Blood competitive with Rust in numerical workloads?

**Yes, with a clear exception for loops that update rows, and for sorting.**

![Blood vs Rust](../results/figures/3_blood_vs_rust.png)

![Speedup by kind of work](../results/figures/6_categories.png)

| Kind of work | Blood's speed relative to Rust (geometric mean) |
|---|---:|
| Element-wise and matrix product | 1.11 |
| Column scaling | 1.06 |
| Reductions (dot product, distance, variance, matrix × vector) | 0.99 |
| Distance search (KNN, K-means, DBSCAN) | 0.97 |
| Row updates (regressions, naive Bayes, PCA, neural network) | 0.71 |
| Sorting (decision tree) | 0.63 |

*Measured:* in 18 of the 19 reduction configurations the two languages were within 6% of each other, with no clear difference.

Counting configurations: Rust was faster in 27 of the 32 algorithm configurations and in all 7 controls, but in only 1 of the 41 for basic operations.

## 2. Does Blood outperform Rust anywhere?

**Consistently in one operation: min-max scaling, by 9 to 14%.** Alignment does not explain it, except perhaps at 100,000 rows, where aligned Rust was level. *Hypothesis:* Rust's compiler chose masked store instructions that are slow on this CPU.

The other leads are weaker evidence:

- **Matrix multiplication (10 to 46%), 1,000-element vectors (19 to 22%) and the smallest standardization (6%)** come from memory alignment. With Rust's memory aligned to 64 bytes, none of these leads remained, and Rust was clearly faster at the smallest sizes of the first two.
- **DBSCAN (4 to 7%)** is close to a tie. Both programs run almost the same number of instructions, two runs of the same Blood program differed by up to 4.5% here, and the preliminary run showed no clear difference.
- **Naive Bayes at 500,000 rows (2%)** is too small to rely on. The preliminary run pointed the other way.

## 3. How does Blood compare to pure Python?

**9 to 435 times faster.** The geometric mean over the machine learning algorithms is 78. For Rust it is 105.

![Speedup over Python](../results/figures/2_speedup_over_python.png)

Peak memory at the largest sizes was 3 to 5 times lower than Python's. Blood and Rust used about the same amount, except at medium sizes (roughly 1 to 25 MB of input), where Blood used up to 1.8 times as much. That extra matches the size of the file loader's temporary buffer.

![Peak memory](../results/figures/4_memory.png)

## 4. Which algorithms benefit most from native compilation?

- **Most:** matrix multiplication (329 to 435 times faster in Blood than in Python), 1,000-element vector operations (over 330) and standardization (up to 291). Compiled code can process several numbers at once here and the data fits in the cache.
- **Middle:** KNN, K-means, DBSCAN, PCA and the neural network, roughly 90 to 160 times.
- **Least:** the decision tree (9 to 14 times). Python's built-in sort is already compiled C code. With a sort written in Python the factor is 21 to 25.
- Reductions gain only 27 to 61 times, apart from matrix × vector. Strict left-to-right addition stops both compilers from using vector instructions.

## 5. Which algorithms are limited by memory rather than arithmetic?

Evidence: the time per input value rises as data outgrows the caches, while the processor completes fewer instructions per cycle (IPC).

| Workload (Blood) | Time per value, largest ÷ smallest size | IPC, smallest → largest |
|---|---:|---:|
| Vector add | 18 | 2.9 → 0.20 |
| Vector multiply | 19 | 2.8 → 0.20 |
| Min-max scaling | 1.8 | 3.4 → 1.3 |
| Standardization | 1.8 | 2.4 → 0.62 |
| Matrix × vector | 1.7 | 6.0 → 2.3 |
| Linear regression | 1.5 | 6.3 → 2.6 |
| DBSCAN | see note | 3.7 → 3.8 |
| Neural network | 0.4 | 4.0 → 3.6 |

- **Memory-bound at large sizes:** vector add and multiply, min-max scaling, standardization.
- **Partly:** matrix × vector, linear regression, naive Bayes, K-means.
- **Limited by arithmetic at every size:** DBSCAN, the neural network, PCA and the decision tree.

*Note:* DBSCAN's cost per value grows because it compares all pairs, not because of memory. *Caveat:* in table data the number of columns grows with the rows, which changes the cost per value by itself. Memory traffic was not measured directly.

A consequence: differences between languages shrink when memory is the limit. Blood's speed relative to Rust on naive Bayes rises from 0.8 at the two small sizes to about 1.0 at the two large ones.

## 6. How does performance scale with input size?

![Scaling](../results/figures/5_scaling.png)

- Time grows roughly in proportion to the data for the regressions, naive Bayes, K-means, PCA, the neural network and the reductions (exponents 0.8 to 1.1).
- DBSCAN grows with the square of the data (2.0), as expected from comparing all pairs.
- Matrix multiplication (1.5) and KNN (1.2) also grow faster than their input: the first does n³ work on n² values, the second gets more query rows at the larger sizes.
- The tree grows slightly faster than linearly (1.1), consistent with sorting.
- Vector add and multiply appear to grow faster than linearly (1.3) because they fall out of the caches.
- Blood and Rust scale alike: their exponents differ by 0.06 at most.

## 7. What currently limits Blood for machine learning code?

*Measured:*

1. **Bounds checks in row loops.** `out[j] += f * row[j]` keeps a check, because the compiler cannot see that both slices have the same length. Rust's `zip` avoids this. We found no slice `zip` in Blood.
2. **The standard sort is slow for small items.** It sorts row numbers, then moves the items. The decision tree took 1.9 to 2.3 times as long as in Rust, but only 6 to 7% longer with the same hand-written sort.
3. **`ln` is about twice as slow** as the C library's that Rust uses. `exp` is faster.
4. **Speed can depend on unrelated code.** After new algorithms were added, the unchanged tree ran 26 to 30% fewer instructions, and the cost of thin link-time optimisation on min-max scaling fell from 35% to 7%.

*Met while writing the code:* mutable sub-slices cannot be stored in a variable, `f64` has no `total_cmp`, and the clock offers `now_ns` and `millis` but no `micros`. There is no built-in support for matrices, so everything here is index arithmetic on flat vectors.

## 8. How much can manual optimization bring?

**Only partly answered.** Fully optimised versions of all programs (Track 2) were not written. Two smaller experiments give a first idea.

**Length hints.** Adding a line such as `let same = row[..out.len()]` before Blood's row loops saved:

| Algorithm | Time saved | Blood with hints compared with Rust |
|---|---:|---:|
| Linear regression | 35 to 40% | 0.97 to 0.98 times Rust's time |
| Neural network | 35% | 0.93 to 1.08 |
| PCA | 25 to 44% | 1.05 to 1.06 |
| Naive Bayes | 17 to 19% | 1.01 to 1.02 |
| Logistic regression | 13 to 16% | 1.6 |
| K-means | 7 to 9% | 1.01 to 1.02 |

![Length hints](../results/figures/7b_length_hints.png)

The remaining gap in logistic regression is **not fully explained**. Sharing the same `exp` and `ln` narrows it, so the library functions play a part.

**Compiler options.** Results were mixed, so no option can be recommended in general. Thin link-time optimisation cut Blood's time by 36 to 42% on linear regression and 12 to 20% on PCA, but added 7 to 11% on min-max scaling and 8% on the decision tree. Building for the exact CPU cut Rust's min-max time by 20 to 25%, but added 60% to one standardization size.

![Compiler options](../results/figures/7a_build_options.png)

## Limits of this study

- **Noise.** Variation between samples exceeded 5% in 48 of 80 configurations for Blood, 53 for Rust and 39 for Python, and reached 51% in the worst case. Medians and intervals over launches limit the effect. No outliers were removed.
- **Noisy configurations were not rerun.** The plan asked for one rerun of each. This was skipped to save time.
- **Small differences are uncertain.** A complete preliminary run gives a second look: all 42 clear differences it found appeared again in the same direction. The Blood/Rust ratio moved by less than about 8% between the runs in nine of ten basic-operation configurations (17% at worst), and by less than about 5% in nine of ten algorithm configurations. Differences smaller than that should not be quoted.
- **WSL2.** The CPU frequency could not be read or fixed.
- **One machine, one author, one version of each language.** Someone experienced in any of the three could write faster code.
- **No fresh-copy test.** The complete pipeline (`scripts/run_all.sh`) has not been run end to end.
- **Python means pure Python.** NumPy would be far faster and was only used to check results.
- **Memory** was measured once per configuration.

## Reproduce

```bash
python3 analysis/combine.py
```

```bash
python3 analysis/generate_plots.py
```

The second command needs Matplotlib. The input is `results/processed/final-*`, the length hints come from `scripts/hint_experiment.py`, and all numbers used here are in `results/processed/combined.csv`.
