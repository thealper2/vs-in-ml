# Results

The conclusions and charts are in [report.md](report.md). This file holds the detailed tables and investigations.

Sources: the runs `final-a`, `final-b1`, `final-b2` and `final-c` in `results/raw` and `results/processed`, all made with one build on 2026-12-30. Blood and Rust ran in 10 process launches, Python in 5.

## Reading the tables

- Times are medians. "Rust, aligned" is Rust with 64-byte aligned allocations.
- Rust / Blood above 1 means Blood was faster. `~` marks ratios without a clear difference: the interval includes 1, or the gap is below the noise floor.
- The noise floor comes from timing identical binaries against each other.

| Run | Content | Noise floor | Duration |
|---|---|---:|---:|
| `final-a` | Basic operations | 5.1% | 35 min |
| `final-b1` | Regressions, KNN | 2.1% | 18 min |
| `final-b2` | K-means, naive Bayes, tree | 1.3% | 32 min |
| `final-c` | PCA, DBSCAN, neural network | 2.4% | 27 min |

The floor is the 95th percentile of these differences, so single ones can be larger: 4.5% for DBSCAN at 10,000 rows, and 6.7% for vector add at 10 million.

## Basic operations

| Algorithm | Data | Blood | Rust | Rust, aligned | Python | Rust / Blood (95% interval) | Python / Blood |
|---|---|---:|---:|---:|---:|---:|---:|
| Vector add | 1,000 | 79.1 ns | 96.6 ns | 66.3 ns | 27.3 µs | 1.22 (1.19 to 2.07) | 344 |
|  | 10,000 | 1.70 µs | 1.70 µs | 1.76 µs | 279 µs | 1.00 (0.98 to 1.04) ~ | 164 |
|  | 100,000 | 20.8 µs | 21.3 µs | 21.1 µs | 2.93 ms | 1.02 (0.98 to 1.06) ~ | 140 |
|  | 1,000,000 | 1.07 ms | 1.07 ms | 1.10 ms | 43.2 ms | 1.00 (0.87 to 1.09) ~ | 40 |
|  | 10,000,000 | 14.1 ms | 13.7 ms | 15.1 ms | 653 ms | 0.97 (0.89 to 1.05) ~ | 46 |
| Vector multiply | 1,000 | 78.6 ns | 93.5 ns | 66.8 ns | 26.2 µs | 1.19 (1.15 to 1.24) | 334 |
|  | 10,000 | 1.68 µs | 1.72 µs | 1.75 µs | 259 µs | 1.02 (1.00 to 1.04) ~ | 154 |
|  | 100,000 | 20.8 µs | 21.6 µs | 20.7 µs | 2.88 ms | 1.04 (1.00 to 1.10) ~ | 138 |
|  | 1,000,000 | 1.03 ms | 1.00 ms | 1.04 ms | 44.0 ms | 0.97 (0.74 to 1.23) ~ | 43 |
|  | 10,000,000 | 14.6 ms | 14.5 ms | 15.0 ms | 640 ms | 1.00 (0.91 to 1.06) ~ | 44 |
| Matrix multiply | 64 x 64 | 21.2 µs | 28.7 µs | 18.2 µs | 8.40 ms | 1.35 (1.33 to 1.38) | 396 |
|  | 128 x 128 | 147 µs | 214 µs | 139 µs | 64.0 ms | 1.46 (1.42 to 1.49) | 435 |
|  | 256 x 256 | 1.20 ms | 1.56 ms | 1.19 ms | 503 ms | 1.29 (1.23 to 1.35) | 419 |
|  | 512 x 512 | 12.1 ms | 13.4 ms | 11.7 ms | 3.99 s | 1.10 (1.01 to 1.17) | 329 |
| Dot product | 1,000 | 633 ns | 628 ns | 628 ns | 24.6 µs | 0.99 (0.98 to 1.01) ~ | 39 |
|  | 10,000 | 6.64 µs | 6.60 µs | 6.61 µs | 250 µs | 0.99 (0.98 to 1.01) ~ | 38 |
|  | 100,000 | 67.3 µs | 67.0 µs | 66.7 µs | 2.39 ms | 1.00 (0.97 to 1.02) ~ | 35 |
|  | 1,000,000 | 721 µs | 742 µs | 736 µs | 25.5 ms | 1.03 (1.01 to 1.05) ~ | 35 |
|  | 10,000,000 | 8.36 ms | 8.26 ms | 8.38 ms | 246 ms | 0.99 (0.94 to 1.05) ~ | 29 |
| Euclidean distance | 1,000 | 640 ns | 636 ns | 643 ns | 39.1 µs | 0.99 (0.98 to 1.02) ~ | 61 |
|  | 10,000 | 6.67 µs | 6.59 µs | 6.62 µs | 408 µs | 0.99 (0.96 to 1.02) ~ | 61 |
|  | 100,000 | 66.9 µs | 67.2 µs | 67.2 µs | 3.80 ms | 1.01 (0.98 to 1.03) ~ | 57 |
|  | 1,000,000 | 721 µs | 723 µs | 726 µs | 37.6 ms | 1.00 (0.98 to 1.02) ~ | 52 |
|  | 10,000,000 | 8.54 ms | 8.19 ms | 8.53 ms | 379 ms | 0.96 (0.90 to 1.06) ~ | 44 |
| Mean and variance | 1,000 | 1.30 µs | 1.32 µs | 1.30 µs | 41.9 µs | 1.02 (0.98 to 1.05) ~ | 32 |
|  | 10,000 | 13.1 µs | 13.2 µs | 13.2 µs | 423 µs | 1.01 (0.98 to 1.03) ~ | 32 |
|  | 100,000 | 135 µs | 135 µs | 133 µs | 4.42 ms | 1.00 (0.97 to 1.03) ~ | 33 |
|  | 1,000,000 | 1.35 ms | 1.34 ms | 1.34 ms | 41.8 ms | 1.00 (0.98 to 1.01) ~ | 31 |
|  | 10,000,000 | 15.4 ms | 14.5 ms | 14.2 ms | 422 ms | 0.94 (0.90 to 1.02) ~ | 27 |
| Matrix x vector | 1,000 x 8 | 2.03 µs | 1.80 µs | 1.80 µs | 328 µs | 0.89 (0.87 to 0.91) | 162 |
|  | 10,000 x 16 | 42.2 µs | 41.7 µs | 40.7 µs | 5.24 ms | 0.99 (0.93 to 1.05) ~ | 124 |
|  | 100,000 x 32 | 1.39 ms | 1.38 ms | 1.30 ms | 93.8 ms | 0.99 (0.92 to 1.09) ~ | 67 |
|  | 500,000 x 32 | 6.97 ms | 6.64 ms | 6.50 ms | 471 ms | 0.95 (0.90 to 1.01) ~ | 68 |
| Min-max scaling | 1,000 x 8 | 7.46 µs | 8.50 µs | 8.44 µs | 875 µs | 1.14 (1.12 to 1.16) | 117 |
|  | 10,000 x 16 | 141 µs | 159 µs | 156 µs | 22.7 ms | 1.12 (1.11 to 1.13) | 161 |
|  | 100,000 x 32 | 5.47 ms | 5.98 ms | 5.50 ms | 644 ms | 1.09 (1.03 to 1.15) | 118 |
|  | 500,000 x 32 | 27.0 ms | 29.8 ms | 29.3 ms | 3.74 s | 1.10 (1.05 to 1.16) | 138 |
| Standardization | 1,000 x 8 | 8.26 µs | 8.78 µs | 7.94 µs | 1.48 ms | 1.06 (1.04 to 1.08) | 180 |
|  | 10,000 x 16 | 108 µs | 109 µs | 105 µs | 31.5 ms | 1.01 (0.98 to 1.03) ~ | 291 |
|  | 100,000 x 32 | 5.81 ms | 5.83 ms | 5.60 ms | 796 ms | 1.00 (0.92 to 1.09) ~ | 137 |
|  | 500,000 x 32 | 29.1 ms | 29.1 ms | 28.7 ms | 4.66 s | 1.00 (0.93 to 1.07) ~ | 160 |

### Memory alignment explains the matrix result

- The hot loops of the Rust and Blood matrix multiply are the same AVX2 instruction sequence.
- Rust's system allocator returned every tested buffer 16 bytes past a 64-byte cache line. Blood's buffers varied; its 64 x 64 input size landed 32 bytes past one.
- With aligned buffers, Rust is clearly faster than Blood at 64 and 128, and there is no clear difference at 256 and 512.
- The same holds for adding and multiplying 1,000 elements, where aligned Rust took 15 to 16% less time than Blood. For the smallest standardization no clear difference is left.

This is a real effect for users of the default allocators, but it is not evidence that Blood generates faster code.

### Min-max

Aligned allocation changes Rust's time clearly only at 100,000 rows, where it removes Blood's lead. At the other sizes Blood stays 8 to 13% faster. Rust's compiler vectorised the min/max search with masked stores (`vmaskmovpd`), while Blood's stayed scalar.

*Hypothesis:* masked stores are slow on this CPU. Consistent with it, Rust built for the native CPU, which can use AVX-512 masks, took 20 to 25% less time. Not tested directly.

## Regressions and KNN

| Algorithm | Data | Blood | Rust | Rust, aligned | Python | Rust / Blood (95% interval) | Python / Blood |
|---|---|---:|---:|---:|---:|---:|---:|
| Linear regression | 1,000 x 8 | 48.6 µs | 33.3 µs | 31.4 µs | 6.92 ms | 0.68 (0.67 to 0.70) | 143 |
|  | 10,000 x 16 | 1.02 ms | 659 µs | 646 µs | 115 ms | 0.65 (0.63 to 0.67) | 113 |
|  | 100,000 x 32 | 28.6 ms | 17.8 ms | 17.2 ms | 2.09 s | 0.62 (0.58 to 0.64) | 73 |
|  | 500,000 x 32 | 148 ms | 90.3 ms | 82.6 ms | 9.96 s | 0.61 (0.60 to 0.64) | 67 |
| Logistic regression | 1,000 x 8 | 256 µs | 133 µs | 132 µs | 8.03 ms | 0.52 (0.50 to 0.53) | 31 |
|  | 10,000 x 16 | 3.26 ms | 1.83 ms | 1.83 ms | 122 ms | 0.56 (0.56 to 0.57) | 37 |
|  | 100,000 x 32 | 46.1 ms | 33.5 ms | 33.2 ms | 2.36 s | 0.73 (0.70 to 0.76) | 51 |
|  | 500,000 x 32 | 228 ms | 169 ms | 168 ms | 11.0 s | 0.74 (0.72 to 0.76) | 48 |
| Logistic, shared `exp` and `ln` | 1,000 x 8 | 388 µs | 309 µs | 311 µs | 16.6 ms | 0.79 (0.77 to 0.81) | 43 |
|  | 10,000 x 16 | 4.94 ms | 4.42 ms | 4.43 ms | 237 ms | 0.89 (0.88 to 0.91) | 48 |
|  | 100,000 x 32 | 64.5 ms | 60.1 ms | 59.1 ms | 3.32 s | 0.93 (0.91 to 0.96) | 51 |
| KNN | 1,000 x 8 | 603 µs | 573 µs | 575 µs | 89.0 ms | 0.95 (0.93 to 0.98) | 147 |
|  | 5,000 x 16 | 14.8 ms | 14.3 ms | 14.0 ms | 1.87 s | 0.97 (0.95 to 0.99) | 127 |
|  | 20,000 x 16 | 55.8 ms | 53.8 ms | 54.6 ms | 7.56 s | 0.96 (0.94 to 0.99) | 136 |

### Linear regression: the gap comes from how the loop is written

The gradient update `g[j] += error * row[j]` is an index loop in Blood and a `zip` in Rust. Blood has no slice `zip` that we found, and its compiler could not prove that `row` is as long as `g`, so a bounds check stayed in the loop. The vectorised loop then has to leave 1 to 16 elements for a scalar loop. With 8 or 16 columns no element is handled by vector instructions; with 32, half are.

A diagnostic from the preliminary stage, with scratch copies (8 launches x 5 samples, not stored in `results/raw`) separates the causes:

| Build | 1,000 x 8 | 10,000 x 16 | 100,000 x 32 |
|---|---:|---:|---:|
| Blood, as benchmarked | 52 µs | 1.11 ms | 35.4 ms |
| Rust rewritten with index loops | 53 µs | 1.07 ms | 34.5 ms |
| Blood plus one line, `let same = row[..out.len()]` | 34 µs | 0.72 ms | 23.6 ms |
| Rust, as benchmarked (`zip`) | 35 µs | 0.74 ms | 24.1 ms |

Written the same way, the two languages perform the same. The practical difference is that Rust's usual style avoids the check, while Blood's needs a hint or thin LTO: Blood with `--lto thin` took 36% less time at 10,000 x 16 and 42% less at 500,000 x 32.

The benchmarked Blood code was **not** changed. Removing bounds checks belongs to Track 2.

### Logistic regression: mostly the standard library

- With the same hand-written `exp` and `ln` in both languages, the ratio at 10,000 x 16 moves from 0.56 to 0.89.
- Timed alone, Blood's `ln` took about 6.3 ns and glibc's about 3.4 ns per call. Blood's `exp` was faster, about 2.3 ns against 3.9 ns.
- The bounds check described above also applies here.
- *Not fully explained:* with length hints, Blood still took 1.6 times as long as Rust. The isolated `exp` and `ln` timings account for only a small part of that.

### KNN

Rust was 3 to 5% faster. Most of the time goes into the distance sum, which neither compiler may vectorise.

## K-means, naive Bayes, decision tree

| Algorithm | Data | Blood | Rust | Rust, aligned | Python | Rust / Blood (95% interval) | Python / Blood |
|---|---|---:|---:|---:|---:|---:|---:|
| K-means | 1,000 x 8 | 266 µs | 236 µs | 232 µs | 41.8 ms | 0.89 (0.87 to 0.90) | 157 |
|  | 10,000 x 16 | 5.20 ms | 4.75 ms | 4.69 ms | 712 ms | 0.91 (0.89 to 0.93) | 137 |
|  | 100,000 x 32 | 114 ms | 108 ms | 109 ms | 12.5 s | 0.95 (0.94 to 0.96) | 110 |
|  | 500,000 x 32 | 562 ms | 542 ms | 545 ms | 62.1 s | 0.96 (0.95 to 0.98) | 111 |
| Gaussian naive Bayes | 1,000 x 8 | 25.5 µs | 20.8 µs | 20.3 µs | 2.19 ms | 0.81 (0.80 to 0.84) | 86 |
|  | 10,000 x 16 | 498 µs | 392 µs | 379 µs | 36.9 ms | 0.79 (0.77 to 0.80) | 74 |
|  | 100,000 x 32 | 10.1 ms | 9.93 ms | 9.76 ms | 738 ms | 0.98 (0.96 to 1.03) ~ | 73 |
|  | 500,000 x 32 | 48.2 ms | 49.2 ms | 49.6 ms | 3.52 s | 1.02 (1.00 to 1.04) | 73 |
| Decision tree, standard sort | 1,000 x 8 | 2.30 ms | 1.22 ms | 1.20 ms | 20.6 ms | 0.53 (0.51 to 0.54) | 9 |
|  | 10,000 x 16 | 67.8 ms | 32.1 ms | 31.0 ms | 712 ms | 0.47 (0.46 to 0.48) | 10 |
|  | 50,000 x 16 | 429 ms | 189 ms | 184 ms | 6.07 s | 0.44 (0.43 to 0.45) | 14 |
| Decision tree, shared merge sort | 1,000 x 8 | 2.26 ms | 2.12 ms | 2.08 ms | 48.1 ms | 0.94 (0.93 to 0.95) | 21 |
|  | 10,000 x 16 | 71.9 ms | 67.9 ms | 65.6 ms | 1.83 s | 0.94 (0.91 to 0.96) | 25 |

### Decision tree: the standard sort decides

The tree sorts every feature at every node. When all languages run the same hand-written merge sort, Rust is 6% faster. With each language's own stable sort, Rust takes about half of Blood's time (44 to 53%).

- Blood's `sort_by` sorts a separate array of row numbers for more than a small number of items, and moves the items afterwards. This is documented in its source. Every comparison then has to look its items up through those numbers.
- Per call at 10,000 x 16, Blood executed 668 million instructions and Rust 417 million. Branch misses were similar (1.8 and 1.9 million).
- *Hypothesis:* the indirect lookups cause most of the extra work for these small 16-byte items. For large items the same design may be an advantage. Neither was tested.
- In a preliminary scratch copy at depth 6, Blood's `sort_unstable_by` took 48 ms instead of 63 ms and gave the same tree. Rust took 26 ms with its stable sort.
- **Blood's result depends on the rest of the program.** While the project grew, the unchanged tree code ran 26 to 30% fewer instructions in Blood after the phase C code was added (740 to 525 million at 10,000 x 16, depth 6). Rust's count did not change. A different inlining decision is the likely cause *(hypothesis)*. The other 113 comparisons of old and new builds, on data up to 1.6 million values, stayed within 2%.
- Python's tree uses a built-in sort written in C, which is why its gap is the smallest.

### Naive Bayes and K-means: mostly the bounds check again

These gaps are below the 1.5x limit that requires an investigation, but the cause found for linear regression was quick to test. Scratch copies of the Blood code with equal-length hints (8 launches x 5 samples, K-means still with 5 iterations, not stored in `results/raw`):

| | Blood | Blood with hints | Rust |
|---|---:|---:|---:|
| Naive Bayes 1,000 x 8 | 27.0 µs | 22.0 µs | 21.1 µs |
| Naive Bayes 10,000 x 16 | 512 µs | 411 µs | 403 µs |
| K-means 1,000 x 8 | 137 µs | 130 µs | 125 µs |
| K-means 10,000 x 16 | 2.68 ms | 2.51 ms | 2.45 ms |

The hints remove most of the gap. The benchmarked code was not changed.

## PCA, DBSCAN, neural network

| Algorithm | Data | Blood | Rust | Rust, aligned | Python | Rust / Blood (95% interval) | Python / Blood |
|---|---|---:|---:|---:|---:|---:|---:|
| PCA | 1,000 x 8 | 50.1 µs | 35.5 µs | 35.4 µs | 5.61 ms | 0.71 (0.69 to 0.73) | 112 |
|  | 10,000 x 16 | 1.13 ms | 592 µs | 607 µs | 116 ms | 0.52 (0.52 to 0.54) | 102 |
|  | 100,000 x 32 | 24.0 ms | 15.0 ms | 14.9 ms | 2.90 s | 0.62 (0.61 to 0.64) | 120 |
|  | 500,000 x 32 | 120 ms | 82.2 ms | 82.3 ms | 14.5 s | 0.68 (0.66 to 0.74) | 121 |
| DBSCAN | 1,000 x 8 | 2.87 ms | 3.04 ms | 2.99 ms | 443 ms | 1.06 (1.03 to 1.07) | 155 |
|  | 5,000 x 8 | 74.2 ms | 77.2 ms | 76.0 ms | 11.0 s | 1.04 (1.02 to 1.08) | 149 |
|  | 10,000 x 8 | 298 ms | 318 ms | 315 ms | 44.5 s | 1.07 (1.01 to 1.11) | 149 |
| Neural network | 1,000 x 8 | 847 µs | 523 µs | 498 µs | 81.4 ms | 0.62 (0.60 to 0.63) | 96 |
|  | 10,000 x 16 | 10.3 ms | 6.96 ms | 6.50 ms | 933 ms | 0.68 (0.66 to 0.69) | 91 |
|  | 100,000 x 32 | 127 ms | 99.2 ms | 90.6 ms | 12.2 s | 0.78 (0.76 to 0.81) | 96 |
| Neural network, shared `exp` and `ln` | 1,000 x 8 | 833 µs | 551 µs | 511 µs | 83.8 ms | 0.66 (0.64 to 0.68) | 101 |
|  | 10,000 x 16 | 9.48 ms | 7.13 ms | 6.75 ms | 965 ms | 0.75 (0.74 to 0.77) | 102 |

### PCA and the neural network: the same bounds check

Both spend most of their time in the row update `out += factor * row`, the loop already found in linear regression. A diagnostic with scratch copies (8 launches x 5 samples, not stored in `results/raw`), in ms:

| Build | PCA 1,000 x 8 | PCA 10,000 x 16 | PCA 100,000 x 32 | Network 1,000 x 8 | Network 10,000 x 16 |
|---|---:|---:|---:|---:|---:|
| Blood, as benchmarked | 0.052 | 1.19 | 25.0 | 0.88 | 10.6 |
| Rust with that one loop indexed | 0.043 | 0.86 | 20.6 | 0.74 | 8.9 |
| Blood with a length hint in that loop | 0.040 | 0.71 | 16.0 | 0.58 | 6.6 |
| Blood with hints in all row loops | 0.038 | 0.63 | 15.4 | 0.56 | 6.7 |
| Rust, as benchmarked (`zip`) | 0.037 | 0.63 | 15.6 | 0.53 | 7.3 |

- With hints, Blood reaches Rust's speed on PCA. On the network it is between 7% slower and 8% faster.
- The faster case is not evidence for Blood: Rust with aligned allocations took 6.8 ms there, the same as Blood with hints.
- The library's `exp` and `ln` matter little here. They are called once per row, next to about 1,000 or more multiplications.
- The benchmarked Blood code was not changed. That belongs to Track 2.

### DBSCAN: close to a tie

Nearly all the time goes into one distance loop that neither compiler may vectorise. The two programs execute almost the same number of instructions (5.13 and 5.16 billion at 10,000 rows). Blood was 4 to 7% faster in the final run and 1 to 4% in the preliminary one, which was not a clear difference. Against aligned Rust, only the lead at 1,000 rows stays clear.

## Controls

Time against the default build of the same language. The main clear differences are listed; all are in `ratios.csv` of each run. LTO, native CPU and plain `cargo` were measured at two sizes per algorithm.

- **LLVM version (Rust on LLVM 18):** 56% longer on linear regression with 8 columns, 19 to 23% longer on the logistic variants there, 24% on the smallest min-max, 11 to 22% on PCA, 4 to 7% on the decision tree. It was 3 to 8% *shorter* on the neural network.
- **Overflow checks (Rust):** 4 to 9% longer on PCA up to 100,000 rows, 4% on two logistic configurations, no clear cost in the basic operations.
- **Aligned allocation (Rust):** 13 to 37% shorter on matrix multiply, about 30% on 1,000-element vectors, 5 to 9% on the neural network, 8% or less elsewhere, apart from 10% on the smallest standardization.
- **Thin LTO, Blood:** 36 to 42% shorter on linear regression, 12 to 20% on PCA, 9 to 14% on logistic regression, 11% on the network, 13% on the 64 x 64 matrix product. Longer by 7 to 11% on min-max, 7 to 8% on the trees and 6% on the shared-function network.
- **Thin LTO, Rust:** between 6% shorter and 8% longer.
- **Native CPU, Blood:** 45% *longer* on the largest PCA, 36% longer on the shared-function logistic regression, 10 to 23% longer on matrix multiply. 8% shorter on the network. Not investigated.
- **Native CPU, Rust:** 60% *longer* on standardization at 10,000 rows, 46% longer on the 64 x 64 matrix product, 20 to 25% shorter on min-max.
- **Plain `cargo build --release` (no AVX2):** 20 to 39% longer on the two regressions, 22 to 57% on matrix multiply, 42% on standardization at 10,000 rows, but 15% shorter on the largest min-max.

## Build time, startup, memory

| | Blood | Rust | Python |
|---|---:|---:|---:|
| Clean build of the finished project (median of 5) | 1.97 s | 1.98 s | none |
| Process start to exit, doing nothing (median of 80) | 2.6 ms | 2.8 ms | 37 ms |

An early build with only the basic operations took 1.67 s in Blood and 0.95 s in Rust. Rust on LLVM 18 needed 2.18 s for the finished project.

Peak memory while the algorithm runs, inputs included (one run each):

| | Blood | Rust | Python |
|---|---:|---:|---:|
| Vector add, 10 million elements | 231 MiB | 232 MiB | 1,161 MiB |
| Min-max, 100,000 x 32 | 76 MiB | 51 MiB | 273 MiB |
| Min-max, 500,000 x 32 | 246 MiB | 247 MiB | 1,311 MiB |

The gap at 100,000 rows matches the size of the loader's file buffer, which Blood apparently kept after freeing it. At 500,000 rows there was no gap.

## The preliminary runs

Each algorithm was first measured right after it was written (`phase-*` in `results/raw`). Those runs used different builds of the growing program, and their basic operations used shorter samples. They are kept, but the tables above do not use them. Compared with the final runs:

- All 42 clear differences between Blood and Rust appeared again, in the same direction. The final runs found 8 more, all of 11% or less.
- The Blood/Rust ratio changed by 2.2% (median) for basic operations and 1.1% for the algorithms. The largest change was 17%, for the Euclidean distance of 10 million elements.
- Thin LTO made Blood's min-max at 10,000 rows 35% slower in the preliminary build and 7% slower in the final one.
- Python's decision tree was 13 to 19% faster in the final runs, with the same instruction count. Several preliminary launches were slow.
- **Correction made on the way:** `phase-b2-prelim` measured K-means with 5 iterations and without the 500,000-row size, and trees of depth 6. The plan says 10 iterations, four sizes and depth 8. The final runs use the planned settings.

## Known weaknesses

1. Variation above 5% remains in 48 (Blood), 53 (Rust) and 39 (Python) of 80 configurations. The plan's single rerun of those was skipped.
2. For adding 1,000 elements, two of Rust's ten launches took about 2.5 times as long as the others. The cause was not investigated. The median is not affected, but the interval is wide.
3. The diagnostics quoted from scratch copies were made at the preliminary stage and are not stored in `results/raw`. The length hints were measured again with the final build (`results/raw/hints.json`).
