# Implementation plan

Status: **awaiting approval**. No benchmark code has been written yet. See [environment.md](environment.md) for the machine and toolchains.

Numbers marked *probe* come from throwaway feasibility programs, with few runs on a machine that was not idle. They are not results and must not be published.

## 1. Fairness problems and how each is handled

### Critical: these could reverse a conclusion

| # | Problem | Evidence | Handling |
|---|---|---|---|
| F1 | **Different LLVM versions.** Blood uses the system Clang 18; Rust 1.101 bundles LLVM 23. A gap could come from LLVM, not the language. | `rustc -vV`, `clang --version` | Primary comparison uses both as installed. Add a control: an older Rust release built on LLVM 18, installed beside the current one. |
| F2 | **Different default CPU targets.** Blood defaults to `x86-64-v3` (AVX2); Rust defaults to baseline x86-64 (SSE2). | Blood IR flags | Build both for `x86-64-v3`. Report Rust's untuned default separately. |
| F3 | **Different overflow checks.** Blood release keeps them; Rust release drops them. | `blood guide perf` | Primary Rust uses its normal release setting. Always report a second Rust build with `overflow-checks=yes` beside it. |
| F4 | **`exp` and `ln` are different code.** Blood inlines its own `exp`; Rust and Python call glibc's. | *Probe:* about 10 µs vs 16 µs for 4,096 calls, while dot product was about equal. Disassembly confirms the cause | Track 1 uses each standard library. Add a control in which all three use the same hand-written `exp`/`ln`. This affects logistic regression, Naive Bayes and MLP. |
| F5 | **Python built-ins are C code.** `sum`, `math.sumprod` and `math.dist` would not measure Python. `sum` on floats is also a *different algorithm* since 3.12 (compensated summation). | *Probe:* `sum` was about 5x faster than a loop, and its last digit differed | Ban them in Python kernels. Allow only scalar `math.sqrt`, `math.exp` and `math.log`. |

### Important: these add bias or noise

| # | Problem | Handling |
|---|---|---|
| F6 | WSL2 is a virtual machine. Windows can take the core at any time, and CPU frequency is invisible. *Probe:* 4–6% variation between runs. | Pin to one core, interleave languages in random order, use several process launches, and record instruction counts as a noise-resistant second metric. Do not claim differences below the measured noise. |
| F7 | Sorting differs by standard library. Python's sort is C code. | Decision tree uses the standard sort in Track 1, plus a control with the same hand-written merge sort. Ties break by index everywhere. |
| F8 | Floating-point fusing (FMA) changes results. | Off in all three. Blood and Rust do not fuse by default. |
| F9 | "Idiomatic" depends on the author. One author with more Rust than Blood experience could favour Rust. | Fixed rules: Rust passes Clippy, Blood passes `blood lint`. For any Blood/Rust gap above 1.5x, inspect the assembly before reporting it. |
| F10 | Compilers may delete or precompute work. | Pass inputs and outputs through `black_box`, and checksum every output. |
| F11 | Blood caches builds and test verdicts. | Use an empty cache directory for compile timing. Check correctness with an external comparator, not only `blood test`. |
| F12 | Python stores numbers as separate objects, so its memory use differs by design. | Report it as a finding. Track 1 Python uses lists of row lists; Rust and Blood use flat row-major vectors. |
| F13 | Iterative algorithms may stop after different numbers of steps. | Benchmarks use a fixed iteration count. Convergence is tested separately. |

## 2. Architecture

One command-line program per language with the **same interface**, driven by one Python script that uses only the standard library.

```
<program> --algo NAME --data DIR --params k=v,... --warmup W --reps R --inner I --mode bench|verify
```

- `bench` prints one JSON line with the raw time of every repetition, load time and output checksum.
- `verify` writes the full output (parameters, losses, labels) to a binary file for comparison.
- The kernel functions contain no I/O, no timing and no printing.

**Who measures what**

| Metric | Measured by |
|---|---|
| Algorithm time | The program itself, with the monotonic clock. Rust and Python use `CLOCK_MONOTONIC`; Blood uses `std.perf.now_ns` |
| CPU time, peak memory, end-to-end time | The driver, the same way for all three (`wait4`) |
| Memory used by the algorithm | Peak memory of a normal run minus a load-only run |
| Instructions, cycles, cache misses | The driver, through `perf_event_open` |
| Startup time | A run that does nothing |
| Compile time | Clean builds with empty caches |

**CPU utilisation:** average is CPU time divided by wall time. For a pinned single-threaded program both average and peak should be near 100%, so this mainly checks that nothing else interfered.

**Repository:** the layout from your brief, with `/home/alper/vs-in-ml` as the root. Blood gets `blood/package.blood` plus one source file per algorithm.

**Data format:** a small header (magic, version, type, rows, columns) followed by little-endian `f64`, row-major. Labels are `u64`. `datasets/generate.py` uses only the Python standard library and writes a SHA-256 manifest. All arithmetic is `f64`.

**Random numbers inside algorithms:** the same SplitMix64 generator, written in all three languages. MLP starting weights come from the dataset files.

## 3. Build variants

| ID | Build | Purpose |
|---|---|---|
| **B0** | Blood default release (`x86-64-v3`, LLVM 18) | **Primary** |
| **R0** | Rust 1.101, `opt-level=3`, `codegen-units=1`, `x86-64-v3` | **Primary** |
| **P0** | CPython 3.12.3 | **Primary** |
| R1 | R0 with overflow checks | Same safety checks as Blood |
| R2 | R0 on an older Rust with LLVM 18 | Same LLVM major version as Blood |
| R3 | Plain `cargo build --release` | What an untuned Rust user gets |
| B1 / R4 | `native` CPU target | AVX-512 effect |
| B2 / R5 | Thin LTO | Link-time optimisation effect |

B0, R0 and P0 are the headline. The rest explain it, and get their own charts.

## 4. Algorithms and sizes

Feature counts follow your table (8, 16, 32, 32). The largest sizes are limited by pure Python; estimates use the probe's 30–70 ns per inner operation.

| Algorithm | Fixed settings | Sizes | Python at the largest size |
|---|---|---|---|
| Vector operations, distance | – | 1k, 10k, 100k, 1M, 10M elements | under 1 s |
| Matrix × matrix | i-k-j loop order | 64, 128, 256, 512 | ~10 s |
| Matrix × vector, min-max, z-score | – | S, M, L, XL | a few seconds |
| Linear regression | 10 iterations | S, M, L, XL | ~10 s |
| Logistic regression | 10 iterations | S, M, L, XL | ~10 s |
| KNN | k = 5, brute force | 1k, 5k, 20k train; up to 500 test | ~6 s |
| K-Means | 8 clusters, 10 iterations | S, M, L, XL | ~51 s |
| Gaussian Naive Bayes | 2 classes | S, M, L, XL | ~3 s |
| Decision tree | depth 8, min leaf 5 | 1k, 10k, 50k | ~3 s |
| PCA | cyclic Jacobi, 4 components | S, M, L, XL | ~9 s |
| DBSCAN | brute force | 1k, 5k, 10k × 8 | ~32 s |
| MLP | hidden layers 32 and 16, batch 32, 1 epoch | 1k, 10k, 100k | ~37 s |

These sizes run from inside L1 cache to well beyond L3, which is needed to separate arithmetic limits from memory limits.

## 5. Measurement protocol

- **Rust and Blood:** 10 process launches × 10 measured repetitions, after warm-up. Kernels under 1 ms are batched until each sample lasts at least 10 ms.
- **Python:** 5 launches × 2 measured repetitions, with 1 warm-up each. That gives 10 samples at every size.
- **Statistics:** median, mean, min, max, standard deviation, coefficient of variation and 95th percentile (only with 20+ samples). The 95% confidence intervals are bootstrapped **over launches**, because repetitions within one launch are not independent.
- **Noise rule:** configurations above 5% variation are flagged and rerun once. Both runs are kept. No outliers are removed.
- **Claim rule:** "A is faster than B" requires a confidence interval for the ratio that excludes 1 *and* a gap larger than the noise measured by comparing a program with itself.

## 6. Correctness gate

A benchmark is refused unless its `verify` output passed for that exact build and dataset.

1. **Known answers:** tiny hand-computed cases in each language's own tests.
2. **Across languages:** Rust, Blood and Python outputs are compared. Kernels using only `+ - * / sqrt` in the same order should match bit for bit; others use a relative tolerance of 1e-9 (looser only with a written reason). Labels must match exactly.
3. **Independent reference:** small cases checked against NumPy (or scikit-learn if `~/venv` has it). Used only in tests, never timed.

Sign and ordering rules (PCA vector signs, cluster numbering, KNN ties) are fixed in `docs/algorithms.md` before any code is written.

## 7. Track 2: optimised versions

Starts only after Track 1 results are frozen. Each optimisation is applied to **both** Rust and Blood, one at a time, with its individual effect recorded: cache blocking, column layout, bounds-check removal by slicing, fewer allocations, and explicit 4-wide SIMD.

Stable Rust has no portable SIMD in `std`, so Rust would use `std::arch` intrinsics, while Blood has `std.simd`. That is an ease-of-use finding as well as a speed one. Python gets only pure-Python improvements. NumPy stays in its own category.

## 8. Steps and checkpoints

| Step | Output | Done when |
|---|---|---|
| 2. Infrastructure | Generator, three program shells, driver, comparator | A no-op kernel runs in all three; a program compared with itself shows no difference |
| 3. Numerical operations | 9 kernels × 3 languages | All verified; preliminary numbers for your review |
| 4. First ML algorithms | Linear, logistic, KNN | All verified |
| 5. Remaining ML | K-Means, Naive Bayes, tree | All verified |
| 6. Advanced | PCA, DBSCAN, MLP | All verified |
| 7. Optimisation | Track 2 | Effect of each change recorded |
| 8. Analysis | Charts and `docs/results.md` | All eight research questions answered, or marked inconclusive |
| 9. Reproduction | Fresh clone, full rerun | New medians fall within the stated noise |

The primary Python runs need about an hour of machine time in total. Rust and Blood add less per build, but there are several builds.

## 9. What this study will not be able to say

- Which language is "faster" in general. It covers 18 workloads, one CPU and one Blood pre-alpha version.
- Bare-metal performance. WSL2 adds noise, and rerunning on native Linux would strengthen a publication.
- Anything about Blood's published claims directly. Those cover text search, JSON, compression and similar work, not numerical computing.
