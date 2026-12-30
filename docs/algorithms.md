# Algorithms

Rules shared by all languages: `f64` only, the same operations in the same order, no fused multiply-add. Outputs must be **bit-identical** in every language and build variant. The only exceptions are `logreg` and `mlp`, because they call each standard library's own `exp` and `ln`; they get a relative tolerance of 1e-9.

## Phase A: numerical operations

`n` is the number of elements or rows, `d` the number of columns.

| Name | Definition | Time | Extra space | Notes |
|---|---|---|---|---|
| `vec_add` | `c[i] = a[i] + b[i]` | O(n) | O(n) output | |
| `vec_mul` | `c[i] = a[i] * b[i]` | O(n) | O(n) output | |
| `dot` | sum of `a[i] * b[i]` | O(n) | O(1) | Left to right, starting at 0 |
| `moments` | sum, mean, population variance | O(n) | O(1) | Two passes; variance divides by n |
| `euclidean` | square root of the sum of `(a[i] - b[i])²` | O(n) | O(1) | |
| `matmul` | `C = A B` | O(n³) | O(n²) output | i-k-j loop order, no blocking |
| `matvec` | `y = X w` | O(nd) | O(n) output | One dot product per row |
| `min_max` | `(x - min) / (max - min)` per column | O(nd) | O(nd) output | Constant columns give 0 |
| `standardize` | `(x - mean) / std` per column | O(nd) | O(nd) output | Population deviation; constant columns give 0 |

Reductions add strictly left to right. Compilers may not reorder floating-point sums, so `dot`, `moments`, `euclidean` and `matvec` cannot be vectorised as written in Rust or Blood. Relaxing that is a Track 2 topic.

## Phase B, part 1: first machine learning algorithms

`n` rows, `d` columns, `t` iterations, `q` query rows.

### Linear regression (`linreg`)

Model `p = x·w + b`, loss `L = (1/n) Σ (p - y)²`, full-batch gradient descent from zero:

`w ← w - η (2/n) Σ (p - y) x` and `b ← b - η (2/n) Σ (p - y)`

- Time O(t n d), extra space O(d + t). One pass over the data per iteration.
- Benchmark settings: η = 0.1, 10 iterations.
- Output: weights, bias, and the loss before each update.

### Logistic regression (`logreg`, `logreg_shared`)

Model `p = 1 / (1 + exp(-(x·w + b)))`, binary cross-entropy loss, full-batch gradient descent from zero with gradient `(1/n) Σ (p - y) x`.

- Time O(t n d) plus one `exp` and one `ln` per row and iteration. Extra space O(d + t).
- The probability given to `ln` is kept at 1e-15 or above.
- Benchmark settings: η = 0.5, 10 iterations.
- `logreg` uses the standard library's `exp` and `ln`. `logreg_shared` is a control in which all three languages run the same hand-written versions (`shared_math`): a degree-13 polynomial for `exp` and a 12-term series for `ln`.

### K-nearest neighbours (`knn`)

Brute force: compare every query with every training row, keep the `k` nearest in a small sorted list, then take a majority vote.

- Time O(q n d), extra space O(k) per query.
- Rows are ranked by squared distance. The square root would not change the order.
- Equal distances prefer the earlier training row. Equal votes prefer the smaller class.
- Benchmark settings: k = 5, 4 classes, 200 or 500 queries.

### Checks

- Known-answer unit tests in each language, including tie rules.
- NumPy recomputes every benchmark configuration independently.
- Convergence: 1,000 iterations on 1,000 x 8 data must reach the exact least-squares solution (linear) and the Newton's method solution (logistic). These runs are never timed.

## Phase B, part 2: clustering, naive Bayes, decision tree

### K-means (`kmeans`)

Lloyd's algorithm: assign every row to its nearest centroid, then move each centroid to the mean of its rows.

- Time O(t n k d), extra space O(k d + n).
- Starts from `k` distinct random rows. The random numbers come from SplitMix64, written identically in every language.
- Equal distances prefer the lower cluster number. A cluster that loses all rows keeps its centroid.
- Stops when no centroid moves further than the tolerance (as a squared distance).
- Benchmark settings: k = 8, seed 42, exactly 10 iterations (a negative tolerance switches early stopping off).
- Output: centroids, labels, inertia, iterations used. Labels and inertia belong to the last assignment, before the final centroid update.

### Gaussian naive Bayes (`gnb`)

Fit class priors, means and population variances, then predict every training row by the highest log probability.

- Time O(n d) to fit and O(n c d) to predict for `c` classes. Extra space O(c d + n).
- 1e-9 is added to every variance. Equal scores prefer the smaller class.
- `ln` is called only once per class and per class and feature, so the standard library has almost no influence. Predictions must be identical.

### Decision tree (`tree`, `tree_shared`)

Binary classification tree with Gini impurity and exhaustive threshold search, followed by a prediction for every training row.

- Time O(d n log n) per tree level because every node sorts each feature. Extra space O(n) per level.
- Thresholds lie halfway between neighbouring values. Ties prefer the lower feature, then the lower threshold.
- A node becomes a leaf when it is pure, at the maximum depth, or when no allowed split lowers the impurity.
- Benchmark settings: depth 8, at least 5 rows on each side of a split.
- `tree` uses the standard library's stable sort. `tree_shared` is a control with the same bottom-up merge sort in every language.
- Python's `list.sort` is C code. It is allowed here because Rust and Blood also use their library sort, but it makes `tree` a mixed Python/C result. `tree_shared` is the pure Python figure.
- Python sorts (value, label) pairs, while Rust and Blood compare only the value. The tree is the same, because a split between equal values is never allowed.

### Checks

- Known-answer unit tests in each language: tie rules, tree limits, the published SplitMix64 sequence, and the merge sort for every length up to 39.
- NumPy recomputes every configuration with separately written code.
- K-means also runs until it converges on 1,000 x 8 data. This run is never timed.

## Phase C: advanced algorithms

### Principal component analysis (`pca`)

Column means, population covariance matrix, eigenvectors by cyclic Jacobi rotations, then projection of every row.

- Time O(n d²) for the covariance, O(d³) per Jacobi sweep, O(n d m) to project onto `m` components. Extra space O(d² + n m).
- Sweeps stop when the squared off-diagonal part is at most 1e-24 of the squared matrix size, or after 50 sweeps.
- Components are ordered by variance, largest first. The entry with the largest magnitude in each component is positive (the first one, if tied).
- Benchmark settings: 4 components, on the K-means data.
- Output: variances, components, projected rows.

### DBSCAN (`dbscan`)

Brute-force neighbour search, one search per row.

- Time O(n² d), extra space O(n).
- Two rows are neighbours when their distance is at most the radius. A row is its own neighbour. A row with at least `min_rows` neighbours is a core row.
- Clusters are numbered by their first core row. A border row joins the first cluster that reaches it. Noise is -1.
- Benchmark settings: radius 1.5, 5 rows, on six tight groups plus 5% scattered rows.

### Neural network (`mlp`, `mlp_shared`)

Two hidden layers of 32 and 16 ReLU units, one sigmoid output, binary cross-entropy, mini-batch gradient descent.

- Time O(e n w) for `e` epochs and `w` weights. Extra space O(w).
- Starting weights come from a dataset file. Rows are used in order without shuffling. The last batch may be smaller, and its step uses its real size.
- The gradient of ReLU at exactly 0 is 0. The probability given to `ln` is kept at 1e-15 or above.
- Benchmark settings: learning rate 0.05, batches of 32, 1 epoch.
- `mlp_shared` is the control with the shared `exp` and `ln`.
- Output: final weights and biases layer by layer, then the mean loss of each epoch.

### Checks

- Known-answer unit tests in each language: a 2 x 2 eigenvalue problem, points on a line, DBSCAN border and noise rows, and the exclusive-or problem for the network.
- The network's gradient is compared with finite differences in each language.
- NumPy recomputes every configuration: PCA with its own eigenvalue solver, DBSCAN directly from the definition, the network with matrix operations. A 20-epoch network run is verified too, but never timed.

## Implementation differences between languages

| Topic | Rust | Blood | Python |
|---|---|---|---|
| Matrix storage | Flat `Vec<f64>` | Flat `Vec<f64>` | List of row lists |
| Output buffer | Allocated once, reused | Allocated once, reused | New list on every call |
| Loop style | Iterators and `zip` | Index loops; no slice `zip` was found | Comprehensions, `zip`, `for` |
| Length checks | `assert!` | `requires` (checked at run time) | `zip(strict=True)` |

Python uses no aggregating built-ins (`sum`, `min`, `max`, `math.sumprod`, `math.dist`), because they run in C and `sum` uses a different algorithm.

## Blood limitations met so far

- A mutable sub-slice cannot be bound to a local variable (`let row = mut out[a..b]` is a syntax error). It has to be passed straight to a function, so row operations became small helper functions.
- `f64` has no `total_cmp` method. The decision tree sorts with `f64.cmp`.
- `Vec` has no `.fill` method; `std.slice.fill` works.
- `Vec.insert` can fail with `NotFound`, and the compiler requires that to be handled. PCA shifts entries by hand instead.
- `sort_by` sorts row numbers first and moves the items afterwards, which is slow for small items (see [results.md](results.md)).
- `std.time` has `millis` but no `micros`.
- `test`, `region` and `recur` are reserved words *(docs)* and need the `r#` prefix when used as names.
