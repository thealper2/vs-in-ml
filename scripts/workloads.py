"""Benchmark configurations: algorithm, input files and problem size."""
from dataclasses import dataclass

VECTOR_SIZES = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
SQUARE_SIZES = [64, 128, 256, 512]
TABLE_SHAPES = [(1_000, 8), (10_000, 16), (100_000, 32), (500_000, 32)]


@dataclass(frozen=True)
class Workload:
    algo: str
    inputs: tuple
    samples: int
    features: int
    secondary: bool  # also measured for the explanatory build variants
    params: str = ""
    exact: bool = True  # outputs must be bit-identical across languages
    tag: str = ""  # tells apart configurations of one algorithm and size

    @property
    def key(self):
        return f"{self.algo}/{self.samples}x{self.features}" + (f"-{self.tag}" if self.tag else "")

    @property
    def elements(self):
        return self.samples * self.features


def phase_a():
    out = []
    for algo in ("vec_add", "vec_mul", "dot", "euclidean", "moments"):
        for n in VECTOR_SIZES:
            names = ("vec_a", "vec_b")[: 1 if algo == "moments" else 2]
            out.append(Workload(algo, tuple(f"{p}_{n}" for p in names), n, 1, n in (10_000, 10_000_000)))
    for n in SQUARE_SIZES:
        out.append(Workload("matmul", (f"sq_a_{n}", f"sq_b_{n}"), n, n, n in (64, 256)))
    for algo in ("matvec", "min_max", "standardize"):
        for rows, cols in TABLE_SHAPES:
            inputs = (f"x_{rows}x{cols}", f"w_{cols}")[: 2 if algo == "matvec" else 1]
            out.append(Workload(algo, inputs, rows, cols, rows in (10_000, 500_000)))
    return out


KNN_SHAPES = [(1_000, 8), (5_000, 16), (20_000, 16)]
DESCENT = {"linreg": 0.1, "logreg": 0.5, "logreg_shared": 0.5}


def _descent(algo, rows, cols, iterations, **extra):
    target = "reg_y" if algo == "linreg" else "cls_y"
    inputs = (f"reg_x_{rows}x{cols}", f"{target}_{rows}x{cols}")
    params = f"lr={DESCENT[algo]},iterations={iterations}"
    # Standard exp and ln differ in the last bits between languages.
    return Workload(algo, inputs, rows, cols, rows in (10_000, 500_000), params, algo != "logreg", **extra)


def phase_b1():
    """Linear regression, logistic regression and KNN."""
    out = []
    for algo in DESCENT:
        shapes = TABLE_SHAPES[:3] if algo == "logreg_shared" else TABLE_SHAPES
        out += [_descent(algo, rows, cols, 10) for rows, cols in shapes]
    for rows, cols in KNN_SHAPES:
        inputs = tuple(f"knn_{part}_{rows}x{cols}" for part in "xyq")
        out.append(Workload("knn", inputs, rows, cols, rows == 5_000, "k=5"))
    return out


TREE_SHAPES = [(1_000, 8), (10_000, 16), (50_000, 16)]


def _kmeans(rows, cols, iterations, tolerance, **extra):
    params = f"k=8,iterations={iterations},tolerance={tolerance},seed=42"
    return Workload("kmeans", (f"km_x_{rows}x{cols}",), rows, cols, rows in (10_000, 500_000), params, **extra)


def phase_b2():
    """K-means, Gaussian naive Bayes and decision tree."""
    # A negative tolerance never stops early, so every run does the same work.
    out = [_kmeans(rows, cols, 10, -1) for rows, cols in TABLE_SHAPES]
    for rows, cols in TABLE_SHAPES:
        inputs = (f"reg_x_{rows}x{cols}", f"cls_y_{rows}x{cols}")
        out.append(Workload("gnb", inputs, rows, cols, rows in (10_000, 500_000)))
    for algo, shapes in (("tree", TREE_SHAPES), ("tree_shared", TREE_SHAPES[:2])):
        for rows, cols in shapes:
            inputs = (f"tree_x_{rows}x{cols}", f"tree_y_{rows}x{cols}")
            out.append(Workload(algo, inputs, rows, cols, rows == 10_000, "depth=8,min_leaf=5"))
    return out


DBSCAN_SHAPES = [(1_000, 8), (5_000, 8), (10_000, 8)]


def _mlp(algo, rows, cols, epochs, **extra):
    inputs = (f"reg_x_{rows}x{cols}", f"cls_y_{rows}x{cols}", f"mlp_w_{cols}")
    params = f"lr=0.05,batch=32,epochs={epochs}"
    return Workload(algo, inputs, rows, cols, rows == 10_000, params, algo != "mlp", **extra)


def phase_c():
    """Principal component analysis, DBSCAN and a small neural network."""
    out = []
    for rows, cols in TABLE_SHAPES:
        out.append(Workload("pca", (f"km_x_{rows}x{cols}",), rows, cols, rows in (10_000, 500_000), "components=4"))
    for rows, cols in DBSCAN_SHAPES:
        out.append(Workload("dbscan", (f"db_x_{rows}x{cols}",), rows, cols, rows == 5_000, "radius=1.5,min_rows=5"))
    out += [_mlp("mlp", rows, cols, 1) for rows, cols in TABLE_SHAPES[:3]]
    out += [_mlp("mlp_shared", rows, cols, 1) for rows, cols in TABLE_SHAPES[:2]]
    return out


def convergence():
    """Verified but never timed: runs with many more iterations."""
    descent = [_descent(algo, 1_000, 8, 1_000, tag="converged") for algo in DESCENT]
    network = [_mlp(algo, 1_000, 8, 20, tag="long") for algo in ("mlp", "mlp_shared")]
    return [*descent, _kmeans(1_000, 8, 300, 0, tag="converged"), *network]


PHASES = {"a": phase_a, "b1": phase_b1, "b2": phase_b2, "c": phase_c}


def everything():
    return [w for phase in PHASES.values() for w in phase()] + convergence()
