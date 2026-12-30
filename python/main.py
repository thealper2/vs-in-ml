"""Benchmark program: see docs/methodology.md for the command-line contract."""
import argparse
import json
import math
import sys
import time

from algorithms import (
    dbscan, decision_tree, gaussian_nb, kmeans, knn, linear_regression, logistic_regression, matrix, mlp, pca, scaling,
    shared_math, vector,
)
from data import read_matrix, to_bytes, write_vector


def flatten(rows):
    return [v for row in rows for v in row]


def flatten_model(model):
    weights, bias, losses = model
    return [*weights, bias, *losses]


def descent(p):
    return p["lr"], int(p["iterations"])


def logreg(exp, ln):
    return lambda x, y, p: logistic_regression.train(x, y[0], *descent(p), exp, ln)


def flatten_clustering(result):
    centroids, labels, inertia, used = result
    return [*flatten(centroids), *labels, inertia, used]


def run_gnb(x, y, p):
    model = gaussian_nb.fit(x, y[0])
    return model, gaussian_nb.predict(model, x)


def flatten_gnb(result):
    (priors, means, variances), predicted = result
    return [*priors, *flatten(means), *flatten(variances), *predicted]


def run_tree(shared_sort):
    def run(x, y, p):
        nodes = decision_tree.fit(x, y[0], int(p["depth"]), int(p["min_leaf"]), shared_sort)
        return nodes, decision_tree.predict(nodes, x)
    return run


def flatten_tree(result):
    nodes, predicted = result
    return [*flatten(nodes), *predicted]


def flatten_pca(result):
    variances, components, projected = result
    return [*variances, *flatten(components), *flatten(projected)]


def run_mlp(exp, ln):
    def run(x, y, start, p):
        return mlp.train(x, y[0], start[0], p["lr"], int(p["batch"]), int(p["epochs"]), exp, ln)
    return run


# Algorithms whose second input holds class labels, converted before timing.
CLASSIFIERS = {"knn", "gnb", "tree", "tree_shared"}

# name -> (number of inputs, kernel call, conversion of the result to a flat list)
# Kernels receive their inputs, then the --params dictionary.
WORKLOADS = {
    "noop": (0, lambda p: None, lambda r: []),
    "vec_add": (2, lambda a, b, p: vector.add(a[0], b[0]), list),
    "vec_mul": (2, lambda a, b, p: vector.mul(a[0], b[0]), list),
    "dot": (2, lambda a, b, p: vector.dot(a[0], b[0]), lambda r: [r]),
    "moments": (1, lambda a, p: vector.moments(a[0]), list),
    "euclidean": (2, lambda a, b, p: vector.euclidean(a[0], b[0]), lambda r: [r]),
    "matmul": (2, lambda a, b, p: matrix.matmul(a, b), flatten),
    "matvec": (2, lambda a, v, p: matrix.matvec(a, v[0]), list),
    "min_max": (1, lambda x, p: scaling.min_max(x), flatten),
    "standardize": (1, lambda x, p: scaling.standardize(x), flatten),
    "linreg": (2, lambda x, y, p: linear_regression.train(x, y[0], *descent(p)), flatten_model),
    "logreg": (2, logreg(math.exp, math.log), flatten_model),
    "logreg_shared": (2, logreg(shared_math.exp, shared_math.ln), flatten_model),
    "knn": (3, lambda x, y, q, p: knn.classify(x, y[0], q, int(p["k"])), list),
    "kmeans": (
        1,
        lambda x, p: kmeans.cluster(x, int(p["k"]), int(p["iterations"]), p["tolerance"], int(p["seed"])),
        flatten_clustering,
    ),
    "gnb": (2, run_gnb, flatten_gnb),
    "tree": (2, run_tree(False), flatten_tree),
    "tree_shared": (2, run_tree(True), flatten_tree),
    "pca": (1, lambda x, p: pca.fit_transform(x, int(p["components"])), flatten_pca),
    "dbscan": (1, lambda x, p: dbscan.cluster(x, p["radius"], int(p["min_rows"])), list),
    "mlp": (3, run_mlp(math.exp, math.log), flatten),
    "mlp_shared": (3, run_mlp(shared_math.exp, shared_math.ln), flatten),
}


def cpu_ns():
    """CPU time of this thread, from the kernel scheduler.

    A short sleep first makes the scheduler bring the counter up to date.
    """
    time.sleep(0.001)
    with open("/proc/self/schedstat") as handle:
        return int(handle.read().split()[0])


def reset_peak_rss():
    """Forget the peak reached so far, so the loader's temporary buffers do not
    hide what the kernel uses."""
    with open("/proc/self/clear_refs", "w") as handle:
        handle.write("5")


def peak_rss_kb():
    """Peak resident memory in KiB since reset_peak_rss()."""
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return 0


def checksum(values):
    """FNV-1a over the 64-bit words of the output."""
    value = 0xCBF29CE484222325
    raw = to_bytes(values)
    for at in range(0, len(raw), 8):
        word = int.from_bytes(raw[at:at + 8], "little")
        value = ((value ^ word) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def measure(cfg, kernel, inputs):
    clock = time.perf_counter_ns
    result = None
    for _ in range(cfg.warmup * cfg.inner):
        result = kernel(*inputs)
    samples = []
    cpu_start = cpu_ns()
    wall_start = clock()
    for _ in range(cfg.reps):
        start = clock()
        for _ in range(cfg.inner):
            result = kernel(*inputs)
        samples.append(clock() - start)
    wall = clock() - wall_start
    return {"wall_ns": wall, "cpu_ns": cpu_ns() - cpu_start, "samples_ns": samples}, result


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_params(text):
    pairs = (item.split("=", 1) for item in text.split(",") if item)
    return {name: float(value) for name, value in pairs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", required=True, choices=WORKLOADS)
    parser.add_argument("--inputs", default="")
    parser.add_argument("--params", type=parse_params, default={})
    parser.add_argument("--mode", choices=["bench", "verify", "load"], default="bench")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=positive, default=2)
    parser.add_argument("--inner", type=positive, default=1)
    parser.add_argument("--out", default="")
    cfg = parser.parse_args()
    if cfg.mode == "verify":
        cfg.warmup, cfg.reps, cfg.inner = 0, 1, 1

    arity, kernel, flat = WORKLOADS[cfg.algo]
    start = time.perf_counter_ns()
    inputs = [read_matrix(p) for p in cfg.inputs.split(",") if p]
    load_ns = time.perf_counter_ns() - start
    if len(inputs) != arity:
        sys.exit(f"error: {cfg.algo} takes {arity} inputs, got {len(inputs)}")
    if cfg.algo in CLASSIFIERS:
        inputs[1] = [[int(label) for label in inputs[1][0]]]

    reset_peak_rss()
    timing, output = {"wall_ns": 0, "cpu_ns": 0, "samples_ns": []}, []
    if cfg.mode != "load":
        timing, result = measure(cfg, kernel, [*inputs, cfg.params])
    peak = peak_rss_kb()
    if cfg.mode != "load":
        output = flat(result)
    print(json.dumps({"load_ns": load_ns, "peak_rss_kb": peak, "checksum": checksum(output), **timing}))
    if cfg.mode == "verify":
        write_vector(cfg.out, output)


if __name__ == "__main__":
    main()
