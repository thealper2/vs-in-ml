"""Check the Python outputs kept by scripts/verify.py against NumPy.

Needs an interpreter with NumPy. Never used for timing.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from workloads import everything  # noqa: E402



def with_bias(x):
    return np.column_stack([x, np.ones(len(x))])


def linreg(x, y, p):
    x, y = with_bias(x), y[0]
    if p["iterations"] >= 1000:  # converged: compare with the exact solution
        w = np.linalg.lstsq(x, y, rcond=None)[0]
        return np.append(w, np.mean((x @ w - y) ** 2))
    w, losses = np.zeros(x.shape[1]), []
    for _ in range(int(p["iterations"])):
        error = x @ w - y
        losses.append(np.mean(error**2))
        w = w - p["lr"] * 2 * (x.T @ error) / len(y)
    return np.concatenate([w, losses])


def logreg(x, y, p):
    x, y = with_bias(x), y[0]

    def loss(w):
        score = x @ w
        return np.mean(np.logaddexp(0.0, score) - y * score)

    w, losses = np.zeros(x.shape[1]), []
    if p["iterations"] >= 1000:  # converged: compare with Newton's method
        for _ in range(30):
            q = 1 / (1 + np.exp(-(x @ w)))
            w = w - np.linalg.solve(x.T @ (x * (q * (1 - q))[:, None]), x.T @ (q - y))
        return np.append(w, loss(w))
    for _ in range(int(p["iterations"])):
        losses.append(loss(w))
        w = w - p["lr"] * (x.T @ (1 / (1 + np.exp(-(x @ w))) - y)) / len(y)
    return np.concatenate([w, losses])


def knn(x, y, q, p):
    out = []
    for query in q:
        nearest = np.argsort(((x - query) ** 2).sum(1), kind="stable")[: int(p["k"])]
        out.append(np.bincount(y[0][nearest].astype(int)).argmax())
    return np.array(out, dtype=float)


def split_mix_64(state):
    mask = (1 << 64) - 1
    while True:
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        yield z ^ (z >> 31)


def kmeans(x, p):
    k, picks = int(p["k"]), []
    for word in split_mix_64(int(p["seed"])):
        if len(picks) == k:
            break
        if word % len(x) not in picks:
            picks.append(word % len(x))
    centers, used = x[picks], 0
    while used < p["iterations"]:
        used += 1
        distances = np.stack([((x - c) ** 2).sum(1) for c in centers], 1)
        labels = distances.argmin(1)
        members = [x[labels == c] for c in range(k)]
        updated = np.array([m.mean(0) if len(m) else c for m, c in zip(members, centers)])
        moved = ((updated - centers) ** 2).sum(1).max()
        centers = updated
        if moved <= p["tolerance"]:
            break
    if p["iterations"] >= 300 and used >= p["iterations"]:
        raise SystemExit("k-means did not converge")
    return np.concatenate([centers.ravel(), labels, [distances.min(1).sum(), used]])


def gnb(x, y, p):
    y = y[0].astype(int)
    groups = [x[y == c] for c in range(y.max() + 1)]
    priors = np.array([len(g) / len(x) for g in groups])
    means = np.array([g.mean(0) for g in groups])
    variances = np.array([g.var(0) + 1e-9 for g in groups])
    scores = [np.log(q) - 0.5 * (np.log(2 * np.pi * s) + (x - m) ** 2 / s).sum(1) for q, m, s in zip(priors, means, variances)]
    return np.concatenate([priors, means.ravel(), variances.ravel(), np.argmax(scores, 0)])


def tree(x, y, p):
    y, nodes, predicted = y[0], [], np.zeros(len(x))

    def gini(ones, n):
        q = ones / n
        return 1.0 - q * q - (1.0 - q) * (1.0 - q)

    def grow(rows, depth):
        node, n, ones = len(nodes), len(rows), y[rows].sum()
        nodes.append([-1, 0, 0, 0, float(ones * 2 > n)])
        predicted[rows] = nodes[node][4]
        if depth == p["depth"] or ones in (0, n):
            return node
        best = (gini(ones, n), None, None)
        left = np.arange(1, n)
        for feature in range(x.shape[1]):
            order = rows[np.argsort(x[rows, feature], kind="stable")]
            value, left_ones = x[order, feature], np.cumsum(y[order])[:-1]
            impurity = (left * gini(left_ones, left) + (n - left) * gini(ones - left_ones, n - left)) / n
            impurity[(left < p["min_leaf"]) | (n - left < p["min_leaf"]) | (value[1:] == value[:-1])] = np.inf
            at = impurity.argmin()
            if impurity[at] < best[0]:
                best = (impurity[at], feature, (value[at] + value[at + 1]) / 2)
        if best[1] is not None:
            goes_left = x[rows, best[1]] <= best[2]
            children = [grow(rows[side], depth + 1) for side in (goes_left, ~goes_left)]
            nodes[node] = [best[1], best[2], *children, 0]
        return node

    grow(np.arange(len(x)), 0)
    return np.concatenate([np.ravel(nodes), predicted])


def pca(x, p):
    k = int(p["components"])
    centered = x - x.mean(0)
    values, vectors = np.linalg.eigh(centered.T @ centered / len(x))
    values, vectors = values[::-1][:k], vectors.T[::-1][:k]
    vectors = vectors * np.sign(vectors[np.arange(k), np.abs(vectors).argmax(1)])[:, None]
    return np.concatenate([values, vectors.ravel(), (centered @ vectors.T).ravel()])


def dbscan(x, p):
    """Built from the definition: clusters are connected groups of core rows, and
    a border row belongs to the lowest-numbered cluster with a core row in reach."""
    near = np.array([((x - row) ** 2).sum(1) <= p["radius"] ** 2 for row in x])
    core = near.sum(1) >= p["min_rows"]
    labels, clusters = np.full(len(x), -1), 0
    for start in np.flatnonzero(core):
        if labels[start] >= 0:
            continue
        group = np.arange(len(x)) == start
        while True:
            grown = near[group].any(0) & core
            if (grown == group).all():
                break
            group = grown
        labels[group] = clusters
        clusters += 1
    for row in np.flatnonzero(~core):
        reachable = labels[near[row] & core]
        labels[row] = reachable.min() if len(reachable) else -1
    if clusters < 2 or (labels >= 0).all():
        raise SystemExit("DBSCAN data should give several clusters and some noise")
    return labels


def mlp(x, y, start, p):
    y, start = y[0], start[0]
    sizes, layers, at = [x.shape[1], 32, 16, 1], [], 0
    for inputs, units in zip(sizes, sizes[1:]):
        weights = start[at:at + inputs * units].reshape(units, inputs)
        at += inputs * units
        layers.append([weights, start[at:at + units]])
        at += units
    losses, batch = [], int(p["batch"])
    for _ in range(int(p["epochs"])):
        loss = 0.0
        for first in range(0, len(x), batch):
            target = y[first:first + batch]
            values = [x[first:first + batch]]
            for i, (w, b) in enumerate(layers):
                score = values[-1] @ w.T + b
                values.append(np.maximum(score, 0) if i < 2 else score)
            score = values.pop()[:, 0]
            loss += (np.logaddexp(0.0, score) - target * score).sum()
            error = (1 / (1 + np.exp(-score)) - target)[:, None]
            for i in (2, 1, 0):
                w, b = layers[i]
                step = p["lr"] / len(target)
                layers[i] = [w - step * error.T @ values[i], b - step * error.sum(0)]
                error = (error @ w) * (values[i] > 0)
        losses.append(loss / len(x))
    return np.concatenate([part.ravel() for layer in layers for part in layer] + [losses])


MODELS = {
    "linreg": linreg, "logreg": logreg, "logreg_shared": logreg, "knn": knn,
    "kmeans": kmeans, "gnb": gnb, "tree": tree, "tree_shared": tree,
    "pca": pca, "dbscan": dbscan, "mlp": mlp, "mlp_shared": mlp,
}
REFERENCE = {
    "vec_add": lambda a, b: a + b,
    "vec_mul": lambda a, b: a * b,
    "dot": lambda a, b: np.vdot(a, b),
    "euclidean": lambda a, b: np.linalg.norm(a - b),
    "moments": lambda a: np.array([a.sum(), a.mean(), a.var()]),
    "matmul": lambda a, b: a @ b,
    "matvec": lambda a, v: a @ v[0],
    "min_max": lambda x: (x - x.min(0)) / np.ptp(x, 0),
    "standardize": lambda x: (x - x.mean(0)) / x.std(0),
}


def read(path):
    rows, cols = np.fromfile(path, "<u8", 2, offset=16)
    return np.fromfile(path, "<f8", offset=32).reshape(int(rows), int(cols))


def main():
    failures = 0
    for load in everything():
        inputs = [read(ROOT / f"datasets/generated/{name}.bin") for name in load.inputs]
        if load.algo in MODELS:
            params = {k: float(v) for k, v in (item.split("=") for item in load.params.split(",") if item)}
            want = MODELS[load.algo](*inputs, params)
        else:
            want = np.asarray(REFERENCE[load.algo](*inputs)).ravel()
        got = read(ROOT / f"results/verify/{load.key.replace('/', '-')}.P0.bin").ravel()
        if load.tag == "converged" and load.algo != "kmeans":  # keep the weights, bias and final loss
            got = np.append(got[: load.features + 1], got[-1])
        # Summation order differs, so near-zero sums need an absolute tolerance.
        scale = max(1.0, float(np.abs(want).max()))
        if want.shape != got.shape or not np.allclose(got, want, rtol=1e-9, atol=1e-12 * scale):
            failures += 1
            print(f"FAIL {load.key}")
    print(f"{len(everything())} configurations checked against NumPy {np.__version__}, {failures} failed")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
