"""Generate the synthetic benchmark datasets (standard library only).

File format "BMLD", little-endian:
    4 bytes  magic b"BMLD"
    u32      version (1)
    u32      dtype (0 = f64, 1 = u64)
    u32      reserved (0)
    u64      rows
    u64      cols
    payload  rows * cols values of 8 bytes, row-major
"""
import array
import hashlib
import json
import math
import multiprocessing
import pathlib
import random
import struct
import sys

HEADER = struct.Struct("<4sIIIQQ")
DTYPE_F64 = 0
CHUNK = 1 << 16
OUT = pathlib.Path(__file__).resolve().parent / "generated"

VECTOR_SIZES = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
SQUARE_SIZES = [64, 128, 256, 512]
TABLE_SHAPES = [(1_000, 8), (10_000, 16), (100_000, 32), (500_000, 32)]
# (training rows, columns, query rows)
KNN_SHAPES = [(1_000, 8, 200), (5_000, 16, 500), (20_000, 16, 500)]
KNN_CLASSES = 4
KMEANS_CENTERS = 8
TREE_SHAPES = [(1_000, 8), (10_000, 16), (50_000, 16)]
DBSCAN_SHAPES = [(1_000, 8), (5_000, 8), (10_000, 8)]
DBSCAN_CENTERS = 6
# Hidden layer sizes of the neural network; the output layer has one unit.
MLP_HIDDEN = [32, 16]


def specs():
    """Yield (name, rows, cols, kind, seed). Kinds that write several related
    files name them themselves."""
    for n in VECTOR_SIZES:
        yield f"vec_a_{n}", 1, n, "uniform", 1_000 + n
        yield f"vec_b_{n}", 1, n, "uniform", 2_000 + n
    for n in SQUARE_SIZES:
        yield f"sq_a_{n}", n, n, "uniform", 3_000 + n
        yield f"sq_b_{n}", n, n, "uniform", 4_000 + n
    for rows, cols in TABLE_SHAPES:
        yield f"x_{rows}x{cols}", rows, cols, "features", 5_000 + rows
    for cols in sorted({c for _, c in TABLE_SHAPES}):
        yield f"w_{cols}", 1, cols, "uniform", 6_000 + cols
    for rows, cols in TABLE_SHAPES:
        yield "", rows, cols, "regression", 7_000 + rows
    for rows, cols, _ in KNN_SHAPES:
        yield "", rows, cols, "blobs", 8_000 + rows
    for rows, cols in TABLE_SHAPES:
        yield "", rows, cols, "clusters", 9_000 + rows
    for rows, cols in TREE_SHAPES:
        yield "", rows, cols, "rules", 10_000 + rows
    for rows, cols in DBSCAN_SHAPES:
        yield f"db_x_{rows}x{cols}", rows, cols, "dense", 11_000 + rows
    for cols in sorted({c for _, c in TABLE_SHAPES}):
        sizes = [cols, *MLP_HIDDEN, 1]
        parameters = sum((inputs + 1) * outputs for inputs, outputs in zip(sizes, sizes[1:]))
        yield f"mlp_w_{cols}", 1, parameters, "network", 12_000 + cols


def values(rng, kind, cols):
    """Endless stream of values. 'features' gives each column its own scale."""
    if kind == "uniform":
        while True:
            yield rng.uniform(-1.0, 1.0)
    if kind == "dense":
        yield from dense_values(rng, cols)
    if kind == "network":
        yield from network_values(rng, cols)
        return
    means = [rng.uniform(-50.0, 50.0) for _ in range(cols)]
    scales = [10.0 ** rng.uniform(-1.0, 2.0) for _ in range(cols)]
    while True:
        for mean, scale in zip(means, scales):
            yield mean + scale * rng.gauss(0.0, 1.0)


def dense_values(rng, cols):
    """Tight groups plus 5% rows spread evenly over the whole range."""
    centers = [[rng.uniform(-5.0, 5.0) for _ in range(cols)] for _ in range(DBSCAN_CENTERS)]
    while True:
        if rng.random() < 0.05:
            yield from (rng.uniform(-6.0, 6.0) for _ in range(cols))
        else:
            yield from [rng.gauss(c, 0.5) for c in centers[rng.randrange(DBSCAN_CENTERS)]]


def network_values(rng, parameters):
    """Starting parameters, layer by layer: weights (one row per unit), then biases.

    Weights are uniform in +-sqrt(6 / inputs); biases are zero.
    """
    first, second = MLP_HIDDEN
    inputs = (parameters - (first + 1) * second - (second + 1)) // first - 1
    for size, units in ((inputs, first), (first, second), (second, 1)):
        bound = math.sqrt(6.0 / size)
        yield from [rng.uniform(-bound, bound) for _ in range(size * units)]
        yield from [0.0] * units


class Writer:
    """Writes one BMLD file in chunks and hashes it on the way."""

    def __init__(self, name, rows, cols):
        self.name, self.rows, self.cols = name, rows, cols
        self.handle = (OUT / f"{name}.bin").open("wb")
        self.digest = hashlib.sha256()
        self.buffer = array.array("d")
        self.count = 0
        self._emit(HEADER.pack(b"BMLD", 1, DTYPE_F64, 0, rows, cols))

    def _emit(self, data):
        self.handle.write(data)
        self.digest.update(data)

    def _flush(self):
        if sys.byteorder != "little":
            self.buffer.byteswap()
        self._emit(self.buffer.tobytes())
        self.count += len(self.buffer)
        self.buffer = array.array("d")

    def extend(self, items):
        self.buffer.extend(items)
        if len(self.buffer) >= CHUNK:
            self._flush()

    def close(self, kind, seed):
        self._flush()
        self.handle.close()
        assert self.count == self.rows * self.cols, self.name
        return self.name, {
            "rows": self.rows, "cols": self.cols, "kind": kind, "seed": seed, "sha256": self.digest.hexdigest(),
        }


def generate(spec):
    name, rows, cols, kind, seed = spec
    if kind == "regression":
        return generate_regression(rows, cols, seed)
    if kind == "blobs":
        return generate_blobs(rows, cols, seed)
    if kind == "clusters":
        return generate_clusters(rows, cols, seed)
    if kind == "rules":
        return generate_rules(rows, cols, seed)
    stream = values(random.Random(seed), kind, cols)
    out = Writer(name, rows, cols)
    remaining = rows * cols
    while remaining:
        count = min(CHUNK, remaining)
        out.extend(next(stream) for _ in range(count))
        remaining -= count
    return [out.close(kind, seed)]


def generate_regression(rows, cols, seed):
    """Standard normal features with a noisy linear target and a 0/1 target."""
    rng = random.Random(seed)
    weights = [rng.uniform(-1.0, 1.0) for _ in range(cols)]
    bias = rng.uniform(-1.0, 1.0)
    x = Writer(f"reg_x_{rows}x{cols}", rows, cols)
    y = Writer(f"reg_y_{rows}x{cols}", 1, rows)
    label = Writer(f"cls_y_{rows}x{cols}", 1, rows)
    for _ in range(rows):
        row = [rng.gauss(0.0, 1.0) for _ in range(cols)]
        score = bias
        for w, v in zip(weights, row):
            score += w * v
        x.extend(row)
        y.extend([score + rng.gauss(0.0, 0.5)])
        label.extend([1.0 if rng.random() < 1.0 / (1.0 + math.exp(-score)) else 0.0])
    return [out.close("regression", seed) for out in (x, y, label)]


def generate_blobs(rows, cols, seed):
    """Overlapping Gaussian classes: training rows, labels and query rows."""
    queries = next(q for r, c, q in KNN_SHAPES if (r, c) == (rows, cols))
    rng = random.Random(seed)
    centers = [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(KNN_CLASSES)]
    x = Writer(f"knn_x_{rows}x{cols}", rows, cols)
    y = Writer(f"knn_y_{rows}x{cols}", 1, rows)
    q = Writer(f"knn_q_{rows}x{cols}", queries, cols)
    for i in range(rows + queries):
        label = rng.randrange(KNN_CLASSES)
        row = [rng.gauss(c, 1.0) for c in centers[label]]
        if i < rows:
            x.extend(row)
            y.extend([float(label)])
        else:
            q.extend(row)
    return [out.close("blobs", seed) for out in (x, y, q)]


def generate_clusters(rows, cols, seed):
    """Unlabelled rows drawn around KMEANS_CENTERS overlapping centers."""
    rng = random.Random(seed)
    centers = [[rng.uniform(-2.0, 2.0) for _ in range(cols)] for _ in range(KMEANS_CENTERS)]
    x = Writer(f"km_x_{rows}x{cols}", rows, cols)
    for _ in range(rows):
        x.extend([rng.gauss(c, 1.0) for c in centers[rng.randrange(KMEANS_CENTERS)]])
    return [x.close("clusters", seed)]


def generate_rules(rows, cols, seed):
    """Normal features with 0/1 labels from nested thresholds, 10% flipped."""
    rng = random.Random(seed)
    x = Writer(f"tree_x_{rows}x{cols}", rows, cols)
    y = Writer(f"tree_y_{rows}x{cols}", 1, rows)
    for _ in range(rows):
        row = [rng.gauss(0.0, 1.0) for _ in range(cols)]
        if row[0] > 0.3:
            label = row[1] > -0.5
        elif row[2] > 0.0:
            label = row[3] < 0.4
        else:
            label = row[4] * row[5] > 0.0
        x.extend(row)
        y.extend([float(label != (rng.random() < 0.1))])
    return [out.close("rules", seed) for out in (x, y)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ordered = sorted(specs(), key=lambda s: -s[1] * s[2])
    with multiprocessing.Pool(min(6, multiprocessing.cpu_count())) as pool:
        entries = dict(e for group in pool.imap_unordered(generate, ordered, chunksize=1) for e in group)
    manifest = {"python": sys.version.split()[0], "files": dict(sorted(entries.items()))}
    text = json.dumps(manifest, indent=1) + "\n"
    committed = OUT.parent / "manifest.json"
    if committed.exists():
        for name, entry in json.loads(committed.read_text())["files"].items():
            if manifest["files"].get(name) != entry:
                sys.exit(f"ERROR: {name} differs from datasets/manifest.json")
    committed.write_text(text)
    print(f"{len(entries)} datasets ready in {OUT}")


if __name__ == "__main__":
    main()
