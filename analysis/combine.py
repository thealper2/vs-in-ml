"""Join the processed runs into results/processed/combined.csv (standard library only).

One row per algorithm and problem size, with the median time, its 95% interval
and the peak memory of every language, plus the time ratios. RUNS says which run
supplies which algorithm; it is the only place to edit after new measurements.
"""
import csv
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OPERATIONS = ("vec_add", "vec_mul", "dot", "euclidean", "moments", "matvec", "matmul", "min_max", "standardize")
RUNS = {
    "final-a": OPERATIONS,
    "final-b1": ("linreg", "logreg", "logreg_shared", "knn"),
    "final-b2": ("gnb", "kmeans", "tree", "tree_shared"),
    "final-c": ("pca", "dbscan", "mlp", "mlp_shared"),
}
CATEGORIES = {
    "Element-wise and matrix product": ("vec_add", "vec_mul", "matmul"),
    "Reductions": ("dot", "euclidean", "moments", "matvec"),
    "Column scaling": ("min_max", "standardize"),
    "Row updates": ("linreg", "logreg", "logreg_shared", "gnb", "pca", "mlp", "mlp_shared"),
    "Distance search": ("knn", "kmeans", "dbscan"),
    "Sorting": ("tree", "tree_shared"),
}
LANGUAGES = {"blood": "B0", "rust": "R0", "python": "P0"}
RATIOS = ("rust_over_blood", "python_over_blood", "python_over_rust", "rust_aligned_over_blood",
          "blood_lto_over_blood", "blood_native_over_blood", "rust_lto_over_rust", "rust_native_over_rust",
          "rust_aligned_over_rust", "rust_plain_over_rust", "rust_llvm18_over_rust", "rust_checked_over_rust")


def read(run, name):
    with open(ROOT / f"results/processed/{run}/{name}.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    category = {algo: name for name, algos in CATEGORIES.items() for algo in algos}
    rows = []
    for run, algorithms in RUNS.items():
        ratios = {}
        for r in read(run, "ratios"):
            ratios[r["algorithm"], r["samples"], r["ratio"]] = r
        groups = {}
        for r in read(run, "summary"):
            if r["algorithm"] in algorithms:
                groups.setdefault((r["algorithm"], r["samples"], r["features"]), {})[r["variant"]] = r
        for (algo, samples, features), variants in groups.items():
            row = {"run": run, "algorithm": algo, "category": category[algo], "samples": samples, "features": features}
            # A square matrix product reads n * n values per input.
            row["values"] = int(samples) * int(features)
            for language, variant in LANGUAGES.items():
                s = variants[variant]
                for field in ("median_ns", "ci_low_ns", "ci_high_ns", "cv_percent"):
                    row[f"{language}_{field}"] = s[field]
                for field in ("instructions_per_call", "cycles_per_call", "l1d_misses_per_call"):
                    row[f"{language}_{field}"] = s[field]
                row[f"{language}_peak_kb"] = s["peak_rss_kb"]
            for name in RATIOS:
                r = ratios.get((algo, samples, name), {})
                for field in ("value", "ci_low", "ci_high", "verdict"):
                    row[f"{name}_{field}"] = r.get(field, "")
            rows.append(row)
    rows.sort(key=lambda r: (list(CATEGORIES).index(r["category"]), r["algorithm"], r["values"]))
    with open(ROOT / "results/processed/combined.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} configurations of {len({r['algorithm'] for r in rows})} workloads in results/processed/combined.csv")


if __name__ == "__main__":
    main()
