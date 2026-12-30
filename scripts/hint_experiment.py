"""How much do bounds checks in Blood's row loops cost? Writes results/raw/hints.json.

Builds a scratch copy of the Blood program in which the row helpers first cut
their inputs to the length of the output, then times it against the benchmarked
Blood and Rust builds. An explanation only: the benchmarked code stays as it is.
"""
import json
import os
import pathlib
import random
import shutil
import statistics
import subprocess
import tempfile

from bench import argv_for
from process import DRIVER_CPU, run
from variants import BLOOD, BUILD, ROOT
from workloads import PHASES

ALGORITHMS = {"linreg", "logreg", "gnb", "kmeans", "pca", "mlp"}
LAUNCHES, REPS, SAMPLE_NS = 8, 5, 10_000_000
LOOP = "    for j in 0..out.len() {\n"
# (file, original loop, loop with equal-length hints)
EDITS = [
    ("linear_regression", LOOP + "        out[j] += factor * row[j]",
     "    let same = row[..out.len()]\n" + LOOP + "        out[j] += factor * same[j]"),
    ("kmeans", LOOP + "        out[j] += row[j]",
     "    let same = row[..out.len()]\n" + LOOP + "        out[j] += same[j]"),
    ("pca", LOOP + "        out[j] = row[j] - means[j]",
     "    let r = row[..out.len()]\n    let m = means[..out.len()]\n" + LOOP + "        out[j] = r[j] - m[j]"),
    ("mlp", LOOP + "        out[j] = if input[j]",
     "    let input = input[..out.len()]\n" + LOOP + "        out[j] = if input[j]"),
    ("gaussian_nb", LOOP + "        out[j] += (row[j] - means[j]) * (row[j] - means[j])",
     "    let r = row[..out.len()]\n    let m = means[..out.len()]\n" + LOOP
     + "        out[j] += (r[j] - m[j]) * (r[j] - m[j])"),
    ("gaussian_nb", "    for j in 0..row.len() {\n        total += (row[j] - means[j]) * (row[j] - means[j]) / variances[j]",
     "    let m = means[..row.len()]\n    let s = variances[..row.len()]\n    for j in 0..row.len() {\n"
     "        total += (row[j] - m[j]) * (row[j] - m[j]) / s[j]"),
]


def build_with_hints(folder):
    shutil.copytree(ROOT / "blood", folder / "blood")
    for name, before, after in EDITS:
        path = folder / f"blood/src/{name}.blood"
        text = path.read_text()
        if text.count(before) != 1:
            raise SystemExit(f"{name}.blood: the loop to change was not found exactly once")
        path.write_text(text.replace(before, after))
    out = folder / "mlbench"
    subprocess.run([BLOOD, "build", "--release", "-o", out], cwd=folder / "blood", check=True, capture_output=True)
    return out


def main():
    os.sched_setaffinity(0, {DRIVER_CPU})
    builds = json.loads((BUILD / "builds.json").read_text())["variants"]
    rng, rows = random.Random(20261230), []
    with tempfile.TemporaryDirectory() as folder:
        programs = {"blood": BUILD / "B0/mlbench", "blood_hints": build_with_hints(pathlib.Path(folder)),
                    "rust": BUILD / "R0/mlbench", "rust_aligned": BUILD / "R6/mlbench"}
        for load in (w for phase in ("b1", "b2", "c") for w in PHASES[phase]()):
            if load.algo not in ALGORITHMS or load.samples not in (1_000, 10_000):
                continue

            def launch(program, **flags):
                return run([str(programs[program]), *argv_for("B0", load, **flags)[1:]])[0]

            inner = {p: max(1, SAMPLE_NS // min(launch(p, warmup=2, reps=3, inner=1)["samples_ns"])) for p in programs}
            samples, checksums = {p: [] for p in programs}, {}
            for _ in range(LAUNCHES):
                for program in rng.sample(list(programs), len(programs)):
                    out = launch(program, warmup=2, reps=REPS, inner=inner[program])
                    samples[program] += [t / inner[program] for t in out["samples_ns"]]
                    checksums[program] = out["checksum"]
            if checksums["blood"] != checksums["blood_hints"]:
                raise SystemExit(f"{load.key}: the hints changed the result")
            rows.append({"algorithm": load.algo, "samples": load.samples, "features": load.features,
                         "params": load.params, "samples_ns": samples})
            medians = {p: statistics.median(v) for p, v in samples.items()}
            print(load.key, {p: f"{m / 1e6:.4g} ms" for p, m in medians.items()}, flush=True)
    record = {"launches": LAUNCHES, "reps": REPS, "builds": {v: builds[v]["sha256"] for v in ("B0", "R0", "R6")}, "rows": rows}
    (ROOT / "results/raw/hints.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
