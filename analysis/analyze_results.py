"""Summarise raw benchmark files (standard library only).

Writes to results/processed/<run id>/:
    samples.csv    one row per measured repetition
    summary.csv    statistics per variant and configuration
    ratios.csv     time ratios between variants with 95% confidence intervals
"""
import csv
import json
import pathlib
import random
import statistics
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESAMPLES = 1000
NOISY_CV = 5.0
# (name, numerator, denominator): ratio above 1 means the denominator is faster.
RATIOS = [
    ("rust_over_blood", "R0", "B0"),
    ("rust_checked_over_blood", "R1", "B0"),
    ("rust_llvm18_over_blood", "R2", "B0"),
    ("rust_llvm18_over_rust", "R2", "R0"),
    ("rust_checked_over_rust", "R1", "R0"),
    ("python_over_blood", "P0", "B0"),
    ("python_over_rust", "P0", "R0"),
    ("noise_rust", "R0-again", "R0"),
    ("noise_blood", "B0-again", "B0"),
    ("rust_aligned_over_rust", "R6", "R0"),
    ("rust_aligned_over_blood", "R6", "B0"),
    ("rust_plain_over_rust", "R3", "R0"),
    ("rust_native_over_rust", "R4", "R0"),
    ("rust_lto_over_rust", "R5", "R0"),
    ("blood_native_over_blood", "B1", "B0"),
    ("blood_lto_over_blood", "B2", "B0"),
]


def percentile(ordered, q):
    at = (len(ordered) - 1) * q
    low = int(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def bootstrap_medians(launches, rng):
    """Resample whole launches, because samples within one are not independent."""
    out = []
    for _ in range(RESAMPLES):
        picked = rng.choices(launches, k=len(launches))
        out.append(statistics.median([x for launch in picked for x in launch]))
    return out


def interval(values):
    ordered = sorted(values)
    return percentile(ordered, 0.025), percentile(ordered, 0.975)


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    run_id = sys.argv[1]
    raw = ROOT / "results/raw"
    rows = [json.loads(line) for line in (raw / f"{run_id}.jsonl").open()]
    env = json.loads((raw / f"{run_id}.env.json").read_text())
    builds = env["builds"]["variants"]
    toolchains = env["builds"]["toolchains"]
    out = ROOT / "results/processed" / run_id
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)

    def versions(variant):
        base = variant.removesuffix("-again")
        if base[0] == "P":
            return toolchains["python"], "none"
        if base[0] == "B":
            return toolchains["blood"], toolchains["clang"]
        text = toolchains["rust_llvm18" if base == "R2" else "rust"].splitlines()
        return text[0], text[-1]

    launches = defaultdict(list)
    cpu = defaultdict(list)
    samples = []
    for row in rows:
        if row["kind"] != "time":
            continue
        key = row["algo"], row["samples"], row["features"], row["variant"]
        times = [ns / row["inner"] for ns in row["samples_ns"]]
        launches[key].append(times)
        cpu[key].append(row["cpu_ns"] / row["wall_ns"])
        language, compiler = versions(row["variant"])
        build = builds[row["variant"].removesuffix("-again")]
        for rep, ns in enumerate(times):
            samples.append({
                "algorithm": row["algo"], "variant": row["variant"], "language_version": language,
                "compiler_version": compiler, "build_env": json.dumps(build.get("env", {})),
                "samples": row["samples"], "features": row["features"], "parameters": row.get("params", ""),
                "launch": row["launch"], "repetition": rep, "calls_per_sample": row["inner"],
                "time_ns": round(ns, 2), "cpu_time_ns": round(row["cpu_ns"] / row["inner"] / row["reps"], 2),
                "peak_rss_kb": row["peak_rss_kb"], "correctness": "pass", "cpu": env["cpu"],
            })
    write(out / "samples.csv", samples)

    counted = {(r["kind"], r["algo"], r["samples"], r["features"], r["variant"]): r for r in rows if r["kind"] in ("count", "load")}
    boot, summary = {}, []
    for key in sorted(launches):
        flat = sorted(x for launch in launches[key] for x in launch)
        boot[key] = bootstrap_medians(launches[key], rng)
        low, high = interval(boot[key])
        mean = statistics.fmean(flat)
        cv = 100 * statistics.stdev(flat) / mean
        row = dict(zip(("algorithm", "samples", "features", "variant"), key))
        row |= {
            "n": len(flat), "median_ns": statistics.median(flat), "ci_low_ns": low, "ci_high_ns": high,
            "mean_ns": mean, "min_ns": flat[0], "max_ns": flat[-1], "stdev_ns": statistics.stdev(flat),
            "cv_percent": cv, "p95_ns": percentile(flat, 0.95) if len(flat) >= 20 else "",
            "noisy": cv > NOISY_CV,
            "cpu_percent_mean": 100 * statistics.fmean(cpu[key]), "cpu_percent_max": 100 * max(cpu[key]),
        }
        full, load = counted.get(("count", *key)), counted.get(("load", *key))
        for name in ("instructions", "cycles", "branch_misses", "l1d_misses"):
            row[f"{name}_per_call"] = (full[name] - load[name]) / full["inner"] if full else ""
        row["peak_rss_kb"] = full["peak_rss_kb"] if full else ""
        row["algorithm_rss_kb"] = full["peak_rss_kb"] - load["peak_rss_kb"] if full else ""
        summary.append({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    write(out / "summary.csv", summary)

    medians = {k: statistics.median([x for launch in v for x in launch]) for k, v in launches.items()}
    ratios = []
    for config in sorted({k[:3] for k in launches}):
        for name, top, bottom in RATIOS:
            a, b = (*config, top), (*config, bottom)
            if a not in medians or b not in medians:
                continue
            low, high = interval([x / y for x, y in zip(boot[a], boot[b])])
            ratios.append({
                "algorithm": config[0], "samples": config[1], "features": config[2], "ratio": name,
                "value": round(medians[a] / medians[b], 4), "ci_low": round(low, 4), "ci_high": round(high, 4),
            })
    # Noise floor: how far identical programs drift apart.
    noise = sorted(abs(r["value"] - 1) for r in ratios if r["ratio"].startswith("noise"))
    floor = percentile(noise, 0.95) if noise else None
    for r in ratios:
        clear = r["ci_low"] > 1 or r["ci_high"] < 1
        if floor is None:
            r["verdict"] = "noise floor not measured"
        else:
            r["verdict"] = "different" if clear and abs(r["value"] - 1) > floor else "no clear difference"
    write(out / "ratios.csv", ratios)
    noisy = sum(r["noisy"] for r in summary)
    shown = "not measured" if floor is None else f"{100 * floor:.1f}%"
    print(f"{len(samples)} samples, {len(summary)} summaries, {noisy} noisy (CV > {NOISY_CV}%), noise floor {shown}")


if __name__ == "__main__":
    main()
