"""Run the benchmark. Writes results/raw/<run id>.jsonl and .env.json.

Each launch visits every configuration in random order and runs its variants
back to back in random order, so slow drift affects all variants alike.
"""
import argparse
import datetime
import json
import os
import platform
import random
import sys
import time

from process import BENCH_CPU, DRIVER_CPU, run
from variants import ALIASES, BUILD, ROOT, base, command, language
from workloads import PHASES

DATA = ROOT / "datasets/generated"
PRIMARY = ["B0", "R0", "R6", "P0", "R1", "R2", "R0-again", "B0-again"]
SECONDARY = ["R3", "B1", "R4", "B2", "R5"]
COUNTED = ["B0", "R0", "R6", "P0", "R1", "R2"]
SAMPLE_NS = 10_000_000
# Data beyond the 1 MiB L2 cache is noisier, so its samples last longer.
LARGE_ELEMENTS = 131_072
LARGE_SAMPLE_NS = 50_000_000


def argv_for(variant, load, **flags):
    argv = [*command(variant), "--algo", load.algo]
    argv += ["--inputs", ",".join(str(DATA / f"{name}.bin") for name in load.inputs)]
    if load.params:
        argv += ["--params", load.params]
    for flag, value in flags.items():
        argv += [f"--{flag}", str(value)]
    return argv


def calibrate(variant, load):
    """Return (kernel calls per sample, time of one call in ns)."""
    target = LARGE_SAMPLE_NS if load.elements > LARGE_ELEMENTS and language(variant) != "python" else SAMPLE_NS
    inner = 1
    while True:
        slow = language(variant) == "python"
        out, _ = run(argv_for(variant, load, warmup=0 if slow else 1, reps=1 if slow else 2, inner=inner))
        fastest = max(1, min(out["samples_ns"]))
        if fastest >= 500_000:
            return max(1, -(-target * inner // fastest)), fastest / inner
        inner = max(inner * 2, inner * 1_000_000 // fastest)


def environment():
    def read(path):
        with open(path) as handle:
            return handle.read()

    model = next(line.split(":", 1)[1].strip() for line in read("/proc/cpuinfo").splitlines() if "model name" in line)
    return {
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "cpu": model,
        "kernel": platform.release(),
        "loadavg_at_start": os.getloadavg(),
        "bench_cpu": BENCH_CPU,
        "sample_target_ns": [SAMPLE_NS, LARGE_SAMPLE_NS],
        "builds": json.loads((BUILD / "builds.json").read_text()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--launches", type=int, default=10, help="process launches for Rust and Blood")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--only", default="", help="comma-separated algorithm names")
    parser.add_argument("--variants", default="", help="comma-separated variants to run on every size")
    parser.add_argument("--max-samples", type=int, default=0, help="skip larger problem sizes")
    cfg = parser.parse_args()
    os.sched_setaffinity(0, {DRIVER_CPU})

    loads = [w for w in PHASES[cfg.phase]() if (not cfg.only or w.algo in cfg.only.split(",")) and (not cfg.max_samples or w.samples <= cfg.max_samples)]
    gate = json.loads((BUILD / "verify.json").read_text())
    builds = json.loads((BUILD / "builds.json").read_text())["variants"]
    raw = ROOT / "results/raw" / f"{cfg.run_id}.jsonl"
    if raw.exists():
        sys.exit(f"{raw} exists; choose another run id")

    def checked(variant, load):
        entry = gate.get(f"{base(variant)}|{load.key}")
        if not entry or entry["sha256"] != builds[base(variant)]["sha256"] or entry["status"].startswith("FAIL"):
            sys.exit(f"{variant} {load.key} has not passed scripts/verify.py for this build")
        return entry["checksum"]

    def protocol(variant, call_ns):
        """Return (launches, warm-up samples, samples)."""
        if language(variant) == "python":
            # A call of a second or more warms the interpreter up by itself.
            return max(1, cfg.launches // 2), 0 if call_ns >= 1e9 else 1, 2
        launches = cfg.launches if variant in PRIMARY or cfg.variants else max(1, cfg.launches // 2)
        return (launches, 1, min(3, cfg.reps)) if call_ns >= LARGE_SAMPLE_NS else (launches, 3, cfg.reps)

    jobs = {w: PRIMARY + (SECONDARY if w.secondary else []) for w in loads}
    if cfg.variants:
        jobs = {w: cfg.variants.split(",") for w in loads}
    counted = [v for v in COUNTED if not cfg.variants or v in cfg.variants.split(",")]
    expected = {(v, w): checked(v, w) for w, variants in jobs.items() for v in variants}
    env = environment()
    started = time.monotonic()
    calibrated = {(v, w): calibrate(v, w) for w, variants in jobs.items() for v in map(base, variants)}
    rng = random.Random(20261230)

    with raw.open("w") as sink:
        def record(kind, variant, load, launch, out, process, **extra):
            row = {"kind": kind, "variant": variant, "algo": load.algo, "samples": load.samples,
                   "features": load.features, "params": load.params, "launch": launch, **extra, **out, **process}
            sink.write(json.dumps(row) + "\n")

        def verified(variant, load, out):
            if out["checksum"] != expected[variant, load]:
                sys.exit(f"{variant} {load.key}: output differs from the verified output")
            return out

        for launch in range(cfg.launches):
            for load in rng.sample(loads, len(loads)):
                for variant in rng.sample(jobs[load], len(jobs[load])):
                    calls, call_ns = calibrated[base(variant), load]
                    launches, warmup, reps = protocol(variant, call_ns)
                    if launch >= launches:
                        continue
                    out, process = run(argv_for(variant, load, warmup=warmup, reps=reps, inner=calls))
                    record("time", variant, load, launch, verified(variant, load, out), process, inner=calls, reps=reps)
            print(f"launch {launch + 1}/{cfg.launches} done, {time.monotonic() - started:.0f} s", flush=True)

        # Counters and memory: full run minus a run that only loads the data.
        for load in loads:
            for variant in counted:
                calls, _ = calibrated[variant, load]
                full, full_process = run(argv_for(variant, load, warmup=0, reps=1, inner=calls), counters=True)
                record("count", variant, load, 0, verified(variant, load, full), full_process, inner=calls, reps=1)
                out, process = run(argv_for(variant, load, mode="load"), counters=True)
                record("load", variant, load, 0, out, process, inner=0, reps=0)
        noop = type(loads[0])("noop", (), 0, 0, False)
        for launch in range(20):
            for variant in rng.sample(counted, len(counted)):
                out, process = run([*command(variant), "--algo", "noop", "--mode", "load"])
                record("startup", variant, noop, launch, out, process, inner=0, reps=0)
    env["loadavg_at_end"] = os.getloadavg()
    env["duration_s"] = round(time.monotonic() - started)
    raw.with_suffix(".env.json").write_text(json.dumps(env, indent=1) + "\n")
    print(f"wrote {raw.relative_to(ROOT)} in {env['duration_s']} s")


if __name__ == "__main__":
    main()
