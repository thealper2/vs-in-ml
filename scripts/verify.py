"""Correctness gate: every variant must reproduce the Python output.

Algorithms that use only + - * / and sqrt, in the same order everywhere, must
be bit-identical. Only those calling the standard exp and ln get a tolerance.
Results go to build/verify.json, which bench.py needs.
"""
import concurrent.futures
import hashlib
import json
import subprocess
import sys

from compare import compare
from variants import BUILD, ROOT, VARIANTS, command
from workloads import everything

DATA = ROOT / "datasets/generated"
OUT = ROOT / "results/verify"


def check_datasets():
    files = json.loads((ROOT / "datasets/manifest.json").read_text())["files"]
    for name, entry in files.items():
        if hashlib.sha256((DATA / f"{name}.bin").read_bytes()).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{name}: data does not match datasets/manifest.json")


def run_verify(variant, load):
    out = OUT / f"{load.key.replace('/', '-')}.{variant}.bin"
    inputs = ",".join(str(DATA / f"{name}.bin") for name in load.inputs)
    argv = [*command(variant), "--algo", load.algo, "--inputs", inputs, "--mode", "verify", "--out", str(out)]
    if load.params:
        argv += ["--params", load.params]
    done = subprocess.run(argv, capture_output=True, text=True)
    if done.returncode:
        return out, None, f"FAIL: exit {done.returncode}: {done.stderr.strip()}"
    return out, json.loads(done.stdout)["checksum"], None


def verify(load):
    reference, checksum, error = run_verify("P0", load)
    if error:
        return {("P0", load.key): {"status": error}}
    results = {("P0", load.key): {"status": "reference", "checksum": checksum}}
    for variant in VARIANTS:
        if variant == "P0":
            continue
        out, checksum, error = run_verify(variant, load)
        results[variant, load.key] = {"status": error or compare(reference, out, load.exact), "checksum": checksum}
        out.unlink(missing_ok=True)
    return results  # the P0 output stays for tests/numpy_reference.py


def main():
    check_datasets()
    OUT.mkdir(parents=True, exist_ok=True)
    builds = json.loads((BUILD / "builds.json").read_text())["variants"]
    record, failures = {}, []
    loads = sorted(everything(), key=lambda w: -w.elements)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:  # about 7 GB at worst
        for results in pool.map(verify, loads):
            for (variant, key), result in results.items():
                record[f"{variant}|{key}"] = {**result, "sha256": builds[variant]["sha256"]}
                if result["status"].startswith("FAIL"):
                    failures.append(f"{variant} {key}: {result['status']}")
    (BUILD / "verify.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    identical = sum(r["status"] == "identical" for r in record.values())
    close = sum(r["status"] == "within tolerance" for r in record.values())
    print(f"{len(loads)} configurations, {len(record) - len(loads)} checks: "
          f"{identical} bit-identical, {close} within tolerance, {len(failures)} failed")
    print("\n".join(failures))
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
