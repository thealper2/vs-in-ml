"""Time clean release builds with empty caches. Writes results/raw/compile.json."""
import json
import os
import statistics
import tempfile
import time

from variants import ROOT, run_build

BUILDS = 5


def main():
    record = {}
    for variant in ("B0", "R0", "R1", "R2"):
        times = []
        for _ in range(BUILDS):
            with tempfile.TemporaryDirectory() as folder:
                env = {"BLOOD_CACHE_DIR": f"{folder}/cache", "BLOOD_OBJ_CACHE": "0"}
                start = time.perf_counter()
                run_build(variant, f"{folder}/build", env if variant[0] == "B" else None)
                times.append(time.perf_counter() - start)
        record[variant] = times
        print(f"{variant}: median {statistics.median(times):.2f} s, range {min(times):.2f}-{max(times):.2f} s")
    record["loadavg"] = os.getloadavg()
    (ROOT / "results/raw/compile.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
