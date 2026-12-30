#!/bin/sh
# Reproduce everything: sh scripts/run_all.sh RUN_ID
# Set NUMPY_PYTHON to an interpreter with NumPy for the independent check.
set -eu
cd "$(dirname "$0")/.."
run_id=${1:?usage: run_all.sh RUN_ID}
blood=${BLOOD:-$HOME/.blood/bin/blood}
python3 datasets/generate.py
python3 scripts/build.py
(cd rust && cargo +stable test --release --quiet --offline)
(cd blood && "$blood" test --release)
(cd python && python3 -m unittest -q tests.test_numerical tests.test_models tests.test_clusters_and_trees tests.test_advanced)
python3 tests/test_gate.py
python3 scripts/verify.py
"${NUMPY_PYTHON:-python3}" tests/numpy_reference.py
python3 scripts/compile_time.py
for phase in a b1 b2 c; do
    python3 scripts/bench.py "$run_id-$phase" --phase "$phase"
    python3 analysis/analyze_results.py "$run_id-$phase"
done
python3 scripts/hint_experiment.py
# combine.py names the runs behind the report; edit RUNS there to use this run.
