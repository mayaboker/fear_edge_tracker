#!/bin/sh
# Compare thread settings with the same FEAR workload on the Radxa.
set -eu

repository=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
python="$repository/.venv/bin/python"
benchmark="$repository/scripts/benchmark_fear_radxa_kalman.py"
cd "$repository"

run_case() {
    label=$1
    shift
    printf '\n%s\n' "$label"
    env -u OPENBLAS_NUM_THREADS -u OMP_NUM_THREADS PYTHONPATH=src "$@" "$python" "$benchmark"
}

run_case 'Neither limit set'
run_case 'OpenBLAS only' OPENBLAS_NUM_THREADS=1
run_case 'OpenMP only' OMP_NUM_THREADS=1
run_case 'Both limits set to one' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
