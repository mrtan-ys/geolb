#!/usr/bin/env bash
# Run several group configs one after another with one numerical thread each.
# Usage: scripts/run_group_stream.sh configs/a.yaml configs/b.yaml ...
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
for cfg in "$@"; do
  name=$(basename "$cfg" .yaml)
  uv run python scripts/run_group_experiments.py "$cfg" >> "results/group/logs/$name.log" 2>&1
done
