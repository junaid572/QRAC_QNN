#!/bin/bash
# Train all six settings of the paper, 20 runs (seeds 1-20) each, one run at a time.
# Finished runs are skipped. Usage: bash run_all.sh [python] [out_dir]
# On a 16 GB GPU a 12-qubit run takes about 15-22 min and a 9-qubit run about 2 min.
# If GPU memory runs out, add e.g. --chunk 16384 to the command below.
PY=${1:-python}
OUT=${2:-results/runs}
cd "$(dirname "$0")"
for s in qrac_12 EC_12 qrac_9 EC_9 sum_12 sum_9; do
  for k in $(seq 1 20); do
    [ -f "$OUT/$s/seed$k/summary.json" ] && continue
    echo "$(date +%T) $s seed $k"
    "$PY" qrac_qnn.py --setting $s --seed $k --data data --out "$OUT" > /dev/null || exit 1
  done
done
