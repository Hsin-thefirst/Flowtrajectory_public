#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONPATH=runs/v3-confirm/code
base=runs/v3-confirm
case "$1" in
  check) exec .runtime/bin/python -Bu "$base/code/check.py";;
  combo)
    flock -n "$base/combo.lock" .runtime/bin/python -Bu "$base/code/architecture.py" A01G1
    exec .runtime/bin/python -Bu "$base/code/select_package.py"
    ;;
  formal)
    seeds=(19 42 73)
    index=$SLURM_ARRAY_TASK_ID
    role=control
    if (( index >= 3 )); then role=candidate; fi
    seed=${seeds[index%3]}
    exec flock -n "$base/$role-$seed.lock" .runtime/bin/python -Bu "$base/code/formal.py" "$role" "$seed"
    ;;
  report) exec .runtime/bin/python -Bu "$base/code/final_report.py";;
esac
