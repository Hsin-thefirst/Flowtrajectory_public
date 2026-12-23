#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONPATH=runs/t3-x4/code
task=$1
if [[ "$task" == train ]]; then
  arms=(control loop)
  task=${arms[$SLURM_ARRAY_TASK_ID]}
fi
exec flock -n "runs/t3-x4/$task.lock" .runtime/bin/python -Bu runs/t3-x4/code/x4.py "$task"

