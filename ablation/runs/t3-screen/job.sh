#!/bin/bash
#SBATCH -p acd_u
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1-00:00:00
#SBATCH -o runs/t3-screen/slurm-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
base=runs/t3-screen
if [[ $1 == audit ]]; then exec .runtime/bin/python -Bu "$base/code/audit.py"; fi
arm=$1
mkdir -p "$base/$arm"
exec flock -n "$base/$arm/job.lock" .runtime/bin/python -Bu "$base/code/screen.py" "$arm"
