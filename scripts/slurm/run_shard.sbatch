#!/bin/bash -l
# One planned job (scripts/plan_runs.py --slurm) as a Slurm batch job.
#
# Submit from the repository root, so that the job finds scripts/ and logs/. The resources below
# fit one shard: one GPU serving 8 parallel episodes, and about 1.5 CPU cores per episode for the
# model's Python tool (CP-SAT is multi-threaded). Add what your cluster needs (account, partition,
# GPU type) with plan_runs.py --sbatch-arg, or edit the lines below.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --job-name=murdoku-bench
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the murdoku-bench repository root}"
# Processes already holding the GPU explain "CUDA-capable device(s) is/are busy or unavailable"
# at vLLM start-up; rerun such a job, it is not a model failure.
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || true
exec bash scripts/run_local.sh
