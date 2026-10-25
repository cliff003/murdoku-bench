#!/usr/bin/env bash
# Run one planned job (an env file written by scripts/plan_runs.py) on this machine.
#
#   ENV_FILE=jobs/qwen3.5-4b-think.native-shard-01.env bash scripts/run_local.sh
#
# Machine-specific paths come from the environment or from local.env at the repository root
# (copy local.env.example):
#   MURDOKU_LAB    Murdoku Lab checkout with its grader environment (.venv) and the scientific
#                  Python runtime for the model's tool calls (.tool-env); v0.2.0, commit 52f85f1
#   VLLM           the vLLM executable (default: vllm on PATH)
#   PYTHON         the grader's Python (default: $MURDOKU_LAB/.venv/bin/python)
#   TOOL_RUNTIME   the tool runtime (default: $MURDOKU_LAB/.tool-env)
#   RUNS_DIR       where shard results go (default: runs/ in this repository)
#   AGENT_HORIZON  optional Agent Horizon checkout, recorded in each manifest
# OUT and PORT may also be set; by default OUT is RUNS_DIR/<run name>/<input>-<job id or time>.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${ENV_FILE:?set ENV_FILE to an env file written by scripts/plan_runs.py}"
if [ -f "$REPO/local.env" ]; then
    # shellcheck disable=SC1091
    source "$REPO/local.env"
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

: "${MURDOKU_LAB:?set MURDOKU_LAB to a Murdoku Lab checkout (v0.2.0, commit 52f85f1)}"
export MURDOKU_LAB AGENT_HORIZON="${AGENT_HORIZON:-}"
export VLLM="${VLLM:-vllm}"
export PYTHON="${PYTHON:-$MURDOKU_LAB/.venv/bin/python}"
export TOOL_RUNTIME="${TOOL_RUNTIME:-$MURDOKU_LAB/.tool-env}"
if ! command -v "$VLLM" >/dev/null; then
    echo "error: vLLM executable '$VLLM' not found; set VLLM" >&2
    exit 1
fi
# The model's Python tool runs in a bubblewrap sandbox; without it every run_python call fails.
if ! (command -v bwrap >/dev/null && bwrap --ro-bind / / --dev /dev --proc /proc true 2>/dev/null); then
    echo "error: bubblewrap is unavailable on $(hostname); the model's Python tool would fail" >&2
    exit 1
fi

# The vLLM environment need not be activated: put its bin/ (ninja for kernel builds) on PATH.
# vLLM's FlashInfer sampler would need a JIT build at start-up; the reported runs used PyTorch's.
export PATH="$(dirname "$(command -v "$VLLM")"):$PATH" VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

stamp="${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUNS_DIR="${RUNS_DIR:-$REPO/runs}"
export OUT="${OUT:-$RUNS_DIR/$RUN_NAME/$(basename "${INPUT%.jsonl}")-$stamp}"
# One port per job, so several jobs can share a node.
export PORT="${PORT:-$((20000 + ${SLURM_JOB_ID:-$$} % 10000))}"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv 2>/dev/null || true
exec bash "$REPO/bench/run_shard.sh"
