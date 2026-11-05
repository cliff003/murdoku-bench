#!/usr/bin/env bash
# Run one planned job (an env file written by scripts/plan_runs.py) on this machine.
#
#   ENV_FILE=jobs/qwen3.5-4b-think.native-shard-01.env bash scripts/run_local.sh
#
# Machine-specific paths come from the environment or from local.env at the repository root, which
# scripts/setup_env.sh writes (local.env.example lists the settings):
#   MURDOKU_LAB    Murdoku Lab checkout with its grader environment (.venv) and the scientific
#                  Python runtime for the model's tool calls (.tool-env); scripts/setup_env.sh builds them
#   VLLM           the vLLM executable (default: vllm on PATH)
#   PYTHON         the grader's Python (default: $MURDOKU_LAB/.venv/bin/python)
#   TOOL_RUNTIME   the tool runtime (default: $MURDOKU_LAB/.tool-env)
#   RUNS_DIR       where shard results go (default: runs/ in this repository)
#   AGENT_HORIZON  optional Agent Horizon checkout, recorded in each manifest
#   KIT_NODE, KIT_RASTER_ROOT  the screenshot track's rasterizer; scripts/setup_env.sh builds it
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

: "${MURDOKU_LAB:?set MURDOKU_LAB in local.env; scripts/setup_env.sh builds a checkout and writes the file}"
export MURDOKU_LAB AGENT_HORIZON="${AGENT_HORIZON:-}"
export VLLM="${VLLM:-vllm}"
export PYTHON="${PYTHON:-$MURDOKU_LAB/.venv/bin/python}"
export TOOL_RUNTIME="${TOOL_RUNTIME:-$MURDOKU_LAB/.tool-env}"
if [ ! -x "$PYTHON" ]; then
    echo "error: $PYTHON is not executable; run scripts/setup_env.sh or set MURDOKU_LAB" >&2
    exit 1
fi
# Stops the job before it loads a model if the run would be wasted. Above all, a tool runtime that fails
# in the sandbox does not crash anything: every run_python call errors and the model just scores lower.
if [ -n "${BENCH_MODULE:-}" ]; then
    "$PYTHON" "$REPO/scripts/check_env.py" --vision
else
    "$PYTHON" "$REPO/scripts/check_env.py"
fi
# Screenshot inputs: each image the shard references (and the probe's S-off partners) must exist and match
# the dataset's receipt.json. check_assets.py is self-contained, hence -I.
if [ -n "${ASSET_ROOT:-}" ]; then
    "$PYTHON" -I "$REPO/vision/check_assets.py" --input "$INPUT" --asset-root "$ASSET_ROOT" \
        ${PROBE_PERMUTATION:+--permutation "$PROBE_PERMUTATION"} ${PROBE_FULL_DIR:+--full-dir "$PROBE_FULL_DIR"}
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
