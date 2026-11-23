#!/usr/bin/env bash
# Serve one model with vLLM on this machine and evaluate one shard of Murdoku queries under the
# benchmark protocol (docs/protocol.md). Works on any Linux machine with a GPU: scripts/run_local.sh
# and scripts/slurm/run_shard.sbatch set the environment and call this script.
#
# Required: MODEL, INPUT (query JSONL), OUT (new directory for this shard).
# Everything else has a default; the protocol defaults are the lab profile of bench/models.json.
#
# Screenshot runs (docs/vision.md) also set ASSET_ROOT and BENCH_MODULE, and the perception probe the
# PROBE_* values. All are empty for text runs. The v2 profiles add TOOL_EXIT and SAMPLING_SOURCE/SAMPLING_URL,
# and casebook screenshot runs KIT_FRAME_STYLE (docs/protocol.md); the manifest records them when set.
#
# SERVE_MODE=print-serve prints the vLLM serve arguments this environment would use
# (NUL-separated) and exits; INPUT and OUT are not needed then.
# SERVE_MODE=api is for models behind an API: no server is started, and the request filter named by
# REQUEST_FILTER (anthropic) answers the harness's requests itself. endpoint.json names MODEL and a
# placeholder URL, and manifest.json records the API settings instead of a serve command.
set -euo pipefail

: "${MODEL:?set MODEL to a Hugging Face model id or local path (with SERVE_MODE=api, the API model id)}"
if [ "${SERVE_MODE:-}" != print-serve ]; then
    : "${INPUT:?set INPUT to a query JSONL file}"
    : "${OUT:?set OUT to a new output directory}"
fi

MURDOKU_LAB="${MURDOKU_LAB:-$PWD}"            # Murdoku Lab checkout (grader and evaluator)
AGENT_HORIZON="${AGENT_HORIZON:-}"            # optional, recorded in the manifest
VLLM="${VLLM:-vllm}"                          # vLLM executable
PYTHON="${PYTHON:-$MURDOKU_LAB/.venv/bin/python}"
TOOL_RUNTIME="${TOOL_RUNTIME:-$MURDOKU_LAB/.tool-env}"
RUN_NAME="${RUN_NAME:-$(basename "$MODEL")}"
PROFILE="${PROFILE:-lab}"                     # label only; the values below define the profile
REVISION="${REVISION:-}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_xml}"
REASONING_PARSER="${REASONING_PARSER:-}"
VLLM_ARGS="${VLLM_ARGS:-}"                    # extra serve flags, split on whitespace
THINKING="${THINKING:-0}"
PARALLEL="${PARALLEL:-8}"
CONTEXT="${CONTEXT:-65536}"
CLEAR_TRIGGER="${CLEAR_TRIGGER:-49152}"
CLEAR_TARGET="${CLEAR_TARGET:-32768}"
TURNS="${TURNS:-100}"
TOKENS="${TOKENS:-10240}"
GEN_LIMIT="${GEN_LIMIT:-300000}"
PYTHON_TIMEOUT="${PYTHON_TIMEOUT:-120}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
TOP_K="${TOP_K:--1}"
MIN_P="${MIN_P:-0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1}"
PRESERVE_THINKING="${PRESERVE_THINKING:-0}"
CONTEXT_FEEDBACK="${CONTEXT_FEEDBACK:-0}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"     # seconds per model request; too short turns long turns into infrastructure failures
EPISODE_TIMEOUT="${EPISODE_TIMEOUT:-0}"        # wall-clock seconds per puzzle, 0 for no limit (see run_episodes.py)
SEED="${SEED:-42}"
ASSET_ROOT="${ASSET_ROOT:-}"                  # directory holding images/ and receipt.json (data/hf)
BENCH_MODULE="${BENCH_MODULE:-}"              # vision_bench, perception_probe, or empty for the lab harness
PROBE_GROUPS="${PROBE_GROUPS:-}"              # perception_probe only: comma-separated group names
PROBE_PERMUTATION="${PROBE_PERMUTATION:-}"    # perception_probe only: probe_permutation.json for S-off
PROBE_FULL_DIR="${PROBE_FULL_DIR:-}"          # perception_probe only: full-observation asset root for VF-off
KIT_FRAME_STYLE="${KIT_FRAME_STYLE:-}"        # vision_bench only: fluent (default) or casebook frames
TOOL_EXIT="${TOOL_EXIT:-}"                    # observation: a Python tool exit is a tool result (native-v2)
SAMPLING_SOURCE="${SAMPLING_SOURCE:-}"        # where the run's sampling values come from (native-v2)
SAMPLING_URL="${SAMPLING_URL:-}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.92}"
# Requests vLLM may batch. Only PARALLEL are ever in flight, but vLLM's default (1024) also
# sets how many Mamba state blocks a hybrid model reserves; Qwen3.8-27B on an 80 GB card has
# room for 355, so start-up failed with the default.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$(( PARALLEL > 32 ? PARALLEL : 32 ))}"
VLLM_START_TIMEOUT="${VLLM_START_TIMEOUT:-3600}"   # first runs include the weight download

# Built before INPUT and OUT are touched, so print-serve needs neither; nothing here depends on them.
serve=(serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name "$MODEL"
       --max-model-len "$CONTEXT" --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_NUM_SEQS"
       --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
if [ -n "$REVISION" ]; then
    serve+=(--revision "$REVISION" --tokenizer-revision "$REVISION")
fi
if [ -n "$REASONING_PARSER" ]; then
    serve+=(--reasoning-parser "$REASONING_PARSER")
fi
if [ -n "$VLLM_ARGS" ]; then
    read -r -a extra <<<"$VLLM_ARGS"
    serve+=("${extra[@]}")
fi

case "${SERVE_MODE:-}" in
    "") ;;
    print-serve)
        printf '%s\0' "${serve[@]}"
        exit 0
        ;;
    api)
        case "${REQUEST_FILTER:-}" in
            anthropic) ;;
            *)
                echo "error: SERVE_MODE=api needs REQUEST_FILTER=anthropic to answer the harness's requests" >&2
                exit 2
                ;;
        esac
        ;;
    *)
        echo "error: unknown SERVE_MODE '$SERVE_MODE' (empty, print-serve or api)" >&2
        exit 2
        ;;
esac

INPUT=$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")
if [ -n "$ASSET_ROOT" ]; then
    if [ ! -d "$ASSET_ROOT" ]; then
        echo "error: ASSET_ROOT $ASSET_ROOT is not a directory" >&2
        exit 2
    fi
    ASSET_ROOT=$(cd "$ASSET_ROOT" && pwd)
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [ -e "$OUT/attempts" ]; then
    echo "error: $OUT/attempts already exists; every shard run needs a fresh OUT" >&2
    exit 2
fi

# Harness flags. run_episodes.py adds --input, --out and --parallel 1 for each puzzle, runs
# PARALLEL puzzles at a time and enforces EPISODE_TIMEOUT.
BENCH_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bench=(--endpoint "$OUT/endpoint.json" --seed "$SEED"
       --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K" --min-p "$MIN_P"
       --presence-penalty "$PRESENCE_PENALTY" --repetition-penalty "$REPETITION_PENALTY"
       --tokens "$TOKENS" --turns "$TURNS" --context "$CONTEXT" --context-clear
       --clear-trigger "$CLEAR_TRIGGER" --clear-target "$CLEAR_TARGET"
       --generation-limit "$GEN_LIMIT" --request-timeout "$REQUEST_TIMEOUT"
       --workspace --python-timeout "$PYTHON_TIMEOUT")
if [ "$THINKING" = 1 ]; then
    bench+=(--thinking)
fi
if [ "$PRESERVE_THINKING" = 1 ]; then
    bench+=(--preserve-thinking)
fi
if [ "$CONTEXT_FEEDBACK" = 1 ]; then
    bench+=(--context-feedback)
fi
# The lab harness resolves relative image references against --asset-root.
if [ -n "$ASSET_ROOT" ]; then
    bench+=(--asset-root "$ASSET_ROOT")
fi
# --bench-module is run_episodes.py's own flag, so it goes before '--'; after it the lab
# harness would reject it as unknown.
runner=("$BENCH_DIR/run_episodes.py" --input "$INPUT" --out "$OUT/attempts" --parallel "$PARALLEL"
        --episode-timeout "$EPISODE_TIMEOUT")
if [ -n "$BENCH_MODULE" ]; then
    runner+=(--bench-module "$BENCH_MODULE")
fi
if [ -n "$TOOL_EXIT" ]; then
    runner+=(--tool-exit "$TOOL_EXIT")
fi
runner+=(-- "${bench[@]}")

# Provenance: everything needed to reproduce or audit this shard.
vllm_python="$(dirname "$(command -v "$VLLM")")/python"
export RUN_NAME PROFILE MODEL REVISION TOOL_PARSER REASONING_PARSER VLLM_ARGS THINKING PARALLEL \
    CONTEXT CLEAR_TRIGGER CLEAR_TARGET TURNS TOKENS GEN_LIMIT PYTHON_TIMEOUT TEMPERATURE \
    TOP_P TOP_K MIN_P PRESENCE_PENALTY REPETITION_PENALTY PRESERVE_THINKING CONTEXT_FEEDBACK \
    REQUEST_TIMEOUT EPISODE_TIMEOUT SEED INPUT OUT \
    ASSET_ROOT BENCH_MODULE PROBE_GROUPS PROBE_PERMUTATION PROBE_FULL_DIR \
    KIT_FRAME_STYLE TOOL_EXIT SAMPLING_SOURCE SAMPLING_URL
# The vLLM environment has the models' image processors; vision/image_tokens.py runs them there.
export KIT_VLLM_PYTHON="$vllm_python"
export MANIFEST_VLLM_VERSION="$("$vllm_python" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null || echo unknown)"
export MANIFEST_TORCH_VERSION="$("$vllm_python" -c 'import importlib.metadata as m; print(m.version("torch"))' 2>/dev/null || echo unknown)"
export MANIFEST_LAB_COMMIT="$(git -C "$MURDOKU_LAB" describe --always --dirty --abbrev=40 2>/dev/null || echo unknown)"
export MANIFEST_AH_COMMIT="$( [ -n "$AGENT_HORIZON" ] && git -C "$AGENT_HORIZON" describe --always --dirty --abbrev=40 2>/dev/null || echo unknown)"
export MANIFEST_BENCH_COMMIT="$(git -C "$BENCH_DIR" describe --always --dirty --abbrev=40 2>/dev/null || echo unknown)"
export MANIFEST_GPU="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1 || echo unknown)"
export MANIFEST_SERVE="${serve[*]}"
export MANIFEST_BENCH="${runner[*]}"
if [ "${SERVE_MODE:-}" = api ]; then
    export SERVE_MODE REQUEST_FILTER
fi
"$PYTHON" - <<'PY'
import datetime, hashlib, json, os, socket
env = os.environ
rows = 0
observations, views = {"text": 0, "vision": 0}, {}
with open(env["INPUT"], encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        rows += 1
        row = json.loads(line)
        query = row.get("query", row)
        kind = query.get("murdoku_observation", "text")
        observations[kind] = observations.get(kind, 0) + 1
        if "murdoku_view" in query:
            views[query["murdoku_view"]] = views.get(query["murdoku_view"], 0) + 1
digest = hashlib.sha256(open(env["INPUT"], "rb").read()).hexdigest()
manifest = {
    "run_name": env["RUN_NAME"],
    "profile": env["PROFILE"],
    "model": env["MODEL"],
    "revision": env["REVISION"] or None,
    "thinking": env["THINKING"] == "1",
    "tool_parser": env["TOOL_PARSER"],
    "reasoning_parser": env["REASONING_PARSER"] or None,
    "vllm_args": env["VLLM_ARGS"],
    "input": env["INPUT"],
    "input_rows": rows,
    "input_sha256": digest,
    "input_observations": observations,
    "input_views": views,
    "asset_root": env["ASSET_ROOT"] or None,
    "bench_module": env["BENCH_MODULE"] or "murdoku_lab.evaluation.tools",
    "probe_groups": env["PROBE_GROUPS"] or None,
    "probe_permutation": env["PROBE_PERMUTATION"] or None,
    "probe_full_dir": env["PROBE_FULL_DIR"] or None,
    "protocol": {k.lower(): env[k] for k in (
        "CONTEXT", "CLEAR_TRIGGER", "CLEAR_TARGET", "TURNS", "TOKENS", "GEN_LIMIT",
        "PYTHON_TIMEOUT", "REQUEST_TIMEOUT", "EPISODE_TIMEOUT", "TEMPERATURE", "TOP_P", "TOP_K", "MIN_P",
        "PRESENCE_PENALTY", "REPETITION_PENALTY", "PRESERVE_THINKING", "CONTEXT_FEEDBACK",
        "SEED", "PARALLEL")},
    "versions": {
        "murdoku_lab": env["MANIFEST_LAB_COMMIT"],
        "agent_horizon": env["MANIFEST_AH_COMMIT"],
        "murdoku_bench": env["MANIFEST_BENCH_COMMIT"],
        "vllm": env["MANIFEST_VLLM_VERSION"],
        "torch": env["MANIFEST_TORCH_VERSION"],
    },
    "serve_command": "vllm " + env["MANIFEST_SERVE"],
    "bench_command": "python " + env["MANIFEST_BENCH"],
    "host": socket.gethostname(),
    "gpu": env["MANIFEST_GPU"],
    "slurm_job_id": env.get("SLURM_JOB_ID"),
    "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
# Recorded only when set (the v2 profiles and casebook frames), so other manifests keep their keys.
if env.get("SAMPLING_SOURCE") or env.get("SAMPLING_URL"):
    manifest["sampling_source"] = env.get("SAMPLING_SOURCE") or None
    manifest["sampling_url"] = env.get("SAMPLING_URL") or None
if env.get("TOOL_EXIT"):
    manifest["protocol"]["tool_exit"] = env["TOOL_EXIT"]
if env.get("KIT_FRAME_STYLE"):
    manifest["frame_style"] = env["KIT_FRAME_STYLE"]
if env.get("SERVE_MODE") == "api":
    # No server: anthropic_filter.py answers the requests. Never record the key.
    import importlib.metadata, sys
    if env.get("ANTHROPIC_SDK_PATH"):
        sys.path.append(env["ANTHROPIC_SDK_PATH"])
    try:
        sdk = importlib.metadata.version("anthropic")
    except importlib.metadata.PackageNotFoundError:
        sdk = None
    manifest["serve_command"] = None
    manifest["gpu"] = None
    manifest["api"] = {
        "request_filter": env["REQUEST_FILTER"],
        "model": env["MODEL"],
        "effort": env.get("ANTHROPIC_EFFORT", "high"),
        "thinking": {"type": "adaptive", "display": "summarized"},
        "prompt_cache": "automatic, 5-minute TTL",
        "budget_usd": float(env["ANTHROPIC_BUDGET_USD"]) if env.get("ANTHROPIC_BUDGET_USD") else None,
        "anthropic_sdk": sdk,
        "ignored_protocol_keys": ["temperature", "top_p", "top_k", "min_p", "presence_penalty",
                                  "repetition_penalty", "seed"],
        # cost.jsonl: usage and cost per request; requests.jsonl: what each request carried
        # (check it with: python bench/anthropic_filter.py check-audit requests.jsonl)
        "logs": ["cost.jsonl", "requests.jsonl"],
        "refusals": "termination 'refusal', a model failure (run_episodes.py)",
    }
with open(os.path.join(env["OUT"], "manifest.json"), "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2)
PY

if [ "${SERVE_MODE:-}" = api ]; then
    # The filter intercepts both paths, so this host is never contacted (.invalid never resolves).
    printf '{"base_url": "http://model-api.invalid/v1", "model": "%s"}\n' "$MODEL" >"$OUT/endpoint.json"
    echo "[run_shard] no model server: the $REQUEST_FILTER request filter answers for $MODEL"
else
"$VLLM" "${serve[@]}" >"$OUT/vllm.log" 2>&1 &
vllm_pid=$!
trap 'kill "$vllm_pid" 2>/dev/null || true' EXIT

echo "[run_shard] waiting for vLLM ($MODEL) on port $PORT"
deadline=$((SECONDS + VLLM_START_TIMEOUT))
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    if ! kill -0 "$vllm_pid" 2>/dev/null; then
        echo "[run_shard] vLLM exited during start-up; last log lines:" >&2
        tail -50 "$OUT/vllm.log" >&2
        exit 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
        echo "[run_shard] vLLM not healthy after ${VLLM_START_TIMEOUT}s" >&2
        exit 1
    fi
    sleep 10
done
printf '{"base_url": "http://127.0.0.1:%s/v1", "model": "%s"}\n' "$PORT" "$MODEL" >"$OUT/endpoint.json"
fi

echo "[run_shard] evaluating $(wc -l <"$INPUT") queries from $INPUT"
status=0
(cd "$MURDOKU_LAB" && MURDOKU_TOOL_RUNTIME="$TOOL_RUNTIME" "$PYTHON" "${runner[@]}") || status=$?

printf '{"exit_status": %d, "finished_at": "%s"}\n' "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$OUT/done.json"
echo "[run_shard] finished with status $status; results in $OUT"
exit "$status"
