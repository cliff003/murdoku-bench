# Try it on your own machine

Follow the steps in order. Each one says what to run, how long it takes and what passing looks like, so you can tell for
yourself whether everything works. There is nothing to send to anyone. Without a GPU, stop after step 4.

| Step | What it shows | GPU | Time |
|---|---|---|---|
| 1 | The pinned environments build on this machine | No | 3 minutes, plus the first download of about 8 GB |
| 2 | The inputs rebuild to the same bytes as the reported runs | No | 1 minute |
| 3 | The unit tests pass, and nothing machine-specific is in the repository | No | Under 1 minute |
| 4 | Both tracks run end to end against scripted model servers | No | 5 minutes |
| 5 | A real model plays the text track | One | 25 minutes, plus the first download of the model (9.3 GB) |
| 6 | A real model plays the screenshot track | One | 20 minutes |

Steps 5 and 6 test whether the run is sound, not how good the model is. Qwen3.5-4B solves few puzzles, and the 15-turn limit
of these short runs ends most episodes early, so **the number solved does not count**.

Run every command from the repository root. Running a step again is safe: steps 1 and 2 finish what is missing and leave
the rest alone. Everything these steps write is ignored by git.

## Before you start

- **For every step:** Linux x86-64, `git`, `curl`, `tar`, `bubblewrap` (the command is `bwrap`), Python 3.9 or newer, and
  [uv](https://docs.astral.sh/uv/), which you can install with `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- **For steps 5 and 6:** one NVIDIA GPU with 80 GB of memory and a driver for CUDA 13, 12 CPU cores and 96 GB of memory. The
  text run of step 5 has also passed on a 48 GB card.
- **Disk:** about 9 GB and 85,000 files in `third_party/`, 0.3 GB in `data/`, as much again in uv's cache, and 9.3 GB for the model.

If your home directory has a small quota, keep the repository on a larger disk and move the caches there before step 1:

```bash
export UV_CACHE_DIR=/large/disk/uv-cache UV_PYTHON_INSTALL_DIR=/large/disk/uv-python HF_HOME=/large/disk/hf-cache
```

## 1. Build the environments

```bash
bash scripts/setup_env.sh
```

Without a GPU, add `--no-vllm`: this skips the model server and its 8 GB, and steps 2 to 4 still work.

**Pass:** the last line is `0 failed, 0 warnings`.

If you set `HF_HOME` above, also keep it for later shells and jobs:

```bash
echo "export HF_HOME=$HF_HOME" >> local.env
```

## 2. Build the inputs

```bash
bash scripts/prepare_sets.sh
```

**Pass:** the last line is `all inputs match the reported runs`.

## 3. Unit tests and the release scan

```bash
python3 -m unittest discover -s tests
python3 -m unittest discover -s vision/tests
python3 scripts/check_release.py
```

**Pass:** the first two end with `OK` (`skipped=` is fine: those tests need Murdoku Lab, and step 4 runs them), and the last
line of the third ends with `0 problems`. Lines such as `1 to rerun` in between come from the tests' own data.

## 4. The whole path without a GPU

```bash
python3 scripts/self_test.py
```

**Pass:** these three lines appear, in this order, and the command exits without an error:

```text
self-test passed: 6 correct submissions solved, 2 wrong ones rejected, the sandbox ran on all 8 puzzles
vision track: the commands of docs/testing.md gave complete execution and coverage, 8/8 solved
vision track passed
```

It prints a lot along the way. Some of it looks wrong and is expected: `WARN vLLM: no Python beside ...`, because the model
server is a stand-in, and errors such as `probe groups failed`, from runs that are meant to fail.

## 5. A real model, text track

```bash
python3 scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --runs qwen3.5-4b-think --smoke
ENV_FILE=jobs/qwen3.5-4b-think.native-smoke.env bash scripts/run_local.sh
python3 bench/summarize.py runs/qwen3.5-4b-think.native-smoke/* --queries data/validation-s4/smoke.jsonl --out summary/smoke-text
```

On a cluster, see [Running on a Slurm cluster](#running-on-a-slurm-cluster).

**Pass:** all three of these hold.

- The last command prints a line for the run that ends with `0 to rerun`: no episode was an infrastructure failure.
- In `summary/smoke-text/summary.md`, the `all` row has `Valid` 8, and `Turns` and `Tokens (k)` are well above 0: the model's
  tool calls are being parsed.
- `runs/qwen3.5-4b-think.native-smoke/*/manifest.json` records `"vllm": "0.31.0"` and `"torch": "2.13.0"`.

## 6. A real model, screenshot track

First the episodes, then the perception probe, then the report:

```bash
python3 scripts/plan_runs.py --shards-dir data/validation-vision-s4 --set-name vision --profile native \
    --bench-module vision_bench --asset-root data/hf --runs qwen3.5-4b-think --smoke
ENV_FILE=jobs/qwen3.5-4b-think.native.vision-smoke.env bash scripts/run_local.sh

python3 scripts/plan_runs.py --shards-dir data/validation-vision-s4 --set-name vision --profile probe \
    --bench-module perception_probe --asset-root data/hf --runs qwen3.5-4b-think --smoke
ENV_FILE=jobs/qwen3.5-4b-think.probe.vision-smoke.env bash scripts/run_local.sh

source local.env
"$MURDOKU_LAB/.venv/bin/python" vision/vision_report.py grade-probe runs/qwen3.5-4b-think.probe.vision-smoke/* \
    --queries data/validation-vision-s4/smoke.jsonl --out summary/smoke-vision/grades
"$MURDOKU_LAB/.venv/bin/python" vision/vision_report.py check runs/qwen3.5-4b-think.probe.vision-smoke/* \
    runs/qwen3.5-4b-think.native.vision-smoke/* --queries data/validation-vision-s4/smoke.jsonl \
    --grades summary/smoke-vision/grades/grades.jsonl --out summary/smoke-vision/check.json
```

**Pass:** the last command prints `execution_complete: true` and `coverage_complete: true`, and
`runs/qwen3.5-4b-think.native.vision-smoke/*/attempts/vision_preflight.json` has `"ok": true`.

`measurement_valid` and the exit status of that command depend on how well this model reads 8 images, so they do not count here.

## Running on a Slurm cluster

Add these options to each `plan_runs.py` command of steps 5 and 6, with your own account and partition:

```bash
--slurm --sbatch-arg=--account=YOUR_ACCOUNT --sbatch-arg=--partition=YOUR_GPU_PARTITION --submit
```

To limit the card types, add `'--sbatch-arg=--constraint=TYPE_A|TYPE_B'`, with the quotes. Each job asks for one GPU, 12 CPU cores,
96 GB of memory and at most 2 hours, and writes its output to `logs/`. Skip the `run_local.sh` lines: the job runs them. When
`squeue --me` no longer lists a job, run the commands that come after it.

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `uv not found`, `bwrap not found` | A requirement is missing | Install it; see [Before you start](#before-you-start) |
| Disk quota exceeded during step 1 or 2 | The caches filled your home directory | Move them as described above, then run the step again |
| `note: uv ...; the reported environments were built with uv ...` | Another uv version; the lock files still pin every package | Nothing |
| `... is at X, not Y; move it away or use --prefix` | `third_party/` holds another checkout, and setup will not touch it | Delete `third_party/` and `local.env`, then run step 1 again |
| `WARN ... packages differ` or `WARN ... the reported runs used ...` | The environments are not the pinned ones, usually because `local.env` points at others | Delete `local.env` and run step 1 again; results from other versions may not be comparable |
| `FAIL tool runtime` | The model's Python tool cannot run in the sandbox | Try `bwrap --ro-bind / / --dev /dev --proc /proc true`. If that fails too, this host does not allow it: use another host or ask its administrator. A job checks this again on its GPU host |
| `FAIL rasterizer` | Node.js or resvg-js is missing | Run step 1 again, without `--no-vision` |
| `DIFFERS` in step 2 | An input does not match, usually because `MURDOKU_LAB` in `local.env` points at another checkout | Delete `local.env` and run steps 1 and 2 again |
| A job waits with `Resources` or `ReqNodeNotAvail` | The cards you asked for are busy | Wait, or allow more card types |
| `vLLM exited during start-up` or `vLLM not healthy` | The server did not start | Read `vllm.log` in the shard's folder under `runs/`, then find the message in this table |
| `CUDA-capable device(s) is/are busy or unavailable` | Something on that host is holding the GPU; not a model failure | Run the job again, on another host if it repeats |
| The NVIDIA driver is too old | torch 2.13.0 needs a driver for CUDA 13 | Use a host with a newer driver |
| Out of memory while the model loads | The card is too small or in use | Use a free card with more memory |
| The model download fails | The GPU host may have no internet access | Download `Qwen/Qwen3.5-4B` into `HF_HOME` on a host that has it |
| Step 5 does not end with `0 to rerun` | Some episodes were infrastructure failures, not model failures | Open `attempts/<puzzle>/<puzzle>.json` in the shard's folder: `result.termination` and the `error` entries in `events` say why |

To repeat step 5 or 6 from a clean state, delete its folders under `runs/` first: each new run adds a folder, and the reports read
them all together.

Still stuck? Open an issue with the exact command and the last 30 lines of its output.
