# Testing a fresh checkout

For anyone trying this repository for the first time. Steps 1 to 4 need no GPU and take about 10 minutes. Steps 5 and 6
need one GPU with at least 80 GB of memory and take up to 2 hours each, most of it the first download of the model.

The goal is to find what breaks on a machine other than the one the benchmark was built on, so **please report what you see,
also when it passes**. A score is not the point of these tests: small models solve few puzzles, and that is a valid
result. What matters is whether the run itself was sound.

## What you need

Linux x86-64, `git`, `curl`, `tar`, `bubblewrap`, [uv](https://docs.astral.sh/uv/) and Python 3.9 or newer. About 10 GB for the
environments, and a few more for the dataset and the 4B model's weights. Point `HF_HOME` at a disk with space if your home
directory is small. If your home directory or scratch space is reached through a symlink, nothing special is needed.

## 1. Build the environments

```bash
bash scripts/setup_env.sh
```

It ends with a summary from `scripts/check_env.py`. **Pass:** `0 failed, 0 warnings`.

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

**Pass:** `OK` twice, with skipped tests allowed in the second, and `0 problems`.

## 4. The whole path without a GPU

```bash
python3 scripts/self_test.py
```

The text track takes under a minute and the vision track about 5 minutes, with scripted model servers in place of vLLM.
**Pass:** it prints `self-test passed: 6 correct submissions solved, 2 wrong ones rejected, the sandbox ran on all 8 puzzles`,
then `the commands of docs/testing.md gave complete execution and coverage, 8/8 solved`, and at the end `vision track passed`.

## 5. A real model, text track

```bash
python3 scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --runs qwen3.5-4b-think --smoke
ENV_FILE=jobs/qwen3.5-4b-think.native-smoke.env bash scripts/run_local.sh
python3 bench/summarize.py runs/qwen3.5-4b-think.native-smoke/* --queries data/validation-s4/smoke.jsonl --out summary/smoke-text
```

On a Slurm cluster, add `--slurm` and your cluster's options to the first command (`--sbatch-arg=--partition=...`), and submit
what it prints from the repository root.

**Pass:** all of these hold.

- `bench/summarize.py` ends its line for the run with `0 to rerun`, so no episode was an infrastructure failure.
- In `summary/smoke-text/summary.md`, the `all` row has `Valid` 8, and `Turns` and `Tokens (k)` well above 0, so the
  model's tool calls are being parsed and the episodes are running.
- `runs/qwen3.5-4b-think.native-smoke/*/manifest.json` records `vllm` 0.31.0 and `torch` 2.13.0.

The number solved does not count. The 15-turn limit of a smoke test ends most episodes early.

## 6. A real model, screenshot track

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

**Pass:** in `summary/smoke-vision/check.json`, `execution_complete` and `coverage_complete` are `true`, and the episode
run's `attempts/vision_preflight.json` has `"ok": true`. `measurement_valid` and the exit status of `check` depend on
how this model reads images on 8 puzzles, so they do not count here.

## What to report

Copy this into your message or issue:

```text
Machine:       OS, GPU model and memory, cluster or own machine
Commit:        output of: git rev-parse --short HEAD
Steps passed:  1 2 3 4 5 6
First failure: the step, the exact command, and the last 30 lines of its output
For 5 and 6:   summary/smoke-text/summary.md and summary/smoke-vision/check.json
Confusing:     anything in the docs that was wrong or unclear
```

Do not commit `runs/`, `data/`, `jobs/`, `third_party/` or `local.env`: git ignores them, and they hold paths from your machine.
