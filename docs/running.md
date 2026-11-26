# Running the benchmark

For a first try on a new machine, start with [`testing.md`](testing.md). This page covers full runs.

## Requirements

- Linux x86-64 with NVIDIA GPUs: one per job, with a driver for CUDA 13 (torch 2.13.0 needs it) and the memory
  [`models.md`](models.md) lists for the model and profile.
- `git`, `curl`, `tar`, [uv](https://docs.astral.sh/uv/) (the reported environments were built with 0.9.29) and
  Python 3.9 or newer for this repository's scripts, which use only the standard library.
- `bubblewrap` on every GPU host: the model's Python tool runs in its sandbox.
- About 1.5 CPU cores per parallel episode (12 for the default 8) and about 96 GB of memory per job: the
  models' Python often runs CP-SAT, which is multi-threaded.
- About 8 GB for the environments, and disk for model weights in the Hugging Face cache (`HF_HOME`); the 26B to
  35B models take about 50 to 70 GB each.

## Set up

```bash
bash scripts/setup_env.sh        # --prefix DIR to build elsewhere than third_party/; --no-vllm to skip the server;
                                 # --no-vision to skip the screenshot track's rasterizer
```

This builds the versions in [`env/`](../env/):

| What | Version | Purpose |
|---|---|---|
| Murdoku Lab | v0.2.0, commit `52f85f1` (not a tag) | The harness, the grader and the large boards |
| Agent Horizon | commit `1a6c18a` | Murdoku Lab imports its `long_horizon_rl` package, installed from this checkout |
| `.venv` in the Murdoku Lab checkout | Python 3.11.14, `env/lab.txt` | The grader |
| `.tool-env` in the Murdoku Lab checkout | Python 3.11.14, `env/tool.txt` | The model's `run_python` tool |
| `vllm-env/` | Python 3.12.12, `env/vllm.txt`: vLLM 0.31.0, torch 2.13.0 | The model server |
| `node/`, `raster/` | Node.js 20.20.2, resvg-js 2.6.2 (`vision/raster/package-lock.json`) | Renders the screenshot track's frames |

`.tool-env` is a complete copy of a standalone CPython, not a virtual environment. The sandbox mounts only `/usr`,
`/lib`, `/lib64` and this directory, so the `python` of a virtual environment built on an interpreter anywhere else
cannot start. Murdoku Lab's guide uses `python3 -m venv`, which works only when that Python lives under `/usr`. Nothing
crashes when it fails: every `run_python` call returns an error, and the model just scores lower.

The script then writes `local.env` with the machine's paths: `MURDOKU_LAB`, `AGENT_HORIZON`, `VLLM`, `KIT_NODE` and
`KIT_RASTER_ROOT`, and optionally `RUNS_DIR` and `HF_HOME` (see `local.env.example`).

Two checks use these environments:

```bash
python3 scripts/check_env.py     # versions compared with env/, and a probe in the real sandbox; --vision adds the rasterizer
python3 scripts/self_test.py     # after step 1: both tracks without a GPU; --track text or --track vision for one
```

`scripts/run_local.sh` runs the first at the start of every job. `FAIL` stops the job before it loads a model;
`WARN` means other versions than the reported runs, whose results may not be comparable. The second plans a job
for the 8 smoke puzzles and runs it with a scripted model server in place of vLLM (`tests/fake_vllm.py`), so
everything except the model does its real work. It passes when the tool ran in the sandbox on every puzzle, the
correct submissions were graded as solved and two deliberately wrong ones were not. The vision track runs the screenshot path the same way
(`vision/tests/test_vision_e2e.py`), including runs that must fail. No model's weights are involved.

## 1. Prepare the inputs

```bash
bash scripts/prepare_sets_v2.sh                                    # download the sets at the pinned revision
BENCH_V2_SOURCE=/path/to/the/sets bash scripts/prepare_sets_v2.sh  # or use a local copy
```

The problem sets are a private dataset for now, so the download needs a Hugging Face token with read access; a local
copy is a folder with `SHA256SUMS`, `main/`, `casebook/` and `lite-preset/`. The script checks every file of the sets
against `SHA256SUMS` and every file it writes against `data/expected/sets-v2.json`, and writes the inputs and their
shards into `data/v2/`; [`data/README.md`](../data/README.md) explains the files.

**The earlier study's inputs.** The self-test and [`testing.md`](testing.md) use them, and anyone can rebuild them:

```bash
bash scripts/prepare_sets.sh
```

This downloads Murdoku Lab's dataset at the pinned revision with Murdoku Lab's downloader, extracts the 106
text-view validation puzzles, splits them into four shards and the 8-puzzle smoke subset, exports the two
large boards from Murdoku Lab's casebook, and compares every file with `data/expected/sets.json`. It ends
with `all inputs match the reported runs`. A different hash means a different dataset revision or
Murdoku Lab commit.

## 2. Plan jobs

`scripts/plan_runs.py` reads `bench/models.json`, picks runs and a profile, and writes one env file per job
(one shard of one run) into `jobs/`. It prints the command for each job and the GPU each run needs.

```bash
# smoke test on the validation rows: at most 15 turns and 60k generated tokens per puzzle
python3 scripts/plan_runs.py --shards-dir data/v2/v2dev.text-s1 --set-name v2dev --profile native-v2 \
    --runs qwen3.5-4b-think --smoke
# the main test as text in 16 shards, the course ladder with the 600k cap
python3 scripts/plan_runs.py --shards-dir data/v2/v2test.text-s16 --set-name v2test --profile native-v2 \
    --runs qwen3.5-4b-think
python3 scripts/plan_runs.py --shards-dir data/v2/v2ladder.text-s2 --set-name v2ladder --profile native-v2 \
    --gen-limit 600000 --runs qwen3.5-4b-think
# fluent screenshots of the main test, casebook screenshots of the lite subset
python3 scripts/plan_runs.py --shards-dir data/v2/v2test.vision-fluent-s12 --set-name v2test-vision-fluent \
    --profile native-v2 --bench-module vision_bench --frame-style fluent --asset-root data/v2/release/main \
    --runs qwen3.5-4b-think
python3 scripts/plan_runs.py --shards-dir data/v2/v2lite.vision-casebook-s4 --set-name v2lite-vision-casebook \
    --profile native-v2 --bench-module vision_bench --frame-style casebook --asset-root data/v2/release/casebook \
    --runs qwen3.5-4b-think
# the theme comparison on the lite subset, and the turn-limit check
python3 scripts/plan_runs.py --shards-dir data/v2/v2lite-themeA.text-s4 --set-name v2lite-themeA \
    --profile native-v2 --runs qwen3.5-4b-think
python3 scripts/plan_runs.py --shards-dir data/v2/v2lite.text-s4 --set-name v2lite --profile native-v2-t100 \
    --runs qwen3.5-4b-think
```

The shards come in several counts (`-s8` to `-s24` for the main test) so that each job of a slow or fast model takes
about the same time; the count changes only how puzzles are grouped into jobs.

Run names have the form `<run>.<profile>[.<set>][-smoke][-r<replicate>]`, for example
`qwen3.5-4b-think.native-v2.v2test` or, in the earlier study, `qwen3.8-27b-think.native.large-r2`. Replicate *k* is
seeded with 42 + 1000 (*k* − 1). Select runs with `--runs` (names from `models.json`) or `--tier` (A, B, opt).

**The earlier study.** Its runs used the validation shards and the large boards under `native` and `lab`:

```bash
# smoke test: 8 puzzles, at most 15 turns and 60k generated tokens per puzzle
python3 scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --tier A --smoke
# validation set under both profiles (the native profile skips non-thinking runs)
python3 scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --tier A,B
python3 scripts/plan_runs.py --shards-dir data/validation-s4 --profile lab --runs qwen3.5-4b,qwen3.5-4b-think
# large boards: four attempts per model, 600k-token cap, 12-hour jobs
python3 scripts/plan_runs.py --input data/large/large.text.jsonl --set-name large --profile native \
    --replicates 4 --gen-limit 600000 --hours 12 --tier A
```

## 3. Run jobs

**On one machine.** Run the printed commands, one job per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 ENV_FILE=jobs/qwen3.5-4b-think.native-v2.v2test-shard-01.env bash scripts/run_local.sh
```

Each job starts vLLM on its own port, waits for it (the first start includes the weight download),
evaluates its shard with 8 parallel episodes and writes `runs/<run name>/<shard>-<job id or time>/`. A
four-GPU model (Qwen3.8-Flash-Next) needs four GPUs in `CUDA_VISIBLE_DEVICES`.

**On a Slurm cluster.** Add `--slurm` to get `sbatch` commands for `scripts/slurm/run_shard.sbatch`, and
pass your cluster's options with `--sbatch-arg`; submit from the repository root, or add `--submit`:

```bash
python3 scripts/plan_runs.py --shards-dir data/v2/v2test.text-s16 --set-name v2test --profile native-v2 \
    --runs qwen3.5-4b-think --slurm \
    --sbatch-arg=--partition=gpu --sbatch-arg=--account=myproject --sbatch-arg=--constraint=h100
```

The job's time limit comes from `hours` in `models.json` (per run and profile; about 1.5 to 3 times the
runtime of our shards) unless `--hours` overrides it. Multi-GPU runs get `--gres=gpu:<n>`.

## 4. Check, summarize and rerun

```bash
python3 bench/summarize.py runs/qwen3.5-4b-think.native-v2.v2test/* --queries data/v2/v2test.text.jsonl \
    --out summary/v2test
python3 bench/summarize.py runs/qwen3.5-4b-think.native-v2.v2ladder/* --queries data/v2/v2ladder.text.jsonl \
    --sizes 10x10,12x12,14x14,16x16,20x20,24x24 --out summary/v2ladder
```

Pass only the shard directories that belong in one table, and keep profiles and sets apart. The summarizer
writes `summary.csv` and `summary.md` (overall, per board size and per band, with terminations),
`table.tex`, `paired.md` (exact McNemar tests between every pair of runs), `replicates.md` (pass@k) and
`reruns/<run>.jsonl`: the puzzles that ended in an infrastructure failure or never finished.

Rerun those puzzles under the same run name and summarize again; the latest valid attempt counts:

```bash
python3 scripts/plan_runs.py --input summary/v2test/reruns/qwen3.5-4b-think.native-v2.v2test.jsonl \
    --set-name v2test --profile native-v2 --runs qwen3.5-4b-think
```

**The earlier study.** The same steps for its validation runs and large boards, and its control:

```bash
python3 bench/summarize.py runs/qwen3.5-4b-think.native/* --queries data/validation.text.jsonl --out summary/native
python3 bench/summarize.py runs/*.native.large-r*/* --queries data/large/large.text.jsonl --sizes 16x16,24x24 \
    --out summary/large
python3 scripts/plan_runs.py --input summary/native/reruns/qwen3.5-4b-think.native.jsonl --profile native \
    --runs qwen3.5-4b-think
# for one replicate of the large boards
python3 scripts/plan_runs.py --input summary/large/reruns/qwen3.5-4b-think.native.large-r2.jsonl \
    --set-name large --profile native --replicates 4 --only-replicate 2 --gen-limit 600000 --runs qwen3.5-4b-think
```

The no-cap control reruns the lab episodes that ended at the generation cap without it, under a run name of
its own:

```bash
python3 scripts/select_episodes.py runs/qwen3.8-27b-think.lab --termination generation_limit \
    --queries data/validation.text.jsonl --out data/controls/qwen3.8-27b-think.lab.capped.jsonl
python3 scripts/plan_runs.py --input data/controls/qwen3.8-27b-think.lab.capped.jsonl --set-name nocap \
    --profile lab --gen-limit 0 --runs qwen3.8-27b-think
```

## 5. Rebuild the result tables

With the runs of the problem sets in `runs/` (the run list, labels and table layout are in
`analysis/bench_study.py`):

```bash
python3 analysis/build_bench_tables.py --runs-dir runs      # results/bench/*.csv and build_info.json
python3 analysis/render_bench.py                            # results/bench/RESULTS.md and the README's tables
```

`build_bench_tables.py` needs the inputs of step 1 in `data/v2/` and writes summaries only: one row per run and
puzzle, per run and set, and per board size. It counts every planned puzzle once (docs/protocol.md, "Validity and
reruns") and takes `--groups` to leave model groups out and `--jobs-csv` to also list every shard's job, machine and
hours in a file outside the repository. `render_bench.py` reads only the CSV files, so it runs anywhere.

The earlier study has its own scripts. With every run of the study in `runs/` (the run lists are in
`analysis/study.py`):

```bash
python3 analysis/rescore.py --murdoku-lab "$MURDOKU_LAB" > rescore.txt   # strict replay check and tolerant scoring
python3 analysis/behavior.py                                             # tool-use features
python3 analysis/build_tables.py                                         # every table in results/text/
python3 analysis/render_results.py                                       # results/text/RESULTS.md
```

`rescore.py` imports Murdoku Lab's scoring code at the pinned commit from the checkout with `git archive`,
so the checkout may be on any branch. All scripts take `--runs-dir` and the input paths as options. To
analyse a different set of runs, edit `analysis/study.py`.

## API models

A model behind the Anthropic Messages API runs through the same harness, tools and limits, without a GPU or vLLM:
with `SERVE_MODE=api` and `REQUEST_FILTER=anthropic`, `bench/run_shard.sh` starts no server and
`bench/anthropic_filter.py` answers the harness's chat and `/tokenize` requests itself (its docstring describes the
translation). The `anthropic` SDK must be importable by the harness's Python (`PYTHON`, by default Murdoku Lab's
`.venv`; current versions of the SDK need Python 3.10 or newer), or `ANTHROPIC_SDK_PATH` names a site-packages
directory built for the same Python version. `scripts/plan_runs.py` does not plan these runs, so the job's environment
is set by hand. For one shard of the main test under `native-v2`:

```bash
export ANTHROPIC_API_KEY=...   # or ANTHROPIC_KEY_FILE, a file that holds the key; the key is never logged or recorded
export SERVE_MODE=api REQUEST_FILTER=anthropic MODEL=claude-opus-5-5 ANTHROPIC_EFFORT=high ANTHROPIC_BUDGET_USD=20
export RUN_NAME=claude-opus-5-5.native-v2.v2test PROFILE=native-v2 THINKING=1 PRESERVE_THINKING=1 \
    CONTEXT_FEEDBACK=1 CONTEXT=131072 CLEAR_TRIGGER=49152 CLEAR_TARGET=32768 TURNS=50 TOKENS=81920 \
    GEN_LIMIT=300000 REQUEST_TIMEOUT=3600 EPISODE_TIMEOUT=14400 TOOL_EXIT=observation PARALLEL=8
export INPUT=data/v2/v2test.text-s16/shard-01-of-16.jsonl OUT=runs/$RUN_NAME/shard-01
source local.env && bash bench/run_shard.sh
python3 bench/anthropic_filter.py check-audit "$OUT/requests.jsonl"   # every request conserved, turns only appended
```

| Variable | Meaning |
|---|---|
| `MODEL` | The API model id. Only models with prices in `MODEL_PRICES` (`bench/anthropic_filter.py`) run: `claude-opus-5-5` and `claude-fable-5-2` |
| `ANTHROPIC_EFFORT` | Effort, default `high` |
| `ANTHROPIC_BUDGET_USD` | No new request once the ledger's cost at list prices reaches this; unset means no limit. `0` is a free dry run: `count_tokens` and the screenshot preflight still run |
| `ANTHROPIC_BLOCK_BINDING` | `drop_block` where the API enforces the preserved-thinking history check, which depends on the account and the model |
| `ANTHROPIC_LEDGER`, `ANTHROPIC_AUDIT` | The ledger (usage and cost of every request) and the request audit, by default `$OUT/cost.jsonl` and `$OUT/requests.jsonl` |
| `ANTHROPIC_MAX_RETRIES` | The SDK's retries, default 8 |

Screenshot shards also set `BENCH_MODULE=vision_bench`, `ASSET_ROOT`, `KIT_FRAME_STYLE` and
`KIT_IMAGE_TOKENS_SOURCE=claude`: image tokens follow the API's rule, which the preflight checks with `count_tokens`
and no chat request. `vision/vision_report.py` then needs `--allow-formula-tokens`.

What differs from a vLLM run:

- No sampling parameters are sent; thinking is adaptive with summarized display, and the prompt is cached for 5
  minutes. The manifest's `api` block records these settings.
- A refusal (stop reason `refusal`) ends the episode as a model failure (termination `refusal`, reward 0), counted in
  every rate and not rerun. An API error that outlasts the retries, and a request stopped by the budget, are
  infrastructure failures and are rerun like any other.
- The budget is checked before each request, so the requests in flight (up to `PARALLEL`) can pass it.
- The puzzles, tool results and frames are sent to the API provider.

The end-to-end test of this path uses a scripted client instead of the API: no key, no network, no cost. It runs with
`KIT_TEST_E2E=1`, `MURDOKU_LAB` and `KIT_TEST_TEXT_ROWS` (a JSONL of text query rows with their answers; the first
three are used) under a Python that imports `murdoku_lab` and `anthropic`:
`python -m unittest discover -s tests -p test_anthropic_e2e.py`.

## Outputs and provenance

Each shard directory holds:

| File | Contents |
|---|---|
| `manifest.json` | Run name, profile, model, revision, parsers and serve flags; every protocol value; input path, row count and SHA-256; Murdoku Lab, Agent Horizon and murdoku-bench commits; vLLM and torch versions; host, GPU, Slurm job id and start time; the exact serve and harness commands |
| `vllm.log` | The model server's log |
| `endpoint.json` | The endpoint the harness used |
| `attempts/` | One directory per puzzle with the harness outputs: `<prompt_uid>.json` (result, events, context events, notes), the partial transcript, the workspace export and `query.jsonl`; and `episodes.json` with counts of finished, timed-out and failed episodes |
| `done.json` | Exit status and finish time |

## Practical notes

| Issue | Handling |
|---|---|
| A model's tool calls are not parsed | The smoke test checks this first; such a model cannot be evaluated with this protocol |
| CPU contention slows the Python tool | Keep at least 1.5 cores per parallel episode |
| A long turn outlives the request timeout | It is an infrastructure failure and is rerun; watch how often it happens |
| vLLM's default batch size and hybrid models | With `--max-num-seqs 1024`, Qwen3.8-27B failed to start on an 80 GB card (one Mamba state block per sequence); `run_shard.sh` serves with 32, or `PARALLEL` if larger |
| A slow GPU host | Under `native`, a host that decodes much slower than others turns episodes into timeouts. Compare generated tokens per second across the hosts in the manifests, and rerun a run whose shards landed on a slow host in full on healthy ones (we did this for Gemma-4-26B-A4B under `native`) |
| Reruns are not identical | vLLM batches the parallel episodes, so the same seed diverges within the first turns; on 20 puzzles run twice, 7 changed between solved and unsolved. Report intervals and paired tests |
| Weights fill the disk | The Hugging Face cache shares blobs across repositories: deleting a model's `models--*` folder alone frees nothing. Run models in turn and delete each model's cache when its runs are done |
