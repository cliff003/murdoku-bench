# Running the benchmark

## Requirements

- Linux with NVIDIA GPUs: one per job, with the memory [`models.md`](models.md) lists for the model and
  profile.
- vLLM 0.31.0 in its own environment (the reported runs used torch 2.13.0).
- A checkout of [Murdoku Lab](https://github.com/EverywhereSafety/murdoku-lab) v0.2.0 (commit `52f85f1`)
  with its grader environment (`.venv`) and the scientific Python runtime for the model's tool calls
  (`.tool-env`), set up as Murdoku Lab's `docs/guides/tools.md` describes.
- `bubblewrap` on every GPU host: the model's Python tool runs in its sandbox.
- About 1.5 CPU cores per parallel episode (12 for the default 8) and about 96 GB of memory per job: the
  models' Python often runs CP-SAT, which is multi-threaded.
- Disk for model weights in the Hugging Face cache (`HF_HOME`); the 26B to 35B models take about 50 to 70 GB
  each.
- Python 3.9 or newer for this repository's scripts, which use only the standard library.

Machine-specific paths go into `local.env` (copy `local.env.example`): `MURDOKU_LAB`, `VLLM`, and
optionally `AGENT_HORIZON` (its commit is recorded in each manifest), `RUNS_DIR` and `HF_HOME`.

## 1. Prepare the inputs

```bash
bash scripts/prepare_sets.sh
```

This downloads the dataset at the pinned revision with Murdoku Lab's downloader, extracts the 106
text-view validation puzzles, splits them into four shards and the 8-puzzle smoke subset, exports the two
large boards from Murdoku Lab's casebook, and compares every file with `data/expected/sets.json`. It ends
with `all inputs match the reported runs`. A different hash means a different dataset revision or
Murdoku Lab commit; [`data/README.md`](../data/README.md) explains the files.

## 2. Plan jobs

`scripts/plan_runs.py` reads `bench/models.json`, picks runs and a profile, and writes one env file per job
(one shard of one run) into `jobs/`. It prints the command for each job and the GPU each run needs.

```bash
# smoke test: 8 puzzles, at most 15 turns and 60k generated tokens per puzzle
python scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --tier A --smoke
# validation set under both profiles (the native profile skips non-thinking runs)
python scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --tier A,B
python scripts/plan_runs.py --shards-dir data/validation-s4 --profile lab --runs qwen3.5-4b,qwen3.5-4b-think
# large boards: four attempts per model, 600k-token cap, 12-hour jobs
python scripts/plan_runs.py --input data/large/large.text.jsonl --set-name large --profile native \
    --replicates 4 --gen-limit 600000 --hours 12 --tier A
```

Run names have the form `<run>.<profile>[.<set>][-smoke][-r<replicate>]`, for example
`qwen3.5-4b-think.native` or `qwen3.8-27b-think.native.large-r2`. Replicate *k* is seeded with
42 + 1000 (*k* − 1). Select runs with `--tier` (A, B, opt) and `--runs` (names from `models.json`).

## 3. Run jobs

**On one machine.** Run the printed commands, one job per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 ENV_FILE=jobs/qwen3.5-4b-think.native-shard-01.env bash scripts/run_local.sh
```

Each job starts vLLM on its own port, waits for it (the first start includes the weight download),
evaluates its shard with 8 parallel episodes and writes `runs/<run name>/<shard>-<job id or time>/`. A
four-GPU model (Qwen3.8-Flash-Next) needs four GPUs in `CUDA_VISIBLE_DEVICES`.

**On a Slurm cluster.** Add `--slurm` to get `sbatch` commands for `scripts/slurm/run_shard.sbatch`, and
pass your cluster's options with `--sbatch-arg`; submit from the repository root, or add `--submit`:

```bash
python scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --tier A --slurm \
    --sbatch-arg=--partition=gpu --sbatch-arg=--account=myproject --sbatch-arg=--constraint=h100
```

The job's time limit comes from `hours` in `models.json` (per run and profile; about 1.5 to 3 times the
runtime of our shards) unless `--hours` overrides it. Multi-GPU runs get `--gres=gpu:<n>`.

## 4. Check, summarize and rerun

```bash
python bench/summarize.py runs/qwen3.5-4b-think.native/* --queries data/validation.text.jsonl --out summary/native
python bench/summarize.py runs/*.native.large-r*/* --queries data/large/large.text.jsonl --sizes 16x16,24x24 \
    --out summary/large
```

Pass only the shard directories that belong in one table, and keep profiles and sets apart. The summarizer
writes `summary.csv` and `summary.md` (overall, per board size and per band, with terminations),
`table.tex`, `paired.md` (exact McNemar tests between every pair of runs), `replicates.md` (pass@k) and
`reruns/<run>.jsonl`: the puzzles that ended in an infrastructure failure or never finished.

Rerun those puzzles under the same run name and summarize again; the latest valid attempt counts:

```bash
python scripts/plan_runs.py --input summary/native/reruns/qwen3.5-4b-think.native.jsonl --profile native \
    --runs qwen3.5-4b-think
# for one replicate of the large boards
python scripts/plan_runs.py --input summary/large/reruns/qwen3.5-4b-think.native.large-r2.jsonl \
    --set-name large --profile native --replicates 4 --only-replicate 2 --gen-limit 600000 --runs qwen3.5-4b-think
```

**Controls.** The no-cap control reruns the lab episodes that ended at the generation cap without it,
under a run name of its own:

```bash
python scripts/select_episodes.py runs/qwen3.8-27b-think.lab --termination generation_limit \
    --queries data/validation.text.jsonl --out data/controls/qwen3.8-27b-think.lab.capped.jsonl
python scripts/plan_runs.py --input data/controls/qwen3.8-27b-think.lab.capped.jsonl --set-name nocap \
    --profile lab --gen-limit 0 --runs qwen3.8-27b-think
```

## 5. Rebuild the result tables

With every run of the study in `runs/` (the run lists are in `analysis/study.py`):

```bash
python analysis/rescore.py --murdoku-lab "$MURDOKU_LAB" > rescore.txt   # strict replay check and tolerant scoring
python analysis/behavior.py                                             # tool-use features
python analysis/build_tables.py                                         # every table in results/text/
python analysis/render_results.py                                       # results/text/RESULTS.md and the README table
```

`rescore.py` imports Murdoku Lab's scoring code at the pinned commit from the checkout with `git archive`,
so the checkout may be on any branch. All scripts take `--runs-dir` and the input paths as options. To
analyse a different set of runs, edit `analysis/study.py`.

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
