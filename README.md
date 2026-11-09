# Murdoku Bench

A reproducible benchmark of language-model agents on **Murdoku**, a logic-deduction puzzle: place every
person on a grid so that all clues hold, then name the murderer. Models play through
[Murdoku Lab](https://github.com/EverywhereSafety/murdoku-lab)'s tool harness, which provides a stateful
board tool, persistent notes and a sandboxed Python workspace. Each model is served with vLLM on an
ordinary Linux GPU machine, and every input, setting and result table here can be rebuilt from public
sources with the scripts in this repository.

| Track | Inputs | Status |
|---|---|---|
| Text | the text view of the 106 puzzles of Murdoku Lab's released validation split, and two large casebook boards (16×16, 24×24) | Complete: 33 validation runs of 19 model configurations, large boards for 17 models; results in [`results/text/`](results/text/) |
| Screenshot | the same 106 puzzles with the board drawn as an image; clues, people and rules stay in text | Four models complete: episodes with and without the true scene text, and a perception probe; results in [`results/vision/`](results/vision/). A second protocol, MPP-1, is a pilot and not frozen; see [`docs/vision.md`](docs/vision.md) |
| v2 | new problems no model solved or was selected on ([`EverywhereSafety/murdoku-bench`](https://huggingface.co/datasets/EverywhereSafety/murdoku-bench) v2.1): 1,000 classic boards, a course ladder from 10×10 to 24×24, and a lite subset in three themes; text, fluent and casebook screenshots | Runs in progress under the `native-v2` profile ([`docs/protocol.md`](docs/protocol.md#murdoku-bench-v2)): three models so far, [snapshot below](#results-at-a-glance-v2) |

## Results at a glance (v2)

Strict solve rate on the v2 problem sets under the `native-v2` profile, as of 2026-11-09: an episode counts as solved
when the submitted arrangement and the named murderer both match the answer key. One attempt per puzzle, Wilson 95%
intervals. Runs are still going and more models are queued, so this is a snapshot: unlike the v1 tables below, it is
not yet built by [`analysis/`](analysis/) or stored in [`results/`](results/).

| Track | Puzzles | Qwen3.5-4B | Qwen3.8-27B | Claude Opus 5.5† |
|---|---:|---|---|---|
| Text: classic boards (6×6 to 9×9) | 1,000 | 41/1000 (4.1% [3.0, 5.5]) | 987/1000 (98.7% [97.8, 99.2]) | 999/1000 (99.9% [99.4, 100.0]) |
| Text: course ladder (10×10 to 24×24) | 60 | 0/60 (0.0% [0.0, 6.0]) | 16/30 (53.3% [36.1, 69.8])* | 60/60 (100.0% [94.0, 100.0]) |
| Text: lite subset, preset names | 200 | 7/150 (4.7% [2.3, 9.3])* | 200/200 (100.0% [98.1, 100.0]) | 199/200 (99.5% [97.2, 99.9]) |
| Text: lite subset, setting packs | 200 | queued | 199/200 (99.5% [97.2, 99.9]) | 198/200 (99.0% [96.4, 99.7]) |
| Screenshots: fluent, classic boards | 1,000 | 4/1000 (0.4% [0.2, 1.0]) | 348/546 (63.7% [59.6, 67.7])* | 993/1000 (99.3% [98.6, 99.7]) |
| Screenshots: casebook, lite subset | 200 | 0/200 (0.0% [0.0, 1.9]) | 16/45 (35.6% [23.2, 50.2])* | 198/200 (99.0% [96.4, 99.7]) |

\* Still running: the denominator is the number of puzzles finished so far, so the rate can still change.

† Effort high, through the Anthropic API with an adapter that is not part of this repository yet; same puzzles, tools
and limits. The other two models are served with vLLM.

## v1 results at a glance (text track)

Strict solve rate on the 106 validation puzzles: an episode counts as solved when the submitted arrangement
and the named murderer both match the answer key. One attempt per puzzle, Wilson 95% intervals. *native* is
the budget of Agent Horizon's evaluation of RL checkpoints (50 turns of up to 81,920 tokens, 2 hours per
episode); *lab* is Murdoku Lab's long-horizon budget (100 turns of up to 10,240 tokens). Large boards, format
sensitivity, paired tests and behaviour: [`results/text/RESULTS.md`](results/text/RESULTS.md).

<!-- results:start -->
| Model | Organisation | Parameters | native: solved (%, 95% CI) | lab: solved (%, 95% CI) |
|---|---|---:|---|---|
| Qwen3.5-4B (non-thinking) | Qwen | 4.7B | — | 3/106 (2.8% [1.0, 8.0]) |
| Qwen3.5-4B | Qwen | 4.7B | 4/106 (3.8% [1.5, 9.3]) | 10/106 (9.4% [5.2, 16.5]) |
| Qwen3.5-9B | Qwen | 9.7B | 15/106 (14.2% [8.8, 22.0]) | 28/106 (26.4% [19.0, 35.5]) |
| Qwen3.5-27B | Qwen | 27.8B | 64/106 (60.4% [50.9, 69.2]) | 76/106 (71.7% [62.5, 79.4]) |
| Qwen3.8-27B (non-thinking) | Qwen | 27.8B | — | 66/106 (62.3% [52.8, 70.9]) |
| Qwen3.8-27B | Qwen | 27.8B | 105/106 (99.1% [94.8, 99.8]) | 94/106 (88.7% [81.2, 93.4]) |
| Gemma-4-E4B | Google | 4.5B | 5/106 (4.7% [2.0, 10.6]) | 6/106 (5.7% [2.6, 11.8]) |
| Nemotron-3-Nano-4B | NVIDIA | 4B | 1/106 (0.9% [0.2, 5.2]) | 0/106 (0.0% [0.0, 3.5]) |
| Gemma-4-26B-A4B | Google | 25.8B | 64/106 (60.4% [50.9, 69.2]) | 69/106 (65.1% [55.6, 73.5]) |
| Muse-Glimmer-30B | Meta | 29.6B | 104/106 (98.1% [93.4, 99.5]) | 106/106 (100.0% [96.5, 100.0]) |
| K2-Horizon-7B | MBZUAI | 9B | 42/106 (39.6% [30.8, 49.1]) | 74/106 (69.8% [60.5, 77.7]) |
| K2-Horizon-3.7B | MBZUAI | 5.1B | 18/106 (17.0% [11.0, 25.3]) | 59/106 (55.7% [46.2, 64.8]) |
| Granite-4.2-3B | IBM | 3.7B | 22/106 (20.8% [14.1, 29.4]) | — |
| MiniCPM5-2B | OpenBMB | 2.5B | 7/106 (6.6% [3.2, 13.0]) | — |
| Ling-3.0-tiny | Ant Group | 7.9B | 4/106 (3.8% [1.5, 9.3]) | — |
| Qwen3-VL-4B | Qwen | 4.4B | 5/106 (4.7% [2.0, 10.6]) | 0/106 (0.0% [0.0, 3.5]) |
| Ministral-3-3B | Mistral | 3.85B | 0/106 (0.0% [0.0, 3.5]) | 0/106 (0.0% [0.0, 3.5]) |
| Qwen3.5-2B | Qwen | 2.3B | 0/106 (0.0% [0.0, 3.5]) | 0/106 (0.0% [0.0, 3.5]) |
| FrogNano-4B | Microsoft | 4.7B | 33/106 (31.1% [23.1, 40.5]) | 44/106 (41.5% [32.6, 51.0]) |
<!-- results:end -->

## v1 results at a glance (screenshot track)

Strict solves out of 106, *native* budget. `T` is the text view, `V` the board as an image, and `VT` the image plus the true scene
as text. `P*` counts the puzzles whose board, as transcribed by the model in one request without thinking, still proves the
solution with the true clues. Tables and definitions: [`results/vision/RESULTS.md`](results/vision/RESULTS.md).

| Model | T | V | VT | P* (`V-off`) |
|---|---:|---:|---:|---:|
| Qwen3.5-4B | 4 | 0 | 0 | 8 |
| Qwen3.8-27B | 105 | 55 | 102 | 37 |
| Muse-Glimmer-30B | 104 | 41 | 101 | N/A: responses truncated, so its perception is unmeasured |
| Qwen3.8-Flash-Next (four GPUs, a reference) | 103 | 75 | 102 | 38 |

## What is in this repository

| Path | Contents |
|---|---|
| [`bench/`](bench/) | The harness wrapper. `models.json` (run matrix: pinned model revisions, vLLM parsers, interaction profiles), `make_shards.py` (stratified shards and the smoke subset), `run_shard.sh` (serve one model, evaluate one shard, write a provenance manifest), `run_episodes.py` (one puzzle per harness call, with a wall-clock limit), `request_filters.py` (the one model that needs its requests adapted), `summarize.py` (merge shards, metrics, LaTeX table, paired tests, rerun lists). Shared by both tracks |
| [`env/`](env/) | The exact versions behind the reported runs: `pins.env` (commits, dataset revision, Python versions) and one lock file per Python environment |
| [`scripts/`](scripts/) | `setup_env.sh` (build the environments from `env/`), `check_env.py` (compare a machine with `env/`, probe the sandbox), `self_test.py` (the whole path of both tracks without a GPU), `check_release.py` (scan for what must not be published), `prepare_sets.sh` (build the inputs with `extract_validation.py` and check them with `check_sets.py`), `plan_runs.py` (one env file per job, local or Slurm commands), `run_local.sh` (run one job on this machine), `slurm/run_shard.sbatch` (the same as a Slurm job), `select_episodes.py` (inputs of control reruns) |
| [`analysis/`](analysis/) | `study.py` (which runs form each table and test family), `rescore.py` (strict versus format-tolerant replay), `behavior.py` (tool-use features), `build_tables.py` (all result tables), `render_results.py` (Markdown views of them) |
| [`data/expected/`](data/expected/) | SHA-256 hashes and puzzle ids of the evaluation inputs |
| [`results/text/`](results/text/), [`results/vision/`](results/vision/) | The result tables of each track (CSV) and its `RESULTS.md` |
| [`docs/`](docs/) | [`protocol.md`](docs/protocol.md), [`models.md`](docs/models.md), [`metrics.md`](docs/metrics.md), [`running.md`](docs/running.md), [`report.md`](docs/report.md), [`vision.md`](docs/vision.md) (the screenshot track), [`testing.md`](docs/testing.md) (try it on your own machine) |
| [`vision/`](vision/) | The screenshot track's code: input preparation, the episode and probe modules, grading and reports, the pinned rasterizer and its fonts, and its tests |
| [`tests/`](tests/) | Unit tests, `python3 -m unittest discover -s tests`, and the scripted model server of the self-test |

The scripts use only the Python standard library (Python 3.9 or newer). Running models needs the environments
`scripts/setup_env.sh` builds and a GPU; the analysis of existing results needs neither. First time here?
[`docs/testing.md`](docs/testing.md) walks through a fresh checkout: what to run, how long it takes, what passing looks like and what to do when it does not.

## Quick start

You need Linux x86-64 with an NVIDIA GPU (a driver for CUDA 13, and 80 GB for most models; [`docs/models.md`](docs/models.md)
lists what each needs), `git`, `curl`, `tar`, `bubblewrap` and [uv](https://docs.astral.sh/uv/).

```bash
bash scripts/setup_env.sh                   # pinned checkouts and environments (about 8 GB); writes local.env
bash scripts/prepare_sets.sh                # download the dataset at the pinned revision, build and check the inputs
python3 scripts/self_test.py                # both tracks without a GPU, against scripted model servers
python3 scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --runs qwen3.5-4b-think --smoke
ENV_FILE=jobs/qwen3.5-4b-think.native-smoke.env bash scripts/run_local.sh
python3 scripts/plan_runs.py --shards-dir data/validation-s4 --profile native --runs qwen3.5-4b-think
# run the four printed commands, one per shard (or add --slurm to get sbatch commands), then:
python3 bench/summarize.py runs/qwen3.5-4b-think.native/* --queries data/validation.text.jsonl --out summary
```

The screenshot track uses the same steps with its own flags; [`docs/vision.md`](docs/vision.md) has the commands.
[`docs/running.md`](docs/running.md) covers the full matrix, the large boards, reruns of infrastructure
failures, Slurm clusters and the analysis pipeline that rebuilds every table in `results/`.

## Reproducibility

- **Inputs.** The puzzles come from Murdoku Lab's public dataset (revision `3fc8b23`) and its casebook
  (commit `52f85f1`). `scripts/prepare_sets.sh` rebuilds byte-identical input files and checks them against
  [`data/expected/sets.json`](data/expected/sets.json), for both tracks.
- **Software.** Every model is pinned to a Hugging Face revision in `bench/models.json`. [`env/`](env/) records
  the commits of Murdoku Lab (v0.2.0) and Agent Horizon and every package version of the reported runs, including
  vLLM 0.31.0 and torch 2.13.0; `scripts/setup_env.sh` builds them and `scripts/check_env.py` compares a machine
  with them at the start of every job. Screenshot frames come from a pinned Node.js and resvg-js with the fonts in
  this repository, so they do not depend on what a machine has installed.
- **Provenance.** Every shard writes a `manifest.json` with every protocol value, the software versions, the
  exact vLLM and harness commands, the host and the GPU. `scripts/plan_runs.py` reproduces the settings of all
  237 shard manifests of the text track's reported runs.
- **Variance.** vLLM batches the parallel episodes, so a rerun with the same seed does not reproduce the same
  tokens; results reproduce in distribution. Compare runs with the intervals and the paired tests, not with
  single puzzles.
- **Hardware.** The reported runs used NVIDIA H100 (80 GB) and H200 (141 GB) GPUs, one per job, except the
  four-GPU reference model.
- **Raw records.** The full episode records (every turn and tool call) are not part of this repository. The
  tables in `results/` are derived from them with the scripts in `analysis/`.

## Using the results in a report

[`docs/report.md`](docs/report.md) gives a description of the protocol, the limitations to state next to the
numbers, and the file behind each table.

## Acknowledgements

The environment, harness, grader and puzzles are [Murdoku Lab](https://github.com/EverywhereSafety/murdoku-lab)'s.
The *native* profile mirrors the RL-checkpoint evaluation of Agent Horizon. Models are served with
[vLLM](https://github.com/vllm-project/vllm).

Inspired by [Murdoku](https://murdoku.com/), by Manuel Garand. This is an independent, unofficial project.

License: not chosen yet; decide before the repository goes public. The fonts in `vision/raster/fonts/` keep their own license.
