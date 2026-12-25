# MurdokuBench

A benchmark of language-model agents on **Murdoku**, a logic-deduction puzzle: place every person on a grid so that
all clues hold, then name the murderer. Models play through
[Murdoku Lab](https://github.com/EverywhereSafety/murdoku-lab)'s tool harness, which provides a stateful
board tool, persistent notes and a sandboxed Python workspace. Each model is served with vLLM on an
ordinary Linux GPU machine. The problem sets are new puzzles that no model solved or was selected on: the Hugging Face
dataset [`EverywhereSafety/murdoku-bench`](https://huggingface.co/datasets/EverywhereSafety/murdoku-bench). Every
setting, script and result table is in this repository, and the inputs can be rebuilt from public sources. An
[earlier study](#earlier-study-the-106-validation-puzzles) on Murdoku Lab's 106 public validation puzzles is
complete.

The benchmark is described in the paper
[MurdokuBench: Interactive Multimodal Reasoning with Verifiable Solutions](https://arxiv.org/abs/2612.41301)
(arXiv:2612.41301); see [Citation](#citation).

| Track | Inputs | Status |
|---|---|---|
| Text | the main test: 1,000 classic boards, 6×6 to 9×9; the course ladder: 60 boards, 10 each at 10×10, 12×12, 14×14, 16×16, 20×20 and 24×24; the lite subset: 200 boards of the main test, in the main test's theme and in two more (preset names and setting packs) | Complete under the `native-v2` profile ([`docs/protocol.md`](docs/protocol.md)); [results below](#results) |
| Screenshot | the main test with the board drawn as an image (fluent style), and the lite subset in the illustrated casebook style; clues, people and rules stay in text | Complete; [results below](#results); [`docs/vision.md`](docs/vision.md) |
| Earlier study | the 106 puzzles of Murdoku Lab's released validation split and two large boards, as text and as screenshots | Complete; [summary below](#earlier-study-the-106-validation-puzzles) |

## Results

Strict solve rate under the `native-v2` profile, final (the last run ended on 2026-12-02): an episode counts as solved
when the submitted arrangement and the named murderer both match the answer key. One attempt per puzzle, Wilson 95%
intervals. The tables list openly released models only. They are generated from the CSV files in
[`results/bench/`](results/bench/), which [`analysis/`](analysis/) derives from the episode records;
[`results/bench/RESULTS.md`](results/bench/RESULTS.md) adds the checkpoints trained in this project, the solves by
board size and how the episodes ended.

<!-- bench-results:start -->
Text:

| Model | Parameters | Main test (1,000) | Course ladder (60) | Lite subset, preset names (200) | Lite subset, setting packs (200) |
|---|---:|---|---|---|---|
| Qwen3.8-27B | 27.8B | 987/1000 (98.7% [97.8, 99.2]) | 35/60 (58.3% [45.7, 69.9]) | 200/200 (100.0% [98.1, 100.0]) | 199/200 (99.5% [97.2, 99.9]) |
| Muse-Glimmer-30B | 29.6B | 987/1000 (98.7% [97.8, 99.2]) | 42/60 (70.0% [57.5, 80.1]) | 200/200 (100.0% [98.1, 100.0]) | 196/200 (98.0% [95.0, 99.2]) |
| Qwen3.5-27B | 27.8B | 603/1000 (60.3% [57.2, 63.3]) | 8/60 (13.3% [6.9, 24.2]) | — | — |
| FrogNano-4B | 4.7B | 380/1000 (38.0% [35.0, 41.0]) | 0/60 (0.0% [0.0, 6.0]) | 93/200 (46.5% [39.7, 53.4]) | 76/200 (38.0% [31.6, 44.9]) |
| Qwen3.5-9B | 9.7B | 184/1000 (18.4% [16.1, 20.9]) | 1/60 (1.7% [0.3, 8.9]) | — | — |
| Qwen3-VL-4B | 4.4B | 159/1000 (15.9% [13.8, 18.3]) | 0/60 (0.0% [0.0, 6.0]) | — | — |
| Gemma-4-E4B | 4.5B | 43/1000 (4.3% [3.2, 5.7]) | 0/60 (0.0% [0.0, 6.0]) | 7/200 (3.5% [1.7, 7.0]) | 9/200 (4.5% [2.4, 8.3]) |
| Qwen3.5-4B | 4.7B | 41/1000 (4.1% [3.0, 5.5]) | 0/60 (0.0% [0.0, 6.0]) | 7/200 (3.5% [1.7, 7.0]) | 8/200 (4.0% [2.0, 7.7]) |
| Ministral-3-3B† | 3.85B | 0/1000 (0.0% [0.0, 0.4]) | 0/60 (0.0% [0.0, 6.0]) | — | — |

Screenshots:

| Model | Fluent, main test (1,000) | Casebook, lite subset (200) |
|---|---|---|
| Qwen3.8-27B | 650/1000 (65.0% [62.0, 67.9]) | 76/200 (38.0% [31.6, 44.9]) |
| Muse-Glimmer-30B | 473/1000 (47.3% [44.2, 50.4]) | 47/200 (23.5% [18.2, 29.8]) |
| Qwen3-VL-4B | 5/1000 (0.5% [0.2, 1.2]) | 0/200 (0.0% [0.0, 1.9]) |
| Gemma-4-E4B | 1/1000 (0.1% [0.0, 0.6]) | 0/200 (0.0% [0.0, 1.9]) |
| Qwen3.5-4B | 4/1000 (0.4% [0.2, 1.0]) | 0/200 (0.0% [0.0, 1.9]) |

Every run is a thinking configuration; — means not run, and models missing from the screenshot table were not run on
it. The lite subset in the main test's theme is part of the main test.

† Ministral-3-3B writes its tool calls into the message text, where the harness does not parse them (one valid tool
call in its 987 episodes that ended with a result), so by the protocol's smoke-test rule its zeros measure that, not
its puzzle solving. Its episodes whose requests ran past the 3,600-second request timeout were rerun once; the 13 that
timed out again count as unsolved.
<!-- bench-results:end -->

## Earlier study: the 106 validation puzzles

Before these sets, the benchmark used the text view of the 106 puzzles of Murdoku Lab's released validation split and
two large casebook boards (16×16 and 24×24) under two budgets: *native*, the budget of Agent Horizon's evaluation of
RL checkpoints, on which `native-v2` builds, and *lab*, Murdoku Lab's long-horizon budget. A screenshot track used the
same puzzles. Those puzzles come from the same pipeline as Murdoku Lab's released training trajectories, which is why
the new sets replace them. The study is complete: 33 validation runs of 19 model configurations and the large boards of
17 models in [`results/text/`](results/text/) ([`RESULTS.md`](results/text/RESULTS.md)), and four models on the
screenshot track in [`results/vision/`](results/vision/) ([`RESULTS.md`](results/vision/RESULTS.md)). Its inputs can be
rebuilt from public sources, and [`docs/testing.md`](docs/testing.md) uses them for a first try on a new machine.

## What is in this repository

| Path | Contents |
|---|---|
| [`bench/`](bench/) | The harness wrapper. `models.json` (run matrix: pinned model revisions, vLLM parsers, interaction profiles, sampling), `make_shards.py` (stratified shards and the smoke subset), `run_shard.sh` (serve one model, evaluate one shard, write a provenance manifest), `run_episodes.py` (one puzzle per harness call, with a wall-clock limit), `request_filters.py` (request adapters: Ministral's system prompt, and `anthropic_filter.py`, which answers requests through the Anthropic API), `summarize.py` (merge shards, metrics, LaTeX table, paired tests, rerun lists). Shared by both tracks |
| [`env/`](env/) | The exact versions behind the reported runs: `pins.env` (commits, dataset revisions, Python versions) and one lock file per Python environment |
| [`scripts/`](scripts/) | `setup_env.sh` (build the environments from `env/`), `check_env.py` (compare a machine with `env/`, probe the sandbox), `self_test.py` (the whole path of both tracks without a GPU), `check_release.py` (scan for what must not be published), `prepare_sets_v2.sh` (build the inputs of the problem sets and check them), `prepare_sets.sh` (the same for the earlier study, with `extract_validation.py` and `check_sets.py`), `plan_runs.py` (one env file per job, local or Slurm commands), `run_local.sh` (run one job on this machine), `slurm/run_shard.sbatch` (the same as a Slurm job), `select_episodes.py` (inputs of control reruns) |
| [`analysis/`](analysis/) | The result tables: `bench_study.py` (runs, sets and table layout), `build_bench_tables.py` (per-puzzle and per-run summaries from the episode records) and `render_bench.py` (the tables of this page and of `results/bench/`). The earlier study's analysis: `study.py` (which runs form each table and test family), `rescore.py` (strict versus format-tolerant replay), `behavior.py` (tool-use features), `build_tables.py` (all result tables), `render_results.py` (Markdown views of them) |
| [`data/expected/`](data/expected/) | SHA-256 hashes and puzzle ids of the evaluation inputs: `sets-v2.json` for the problem sets, `sets.json` for the earlier study |
| [`results/bench/`](results/bench/) | The results on the problem sets: one row per run and puzzle, per run and set, and per board size (CSV), and [`RESULTS.md`](results/bench/RESULTS.md) |
| [`results/text/`](results/text/), [`results/vision/`](results/vision/) | The earlier study's result tables of each track (CSV) and its `RESULTS.md` |
| [`docs/`](docs/) | [`protocol.md`](docs/protocol.md), [`models.md`](docs/models.md), [`metrics.md`](docs/metrics.md), [`running.md`](docs/running.md), [`report.md`](docs/report.md), [`vision.md`](docs/vision.md) (the screenshot track), [`testing.md`](docs/testing.md) (try it on your own machine) |
| [`vision/`](vision/) | The screenshot track's code: input preparation, the episode and probe modules, grading and reports, the pinned rasterizer and its fonts, the casebook frames, and its tests |
| [`tests/`](tests/) | Unit tests, `python3 -m unittest discover -s tests`, and the scripted model server of the self-test |

The scripts use only the Python standard library (Python 3.9 or newer). Running models needs the environments
`scripts/setup_env.sh` builds and a GPU; the analysis of existing results needs neither. Models behind the
Anthropic API need no GPU, but the `anthropic` SDK in the harness's Python ([`docs/running.md`](docs/running.md#api-models)). First time here?
[`docs/testing.md`](docs/testing.md) walks through a fresh checkout: what to run, how long it takes, what passing looks like and what to do when it does not.

## Quick start

You need Linux x86-64 with an NVIDIA GPU (a driver for CUDA 13, and 80 GB for most models; [`docs/models.md`](docs/models.md)
lists what each needs), `git`, `curl`, `tar`, `bubblewrap` and [uv](https://docs.astral.sh/uv/). The problem sets are
downloaded from Hugging Face, or read from a local copy named by `BENCH_V2_SOURCE`.

```bash
bash scripts/setup_env.sh                   # pinned checkouts and environments (about 8 GB); writes local.env
bash scripts/prepare_sets.sh                # the earlier study's public inputs, which the self-test uses
bash scripts/prepare_sets_v2.sh             # the problem sets at the pinned revision: download, build and check the inputs
python3 scripts/self_test.py                # both tracks without a GPU, against scripted model servers
python3 scripts/plan_runs.py --shards-dir data/v2/v2dev.text-s1 --set-name v2dev --profile native-v2 \
    --runs qwen3.5-4b-think --smoke
ENV_FILE=jobs/qwen3.5-4b-think.native-v2.v2dev-smoke.env bash scripts/run_local.sh
python3 scripts/plan_runs.py --shards-dir data/v2/v2test.text-s16 --set-name v2test --profile native-v2 \
    --runs qwen3.5-4b-think
# run the 16 printed commands, one per shard (or add --slurm to get sbatch commands), then:
python3 bench/summarize.py runs/qwen3.5-4b-think.native-v2.v2test/* --queries data/v2/v2test.text.jsonl --out summary
```

The screenshot track uses the same steps with its own flags; [`docs/running.md`](docs/running.md) has the commands
for every set, Slurm clusters and reruns of infrastructure failures, and [`docs/vision.md`](docs/vision.md) describes
the screenshot track.

## Reproducibility

- **Inputs.** The problem sets are the dataset `EverywhereSafety/murdoku-bench` at revision `93baa54a` (tag v2.1;
  `BENCH_V2_REVISION` in `env/pins.env`). `scripts/prepare_sets_v2.sh` checks every file
  of the sets against their `SHA256SUMS` and every input file it writes against
  [`data/expected/sets-v2.json`](data/expected/sets-v2.json). The earlier study's puzzles come from Murdoku Lab's
  public dataset (revision `3fc8b23`) and its casebook (commit `52f85f1`); `scripts/prepare_sets.sh` rebuilds
  byte-identical input files and checks them against [`data/expected/sets.json`](data/expected/sets.json), for both
  tracks.
- **Software.** Every model is pinned to a Hugging Face revision in `bench/models.json`. [`env/`](env/) records
  the commits of Murdoku Lab (v0.2.0) and Agent Horizon and every package version of the reported runs, including
  vLLM 0.31.0 and torch 2.13.0; `scripts/setup_env.sh` builds them and `scripts/check_env.py` compares a machine
  with them at the start of every job. Screenshot frames come from a pinned Node.js and resvg-js with the fonts in
  this repository, so they do not depend on what a machine has installed.
- **Provenance.** Every shard writes a `manifest.json` with every protocol value, the software versions, the
  exact vLLM and harness commands, the host and the GPU. For the earlier study, `scripts/plan_runs.py` reproduces the
  settings of all 237 shard manifests of the text track's reported runs.
- **Variance.** vLLM batches the parallel episodes, so a rerun with the same seed does not reproduce the same
  tokens; results reproduce in distribution. Compare runs with the intervals and the paired tests, not with
  single puzzles.
- **Hardware.** The earlier study used NVIDIA H100 (80 GB) and H200 (141 GB) GPUs, one per job, except the
  four-GPU reference model. Runs on the problem sets also used NVIDIA RTX PRO 6000 Blackwell and H20 GPUs; each
  shard's manifest names its GPU.
- **Raw records.** The full episode records (every turn and tool call) are not part of this repository. The
  tables in `results/` are derived from them with the scripts in `analysis/`.

## Using the results in a report

[`docs/report.md`](docs/report.md) gives a description of the protocol, the limitations to state next to the
numbers, and the file behind each table.

## Citation

The benchmark is described in this paper:

```bibtex
@misc{yan2026murdokubench,
  title = {{MurdokuBench}: Interactive Multimodal Reasoning with Verifiable Solutions},
  author = {Yan, Kefei and Yang, Ziyi and Liu, Hanlong},
  year = {2026},
  eprint = {2612.41301},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.41301}
}
```

[`CITATION.cff`](CITATION.cff) describes this repository, that is the code and the result tables, and lists the paper
under `references`.

## Acknowledgements

The environment, harness, grader and puzzle generator are [Murdoku Lab](https://github.com/EverywhereSafety/murdoku-lab)'s.
The *native* profile mirrors the RL-checkpoint evaluation of Agent Horizon. Models are served with
[vLLM](https://github.com/vllm-project/vllm).

Inspired by [Murdoku](https://murdoku.com/), by Manuel Garand. This is an independent, unofficial project.

## License

The code is licensed under [AGPL-3.0-only](LICENSE), like Murdoku Lab, whose harness it runs. The result tables in
[`results/`](results/) are licensed under [CC BY-SA 4.0](results/LICENSE). The fonts in `vision/raster/fonts/` keep
their own license, and the problem sets are a separate dataset with its own; [`NOTICE`](NOTICE) lists what is covered
by which.
