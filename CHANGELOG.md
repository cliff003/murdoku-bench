# Changelog

## 2.1 (2026-11-26)

New problem sets that no model solved or was selected on, and the `native-v2` profile.

### Added

- `scripts/prepare_sets_v2.sh` builds the inputs from the v2.1 sets (`EverywhereSafety/murdoku-bench`, tag v2.1, which
  is v2.0 with 43 casebook images corrected: vertical vehicles had been drawn on only one of their two squares):
  the main test (1,000 classic boards), the course ladder (60 boards from 10x10 to 24x24), the lite subset with three
  themes, fluent and casebook screenshots, and their shards; `data/expected/sets-v2.json` pins every file.
- The `native-v2` and `native-v2-t100` profiles (docs/protocol.md): official per-model sampling (`sampling` entries in
  `bench/models.json`, with sources), 4-hour episodes, and Python tool exits returned to the model
  (`bench/run_episodes.py --tool-exit observation`).
- Casebook frames for screenshot runs (`vision/casebook_frames.py`, `vision/casebook_render.py`), drawn by Murdoku
  Lab's art commit in a second checkout that `scripts/setup_env.sh` builds; `scripts/plan_runs.py --frame-style`.
- `scripts/extract_validation.py` selects rows by split, view, variant, board size and case list.
- `scripts/check_sets.py --expected` and `--write`.
- Models behind the Anthropic Messages API (docs/running.md): with `SERVE_MODE=api` and `REQUEST_FILTER=anthropic`,
  `bench/anthropic_filter.py` answers the harness's requests through the API, with a cost ledger, a budget, a request
  audit (`check-audit`) and refusals recorded as model failures; screenshot runs count image tokens with
  `KIT_IMAGE_TOKENS_SOURCE=claude`. The key comes from `ANTHROPIC_API_KEY` or the file `ANTHROPIC_KEY_FILE` names.
  vLLM runs write the same records as before; their `vision_preflight.json` gains `chat_requests`.
- Result tables of the problem sets: `analysis/build_bench_tables.py` summarizes the episode records (one row per run
  and puzzle, per run and set, and per board size; every planned puzzle counts once, docs/protocol.md) and
  `analysis/render_bench.py` writes `results/bench/RESULTS.md` and the README's tables from those CSV files.
- `results/bench/`: the final results on the problem sets (51 runs, 23,580 planned puzzles: nine openly released
  models and five checkpoints trained in this project), with the column definitions in its README; CI checks that
  the README's tables and `RESULTS.md` match the CSV files.
- `env/murdoku-lab-art.patch` and `MURDOKU_LAB_ART_BASE`: the commit that draws casebook frames is not in Murdoku
  Lab's repository, so `scripts/setup_env.sh` rebuilds it from the repository's base commit and this patch, and
  checks that the commit hash is the pinned one. `MURDOKU_LAB_ART_COMMIT` is now `1ae722c`, with the same files
  as `ea96d1a`, which the reported runs used; a checkout at `ea96d1a` has to be built again.
- Licenses: the code under AGPL-3.0-only (`LICENSE`), like Murdoku Lab; the result tables under CC BY-SA 4.0
  (`results/LICENSE`); `NOTICE` lists what is covered by which.
- Screenshot runs of Gemma 4: `vision/image_tokens.py` reads the processor's `num_soft_tokens_per_image` and runs the
  processor with the serve flags' `--mm-processor-kwargs`. `gemma-4-e4b-think` is served with the image budget 1120 in
  screenshot runs (`vision_vllm_args` in `bench/models.json`, docs/models.md); its text runs are unchanged.
- The paper that describes the benchmark, arXiv:2612.41301 (2026-12-24): the README names it and gives its BibTeX
  entry, and `CITATION.cff` lists it under `references`.

### Changed

- The problem sets' dataset is public, so `scripts/prepare_sets_v2.sh` downloads it without a Hugging Face token.
- `scripts/slurm/run_shard.sbatch` asks for 8 CPUs instead of 12: with 8 parallel episodes no thread waited for a CPU
  at 8, and the model's tool code runs single-threaded. The earlier study's inputs, profiles and job files are
  unchanged.
- The documentation calls the benchmark Murdoku Bench, with the new problem sets as its main test and the 106
  validation puzzles as an earlier study. Identifiers that contain `v2` (profiles, set names, file names, pins)
  keep their names.
- Since 2026-12-24 the benchmark's name is written as one word, MurdokuBench. The names of the repository and the
  dataset (`murdoku-bench`), file names and identifiers are unchanged.
- `analysis/render_results.py` writes `results/text/RESULTS.md` only: the README no longer holds the earlier
  study's table.

## vision-v1 (2026-11-04, version 1.0)

The screenshot track: the same 106 puzzles with the board as an image, under the *native* budget, for four models.

### Added

- `vision/`: input preparation, screenshot episodes with pinned frames and token audits, the perception probe and its
  grading, reports with separate execution, coverage and measurement flags. `docs/vision.md`, `results/vision/`.
- `scripts/plan_runs.py` plans screenshot jobs and refuses inputs that do not fit the set name, profile or module.
  Text plans are unchanged, byte for byte.
- `scripts/setup_env.sh` installs the rasterizer; `scripts/check_env.py --vision` checks it; `scripts/prepare_sets.sh`
  builds and checks the screenshot inputs; `scripts/self_test.py` runs both tracks.
- The DejaVu Sans files the frames were rendered with, in `vision/raster/fonts/`.
- The code of MPP-1, a second screenshot protocol in pilot. It is not frozen and cannot be planned yet.
- `docs/testing.md`, which walks through a fresh checkout on its own: commands, times, what passing looks like and
  what to do when it does not.

## text-v1 (2026-11-04, version 1.0)

The text track: the 106 validation puzzles and the two large boards, under the *native* and *lab* budgets,
with the result tables in `results/text/`.

### Added

- `scripts/setup_env.sh` builds the pinned Murdoku Lab and Agent Horizon checkouts and the three Python
  environments from `env/`, which records the exact versions of the reported runs.
- `scripts/check_env.py` compares a machine with those versions and runs a probe in the real sandbox.
  `scripts/run_local.sh` runs it at the start of every job.
- `scripts/self_test.py` runs the whole path on the smoke subset without a GPU, against a scripted model server.
- `scripts/check_release.py` and a CI workflow: unit tests, regenerated tables, shell syntax and the release scan.
- `CITATION.cff` and this file.

### Fixed

- `analysis/render_results.py` rounded some percentages twice, because it formatted rates the CSV files had
  already rounded to four decimals. It now computes them from the counts: Qwen3.5-9B on the native budget
  reads 14.2% (15/106), not 14.1%, and a few other percentages and interval bounds change by 0.1. The CSV files
  and the counts are unchanged.
