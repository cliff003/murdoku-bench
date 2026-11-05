# Changelog

## vision-v1 (unreleased)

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

## text-v1 (unreleased)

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
