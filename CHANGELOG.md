# Changelog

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
