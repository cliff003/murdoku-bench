# Murdoku Bench results

The results on the problem sets under the `native-v2` profile: the main test (1,000 puzzles), the course ladder
(60), the lite subset in two more themes (200 each), and the screenshot views (fluent on the main test, casebook on
the lite subset). `analysis/build_bench_tables.py` derives the CSV files from the episode records and
`analysis/render_bench.py` turns them into [`RESULTS.md`](RESULTS.md) and the tables of the repository's README. Do
not edit them by hand.

Every planned puzzle counts once. The first valid attempt of a puzzle counts; an attempt that ended in an
infrastructure failure is replaced by its rerun, and a puzzle left without a valid attempt counts as unsolved
([`docs/protocol.md`](../../docs/protocol.md)). A run that covers only part of a set plans only that part, and its
`planned` is smaller than its `set_size`; `analysis/bench_study.py` lists such runs, and these results have none.

## Files

| File | Rows | Contents |
|---|---|---|
| `RESULTS.md` | | Readable tables: every model group on every set, solves by board size, how the episodes ended |
| `runs.csv` | run × set | Strict solves with Wilson 95% interval, submissions, terminations, medians, shard jobs |
| `groups.csv` | run × set × board size or band | Strict solves per group |
| `episodes.csv` | run × set × puzzle | Outcome, termination, turns, tokens, time and attempts of each planned puzzle |
| `build_info.json` | | When and from which commit the files were built, the counting rule, consistency checks, input hashes |

`group` separates the openly released models (`open`), which the repository's README lists, from the checkpoints
trained in this project (`trained`). The trained checkpoints are 4B students fine-tuned on a larger model's solving
trajectories of other, newly generated puzzles; their weights are not released, so `bench/models.json` has no
entry for them.

## Columns

### runs.csv

| Column | Meaning |
|---|---|
| `run`, `model`, `group`, `params_b` | Run name (for an openly released model, its `bench/models.json` entry), display label, model group, parameters in billions |
| `set`, `track`, `view` | Problem set; `text` or `screenshot`; `text`, `fluent` or `casebook` |
| `set_size`, `planned`, `no_result` | Puzzles in the set; puzzles planned for this run; planned puzzles without a valid attempt (they count as unsolved) |
| `solved`, `solve_rate`, `ci_low`, `ci_high` | Strict solves, solved / planned, and its Wilson 95% interval |
| `submitted`, `answer_correct` | Episodes that submitted; episodes that named the right murderer |
| `terminal`, `turn_limit`, `generation_limit`, `episode_timeout`, `other_terminations` | Episodes with a result, by how they ended (`terminal`: the episode ended with a submission) |
| `median_turns`, `median_generated_tokens`, `median_seconds` | Medians over the episodes with a result |
| `total_generated_tokens`, `total_valid_calls` | Sums over the episodes with a result |
| `shards`, `counted_from_rerun` | Shard jobs of the run, reruns included; puzzles whose counted attempt is a rerun |
| `gpu`, `job_hours`, `shards_without_end` | GPU models the shard manifests name; wall-clock hours of the shard jobs times the GPUs each manifest names; shard jobs with no recorded end, which add no hours |

`job_hours` is a lower bound on the wall-clock time of the jobs, not a measure of GPU use: it counts interrupted
jobs only when they recorded their end, and a manifest names the GPUs a job saw, not how much of each it was
given.

### groups.csv

`run`, `set`, `kind` (`size` or `band`), `group`, `n` (planned puzzles in the group), `solved`, `solve_rate`,
`ci_low`, `ci_high`.

### episodes.csv

| Column | Meaning |
|---|---|
| `run`, `model`, `group`, `set`, `track`, `view` | As in `runs.csv` |
| `prompt_uid`, `puzzle` | The input row's id, and the puzzle's id without the view suffix: the same `puzzle` in two sets or views is the same puzzle |
| `variant`, `size`, `band`, `lite` | Puzzle variant, board size, difficulty band, and 1 when the puzzle is in the lite subset |
| `outcome` | `solved`, `wrong` (submitted, not solved), `no_submission` (ended without submitting) or `no_result` (no valid attempt) |
| `solved` | 1 or 0; 0 for `no_result` |
| `termination` | How the counted attempt ended; for `no_result`, how the last attempt ended, or `missing` when there is none |
| `answered`, `answer_correct`, `placement_accuracy` | Whether a murderer was named, whether it is the right one, and the share of people placed correctly |
| `submit_turn`, `turns`, `valid_calls`, `errors`, `generated_tokens`, `seconds` | The counted attempt's submission turn, turns, valid tool calls, tool errors, generated tokens and duration |
| `attempts`, `valid_attempts`, `counted_attempt` | Attempts on record, those that are not infrastructure failures, and which attempt counts (1 is the first, in start order) |

The columns from `answered` to `seconds` are empty for `no_result`.
