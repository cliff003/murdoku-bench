# Text track results

The tables of the text study: 33 validation runs (106 puzzles each), the large boards of 17 models (two
puzzles, four attempts each), and the reference and control runs. They are derived from the episode
records with `analysis/rescore.py`, `analysis/behavior.py` and `analysis/build_tables.py`;
`analysis/render_results.py` turns them into [`RESULTS.md`](RESULTS.md). Do not edit them by hand. Every
count uses `bench/summarize.py`'s merge (the latest valid attempt of each puzzle), and in the final data
every run is complete: no infrastructure failure is left.

## Files

| File | Rows | Contents |
|---|---|---|
| `RESULTS.md` | | Readable tables of everything below |
| `runs.csv` | one per validation run | Strict solve rate with Wilson 95% interval, tolerant scoring, submissions, cost, terminations, tool use, failure mode |
| `groups.csv` | run × board size or band | Strict solve rate per group |
| `episodes.csv` | run × puzzle | Outcome, termination, cost, strict and tolerant score |
| `tests.csv` | one per paired test | Exact McNemar tests and their Holm corrections |
| `large.csv` | model × puzzle × replicate | Large-board episodes |
| `large_summary.csv` | one per model | Large-board results |
| `nocap.csv` | one per control episode | The no-cap control |
| `scoring_episodes.csv` | one per counted episode | Strict replay and tolerant scoring (`analysis/rescore.py`) |
| `behavior_episodes.csv` | one per validation episode | Behaviour features (`analysis/behavior.py`) |
| `behavior_runs.csv` | one per validation run | Behaviour features aggregated per run |
| `summary/validation/`, `summary/large/` | | `bench/summarize.py` reports: `summary.csv`, `summary.md`, `table.tex`, `paired.md` (validation only), `replicates.md` |

`role` separates the `main` runs of the tables and tests from the `reference` runs (Qwen3.8-Flash-Next)
and, on the large boards, the `supplement` (K2-Horizon-32B).

## Columns

### runs.csv

| Column | Meaning |
|---|---|
| `run`, `model`, `label`, `organisation`, `tier`, `role`, `profile`, `thinking`, `params_b`, `size_class` | Run name, its `bench/models.json` entry, display label and grouping |
| `planned`, `valid`, `infra_excluded` | Puzzles in the set; valid episodes; puzzles whose only attempts were infrastructure failures |
| `solved`, `solve_rate`, `ci_low`, `ci_high` | Strict solves and rate with Wilson 95% interval |
| `tolerant_solved`, `tolerant_gain`, `arrangement_only` | Solves under tolerant scoring, its gain over strict, and submissions whose arrangement alone is right ([`docs/metrics.md`](../../docs/metrics.md)) |
| `submitted`, `submit_rate`, `precision`, `wrong_submissions`, `murderer_right_when_wrong` | Submissions; solved / submitted; wrong submissions and the share of them that named the right murderer |
| `placement_accuracy`, `mean_turns`, `mean_tokens_k`, `mean_minutes` | Means per valid episode |
| `end_submitted`, `end_turn_limit`, `end_generation_limit`, `end_episode_timeout` | Episodes per termination |
| `python_calls_mean`, `murdoku_calls_mean`, `memory_calls_mean` | Tool calls per episode |
| `solver_share`, `bruteforce_share`, `python_timeout_share` | Shares of episodes with solver code, brute force, a Python timeout |
| `failure_mode` | One phrase by the rules in `docs/metrics.md` |

### groups.csv

`run`, `profile`, `kind` (`size` or `band`), `group`, `valid`, `solved`, `solve_rate`, `ci_low`, `ci_high`.

### episodes.csv

`run`, `role`, `prompt_uid`, `size`, `band`, `outcome` (`solved`, `wrong`, `no_submit`, `invalid`,
`missing`), `termination`, `turns`, `generated_tokens`, `seconds`, `submitted`, and `strict`, `tolerant`,
`arrangement_only` (1 or 0, from `scoring_episodes.csv`).

### tests.csv

| Column | Meaning |
|---|---|
| `test_id` | `p1`-`p34` primary, `s1`-`s12` small models, `n1`-`n15` added models, `x1`-`x2` sensitivity |
| `family`, `holm_family` | What the test compares; the Holm family it is corrected in (empty for sensitivity tests) |
| `comparison`, `profile`, `run_a`, `run_b` | The two runs |
| `shared`, `solved_a`, `solved_b`, `only_a`, `only_b` | Shared valid puzzles, solves of each run on them, and the discordant counts |
| `p` | Exact two-sided McNemar p-value |
| `p_holm`, `holm_family_size`, `significant` | Holm-adjusted p within the family, its size, and whether it is below 0.05 |
| `p_holm_46`, `p_holm_61` | Holm-adjusted p over the primary and small-model families together (46 tests) and over all three (61) |

### large.csv and large_summary.csv

`large.csv`: `model`, `label`, `role`, `prompt_uid`, `board`, `replicate`, `outcome` (as above, plus
`format`: a wrong submission in which the grader could not read a single cell), `termination`, `turns`,
`tokens_k`, `minutes`, `strict`, `tolerant`.

`large_summary.csv`: `model`, `label`, `role`, `episodes`, `valid`, `solved`, `solved_16x16`,
`solved_24x24`, `puzzles_solved` (puzzles solved in at least one attempt, pass@4), `tolerant_solved`.

### nocap.csv

`model`, `label`, `prompt_uid`, `size`, `band`, the capped lab episode (`lab_termination`, `lab_outcome`),
its no-cap rerun (`nocap_outcome`, `nocap_termination`, `nocap_tokens_k`, `nocap_minutes`, `nocap_turns`),
and the same puzzle under native (`native_outcome`).

### scoring_episodes.csv

`group` (`validation`, `reference`, `large`, `large-reference`), `run`, `prompt_uid`, `board`, `submitted`,
`strict` (the recorded score), `strict_replay` (the replay, always equal), `tolerant`, `arrangement_only`,
`strict_cells_claimed`, `tolerant_cells_claimed`, `answer_correct`, `answer_raw`, `answer_parsed`,
`answer_key`, `victim`.

### behavior_episodes.csv and behavior_runs.csv

Defined in `analysis/behavior.py`: counts of tool calls by function (`calls_*`) and `murdoku` action
(`murdoku_*`), tool errors (`err_*`), Python timeouts, and 0/1 flags for code patterns (`cpsat_written`,
`cpsat_executed`, `brute_written`, ...). `behavior_runs.csv` aggregates them per run: `eps_*` counts
episodes with a flag, `mean_*` / `median_*` / `sum_*` are per-episode statistics.
