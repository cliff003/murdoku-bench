# Metrics and statistics

## Episode outcomes

Every attempt at a puzzle (an episode) ends in one of these outcomes:

| Outcome | Meaning |
|---|---|
| `solved` | The submitted arrangement places every person on the right cell and the named murderer is right |
| `wrong` | Submitted, but the arrangement or the murderer is wrong |
| `no_submit` | Never submitted: the turn limit, the generation cap or the episode time limit ended it |
| `invalid` | An infrastructure failure (model server, tool environment or input); excluded and rerun |
| `format` | Large boards only: a `wrong` submission in which the grader could not read a single cell |

Terminations are recorded as the harness reports them: `terminal` (submitted), `turn_limit`,
`generation_limit` and `episode_timeout`.

## Merging and validity

Shards and reruns of one run are merged by run name. For each puzzle the latest valid attempt counts; an
infrastructure failure is replaced by any valid attempt, never the other way round (`bench/summarize.py`
`merge_runs`). Infrastructure failures are excluded from every rate. Episode timeouts, turn limits and the
generation cap are model failures and count in every rate.

## Primary metric: strict solve rate

The fraction of valid episodes that are `solved`, reported with a Wilson 95% interval, overall, per board
size and per difficulty band.

## Secondary metrics

| Metric | Definition |
|---|---|
| Placement accuracy | Mean fraction of people on their correct cell at the end of the episode (0 if nothing was placed) |
| Submission rate | Fraction of valid episodes that submitted an answer |
| Precision | Solved episodes divided by submitted episodes |
| Murderer right when wrong | Among wrong submissions, the share that still named the right murderer |
| Turns, generated tokens, minutes | Means per valid episode |
| Terminations | Counts per termination reason |
| pass@4 (large boards) | Puzzles solved in at least one of the four attempts |

## Format sensitivity: tolerant scoring

The strict score is the benchmark's score. To see how much of a model's failure is answer formatting
rather than reasoning, `analysis/rescore.py` replays every counted episode's `murdoku` calls through Murdoku
Lab's own action code at the pinned commit, twice:

- **strict**: the calls as sent. This must reproduce every recorded score (the script fails otherwise; on
  the reported runs it does, for all 3,877 episodes replayed).
- **tolerant**: before a call reaches the environment, cells and the arrangement are normalised: quotes,
  brackets and spaces stripped; row-first cells such as `4f`, `4 f`, `4-f` or `5,e` read as `f4` / `e5`; an
  arrangement sent as a JSON string decoded; a person key such as `"Adrian (A)"` read by its first known
  name; an arrangement under a misspelt key (`placerments`) or in `answer` accepted. Numeric tuples such as
  `(4, 4)` stay unreadable, because their order and base are ambiguous. The arrangement and the named
  murderer must still both be right.
- **arrangement only** (reference): submitted episodes whose tolerant arrangement is exactly right, whatever
  murderer they named.

Episodes that never submitted stay unsolved under every rule. Tolerant counts are a sensitivity analysis on
the same trajectories, not a second score.

## Paired tests

Two runs are compared on the puzzles both completed with valid episodes, with an exact two-sided McNemar
test on the per-puzzle strict outcome: the p-value depends only on the discordant counts (puzzles solved
by one run only). Tests are grouped into families, each with its own Holm correction:

| Family | Tests | What it compares |
|---|---:|---|
| Primary | 34 | Within Qwen: size (4B, 9B, 27B under each profile), generation (Qwen3.5-27B vs Qwen3.8-27B), thinking (on vs off, lab); profile (lab vs native) for eight models; across families at the 4B class (Qwen3.5-4B, Gemma-4-E4B, Nemotron-3-Nano-4B) and the 27B class (Qwen3.5-27B, Gemma-4-26B-A4B, Muse-Glimmer-30B, Qwen3.8-27B) |
| Small models | 12 | The small reasoning models against each other and against Qwen3.5-4B / 9B |
| Added models | 15 | Qwen3-VL-4B, Ministral-3-3B, Qwen3.5-2B and FrogNano-4B against Qwen3.5-4B and similar small models, and lab vs native for each |

The small-model and added-model families came with the runs they test, which were added after the primary
family; `analysis/study.py` lists every pair. Two stricter readings are also given: Holm over the primary and small-model families
together (46 tests) and over all three (61 tests). Two sensitivity tests, with no correction, repeat the
lab-versus-native comparison of Qwen3.8-27B and Qwen3.5-27B with the lab episodes that hit the generation
cap replaced by their no-cap reruns.

## No-cap control

Under `lab`, a few episodes of the two strongest Qwen models ended at the 300k generation cap. They were
rerun once without a cap (run names ending in `.lab.nocap`, `--gen-limit 0`) to see whether the cap, rather
than the model, decided them. The control is reported on its own and in the sensitivity tests; the main
tables keep the capped results.

## Behaviour

`analysis/behavior.py` derives per-episode features from the counted records: tool calls by function and
by `murdoku` action, tool errors, truncated and reasoning-only turns, context clears, and patterns in the
Python the model sent (run code and workspace files):

- **solver code written / executed**: OR-Tools or CP-SAT imports and model-building calls; executed when
  `run_python` ran code that builds a CP-SAT model or a file that does;
- **brute force**: calls of `itertools.permutations` or `itertools.product`, aliases included;
- **Python timeout**: a `run_python` result that mentions `TimeoutError` or "timed out";
- **recursion**: a function that calls itself.

`runs.csv` reports three shares from these features: solver code (the episode's tool calls mention
OR-Tools or CP-SAT), brute force and Python timeout, each as a share of valid episodes. It also gives each
run a one-phrase failure mode, by these rules in order:

| Failure mode | Rule |
|---|---|
| solves reliably | solve rate at least 90% |
| rarely submits | submission rate below 50% |
| submits mostly wrong | precision below 10% |
| partly solves | everything else |
