# Using the results in a report

## Describing the protocol

### The problem sets

A description to adapt; the numbers go in when the runs are done:

> We evaluate models on Murdoku Bench: 1,000 new classic puzzles (6×6 to 9×9) that no model solved or was
> selected on, a course ladder of 60 larger boards (10 each at 10×10, 12×12, 14×14, 16×16, 20×20 and 24×24), and a
> 200-puzzle lite subset of the main test in two more themes (preset names and setting packs). The puzzles are posed
> as text, and those of the main test and the lite subset also as screenshots whose board is an image while clues,
> people and rules stay in text. Every model is served with vLLM and plays through the same Murdoku Lab harness,
> with a stateful `murdoku` tool, persistent notes and a sandboxed Python workspace with NumPy, SciPy and
> OR-Tools. The budget follows Agent Horizon's evaluation of RL checkpoints: a 131k-token context cleared from 49k
> back to 32k tokens, at most 50 turns of up to 81,920 generated tokens, reasoning replayed across turns and 300k
> generated tokens per puzzle (600k on the ladder), with each model's official thinking-mode sampling and a 4-hour
> limit per episode. Each model makes one attempt per puzzle, and an episode counts as solved only when the
> submitted arrangement and the named murderer both match the answer key. We report the strict solve rate with
> Wilson 95% intervals and compare models with exact McNemar tests on the shared puzzles. Infrastructure failures
> are rerun and never counted as model failures.

The problem sets have no analysis scripts or result files yet: the README's tables are a snapshot assembled from
the run records. The rest of this page was written for the earlier study.

### The earlier study

A description of the text track, to adapt:

> We evaluate zero-shot baselines on the 106 puzzles of Murdoku Lab's released validation split (25, 24,
> 29 and 27 puzzles at 6×6 to 9×9 and one at 14×14; 52 medium and 54 hard), using the text view of each
> puzzle. Every model is served with vLLM and plays through the same Murdoku Lab harness, with a stateful
> `murdoku` tool, persistent notes and a sandboxed Python workspace with NumPy, SciPy and OR-Tools. We
> report two interaction budgets. The *native* budget follows Agent Horizon's evaluation of RL
> checkpoints: a 131k-token context cleared from 49k back to 32k tokens, at most 50 turns of up to 81,920
> generated tokens, reasoning replayed across turns, temperature 1.0, top-p 0.95, top-k 20, presence
> penalty 1.5, and a 2-hour limit per episode. The *lab* budget follows Murdoku Lab's long-horizon
> example: a 64k-token context, at most 100 turns of up to 10,240 tokens, temperature 0.7 and top-p 0.9.
> Both stop an episode after 300k generated tokens. Each model makes one attempt per puzzle, and an
> episode counts as solved only when the submitted arrangement and the named murderer both match the
> answer key. We report the strict solve rate with Wilson 95% intervals and compare models with exact
> McNemar tests on the shared puzzles, with a Holm correction within each family of tests.
> Infrastructure failures are rerun and never counted as model failures. Two larger puzzles from Murdoku
> Lab's casebook (16×16 and 24×24) are attempted four times per model under the native budget with a
> 600k-token cap.

The exact values, models and revisions are in [`protocol.md`](protocol.md) and [`models.md`](models.md);
the repository itself can be cited as the source of the inputs, settings and tables.

For the screenshot track, add:

> The screenshot track uses the same 106 puzzles and the *native* budget, with the board shown as an image while
> clues, people and rules stay in text. We compare each model on the text view (T), the image (V) and the image plus
> the true scene as text (VT), and separately ask it to transcribe the board without tools. A transcription counts
> toward P* when, with the true clues, it still proves the recorded solution and verdict.

[`vision.md`](vision.md) has the details. State next to those numbers that a probe group failing the 7/8 parse gate
measured nothing: Muse-Glimmer-30B's perception is unmeasured, not zero.

## Limitations to state next to the numbers

Written for the earlier study. Under `native-v2` each model samples with its own official settings, so the second
point does not apply to the problem sets.

- Each validation puzzle is attempted once, so differences of a few points between runs are within noise;
  use the paired tests for comparisons between models.
- All runs in a table share one budget and one sampling setting, not each vendor's recommendation.
- The generation cap ends some unsolved episodes early; under the lab budget a few episodes of the two
  strongest Qwen models hit it (the no-cap control in `results/text/nocap.csv` reruns them without it).
- Strict scoring counts answer-format mistakes as failures. The format-tolerant replay shows how many
  episodes that affects per run; report it as a sensitivity analysis, not as a second score.
- The two large boards are reported per puzzle over four attempts; with two puzzles they show reach,
  not a rate.
- vLLM batches the parallel episodes, so reruns reproduce in distribution, not token for token.

## Run-specific notes

- **Gemma-4-26B-A4B, native.** Its first run's shards landed on GPU hosts that decoded much more slowly
  than others, so many episodes ran into the 2-hour limit. It was rerun in full (all 106 puzzles, the same
  settings) on healthy hosts, and the reported result is that rerun alone: 64 of 106, with 23 episodes
  still ending at the time limit. An earlier rerun of only the timed-out puzzles was discarded, because it
  gave those puzzles a second attempt that the others did not get.
- **Ministral-3-3B** runs with a request filter that adds its own system prompt (see
  [`protocol.md`](protocol.md)); everything else is the same protocol.
- **Qwen3.8-Flash-Next** is a reference: four GPUs with tensor parallelism, reported next to the tables,
  never in them or in the tests. **K2-Horizon-32B** ran on the large boards only.

## Where each number comes from

The problem sets (text and screenshot tracks):

| Report content | File |
|---|---|
| Solve rates and intervals per run and set | `results/bench/runs.csv` (`solved`, `planned`, `solve_rate`, `ci_low`, `ci_high`) |
| Per board size and band | `results/bench/groups.csv` |
| Per puzzle, for paired comparisons of two runs or two views | `results/bench/episodes.csv` (join on `puzzle`) |
| Submissions, terminations, turns and tokens | `results/bench/runs.csv` |
| All of the above as readable tables | `results/bench/RESULTS.md` |

Column definitions and the counting rule are in [`results/bench/README.md`](../results/bench/README.md).

The earlier study:

| Report content | File |
|---|---|
| Solve rates and intervals per run (validation) | `results/text/runs.csv` (`solved`, `solve_rate`, `ci_low`, `ci_high`) |
| The same as a LaTeX table, with per-size columns | `results/text/summary/validation/table.tex` |
| Per board size and band | `results/text/groups.csv` |
| Per puzzle | `results/text/episodes.csv` |
| Large boards | `results/text/large_summary.csv`, per episode `results/text/large.csv` |
| Paired tests and Holm corrections | `results/text/tests.csv` |
| Format sensitivity | `runs.csv` (`tolerant_solved`, `tolerant_gain`, `arrangement_only`), per episode `results/text/scoring_episodes.csv` |
| Submissions, cost and terminations | `results/text/runs.csv` |
| Tool use and code patterns | `results/text/behavior_runs.csv`, per episode `results/text/behavior_episodes.csv` |
| No-cap control | `results/text/nocap.csv`, sensitivity rows of `tests.csv` |
| All of the above as readable tables | `results/text/RESULTS.md` |

Column definitions are in [`results/text/README.md`](../results/text/README.md).
