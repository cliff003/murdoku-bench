# Protocol (text track)

## Task

Each puzzle is a Murdoku case: a grid of rooms and objects, a set of people, a victim and a list of clues.
The model must place every person on a cell so that all clues hold, and name the murderer. Models play
through Murdoku Lab's tool harness (`murdoku_lab.evaluation.tools`) with the released prompt and tool
schemas exactly as recorded (the harness's default `--keep-input-protocol`). The tools are:

- `murdoku`: actions `board`, `place`, `unplace`, `mark`, `unmark`, `check` and `submit`;
- `memory`: persistent notes that survive context clearing;
- `run_python`: a persistent Python workspace with NumPy, SciPy and OR-Tools, isolated in a bubblewrap
  sandbox, with 120 seconds per call;
- `workspace`: files in the episode's workspace, which the Python tool can read and run.

An episode ends when the model submits an answer, or when it runs out of turns, generated tokens or time.
The grader is Murdoku Lab's own.

## Problem sets

The problem sets are new puzzles that no model solved or was selected on. They replace the 106 validation puzzles of
the [earlier study](#earlier-study-the-106-validation-puzzles) as the main test, because those come from the same
pipeline that produced Murdoku Lab's released training trajectories. The sets are the dataset
`EverywhereSafety/murdoku-bench` at revision `93baa54a`, tag v2.1 (`BENCH_V2_REPO` and `BENCH_V2_REVISION` in
`env/pins.env`), which is private for now. It has three bundles with the layout of Murdoku Lab's released dataset
(`query_rollouts.jsonl`, `images/`, `receipt.json`):

| Bundle | Rows | Theme |
|---|---|---|
| `main/` | text: test 1,060 (1,000 classic boards 6x6 to 9x9, and the course ladder: 10 boards each at 10x10, 12x12, 14x14, 16x16, 20x20 and 24x24), validation 46; fluent screenshots: test 1,000, validation 40 (classic boards) | written by a language model, the same step that themed the released dataset; the same theme for a case's text and screenshot rows |
| `casebook/` | the lite subset (200 test cases, 20 per classic cell) as text and as casebook screenshots | setting packs |
| `lite-preset/` | the lite subset as text | preset names |

The system prompt, tool schemas and environment fields are those of the released rows; the prompts state no
generation rule. `scripts/prepare_sets_v2.sh` turns the bundles into the input files and shards (docs/running.md).

Identifiers that contain `v2` are historical names from when these sets were the benchmark's second version: the
profiles `native-v2` and `native-v2-t100`, set names such as `v2test`, `v2ladder` and `v2lite`,
`scripts/prepare_sets_v2.sh`, `data/expected/sets-v2.json` and the `BENCH_V2_*` pins. They name the current sets
and profile.

### The native-v2 profile

All runs on these sets use `native-v2`: the `native` budget of the earlier study ([below](#interaction-profiles))
with three changes.

1. **Sampling.** Each run samples with its model's official thinking-mode values: the model card at the pinned
   revision, else the repository's `generation_config.json`, else temperature 1.0 and top-p 0.95 with no
   penalties. The values and their source are the run's `sampling` entry in `bench/models.json` (table in
   `docs/models.md`); a run without one is not planned. A model whose card gives other values for images (such as
   Qwen3-VL-4B-Thinking) uses them on the screenshot track. For the Qwen3.5 models the values are those of
   `native`; for the others they differ, so their scores on these sets are not comparable with their `native` scores
   in the earlier study.
2. **Episode time.** An episode may run for 4 hours instead of 2. The limit only guards against failures: an
   episode that reaches it is investigated, rerun if the cause was the infrastructure and counted as a failure
   otherwise.
3. **Tool exits.** When the model's own code makes the isolated Python process exit (for example a brute-force
   search that exhausts the memory), the error goes back to the model as the tool's result and the episode
   continues, as the tool already does for timeouts and memory errors. Under `native` the harness ends such an
   episode as `request_or_environment_failure`, an infrastructure failure that is rerun. `bench/run_episodes.py
   --tool-exit observation` does this; `episodes.json` counts the exits per puzzle.

Everything else is `native`: 131k context cleared from 49k to 32k, at most 50 turns of up to 81,920 tokens,
300k generated tokens per puzzle (600k on the course ladder), thinking and context feedback on, earlier reasoning
replayed, one attempt per puzzle with seed 42 plus the turn index, eight episodes per GPU.

`native-v2-t100` is `native-v2` with at most 100 turns. It is only a sensitivity check of the turn limit, reported
next to the main results, never instead of them.

## Interaction profiles

A profile is the interaction budget. A baseline and any trained model it is compared with must use the same
profile. The earlier study used the two profiles below, `native` and `lab`; `native-v2`
([above](#the-native-v2-profile)) is `native` with three changes. `bench/models.json` also keeps a profile
`teacher`, which no reported run used.

| Setting | `native` | `lab` |
|---|---|---|
| Origin | Agent Horizon's evaluation of RL checkpoints (`examples/murdoku/scripts/evaluate_murdoku_native.py`) | Murdoku Lab's long-horizon example (`docs/guides/tools.md`) and the corrected Qwen3.5-4B baseline of our milestone report |
| Context | 131,072 tokens | 65,536 tokens |
| Context clearing | above 49,152 tokens, down to 32,768; with a warning near the trigger (context feedback) | above 49,152 tokens, down to 32,768 |
| Turns | 50 | 100 |
| Tokens per turn | 81,920 | 10,240 |
| Generated tokens per puzzle | 300,000 (600,000 on the large boards) | 300,000 |
| Sampling | temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5 | temperature 0.7, top-p 0.9 |
| Earlier reasoning | replayed (`preserve_thinking`) | not replayed |
| Request timeout | 3,600 s | 1,800 s |
| Time limit per episode | 2 hours, counted as a failure | none |
| Runs | thinking configurations | thinking and non-thinking configurations |

Shared by both profiles:

- one attempt per puzzle (unless replicated), seeded with 42 plus the turn index;
- eight episodes in parallel against one vLLM server per GPU, each episode its own harness call;
- the tools above;
- infrastructure failures excluded from every rate and rerun with the same settings (see below).

### Why a generation cap, and why 300k

In the released successful solutions (the 698 text-view training rollouts of the dataset), the longest
solve on the 6×6 to 9×9 boards used about 62k tokens (characters divided by 3.6), and no solve took more
than 20 turns. A cap of 300k tokens is about five times the longest solve, so it ends only unsolved
episodes; without it, an unsolved episode can run to about a million tokens under `lab` and 1.6 million
under the long-turn budget. The median solve grows by about 3.5k tokens per extra board side, which puts
the longest expected solves of the large boards around 150k (16×16) and 240k (24×24); they get 600k.

The per-turn budget matters more than the total: the median longest turn of a released solve is above
10,240 tokens at 8×8 and 9×9. Under `lab`, a reasoning model's long turns are cut off, and the harness
does not carry a cut-off reasoning text into the next turn. That is why thinking configurations are also
reported under `native`.

### Thinking mode and parsers

The harness sends `chat_template_kwargs = {enable_thinking, preserve_thinking}` with every request and
reads the reasoning from the response's `reasoning` or `reasoning_content` field. The server therefore
needs a reasoning parser; otherwise the reasoning lands in the message text and can break tool-call
parsing. Every model's tool-call and reasoning parsers are pinned in `bench/models.json`; for Qwen we use
`qwen3_xml`, the parser of Murdoku Lab's documentation.

**One exception: Ministral-3-3B-Reasoning.** vLLM serves Mistral models through mistral-common, which
rejects `chat_template_kwargs` (HTTP 400). Without the field the model neither thinks nor calls tools under
our system prompt. Its model card says to append its own `SYSTEM_PROMPT.txt` to the system prompt, so the
run's request filter (`bench/request_filters.py`) drops `chat_template_kwargs` and appends that prompt,
with the `[THINK]...[/THINK]` part sent as a thinking chunk. Earlier reasoning stays in its history, as
the card recommends, so `preserve_thinking` has no effect for this model. Everything else is the same
protocol; report the run with this note.

### Wall-clock limits

Murdoku Lab's harness limits turns, tokens per turn, generated tokens and each model request, but not an
episode's total time. `bench/run_episodes.py` adds the limit the way Agent Horizon does: each puzzle is
its own harness call inside `asyncio.wait_for`. An episode that exceeds the limit is cancelled and recorded
as `episode_timeout` with reward 0, a model failure that counts in every rate; its turns and tokens so far
are kept. The request timeout is never longer than the episode limit.

### Validity and reruns

An attempt that ends in an infrastructure failure (the model server or the tool environment failed, or
the input was invalid) has no reward. Such attempts, and puzzles that never finished, are excluded from
every rate and listed for a rerun under the same run name with the same settings. When a puzzle has
several attempts, the latest valid attempt counts (`bench/summarize.py`). In the earlier study every
validation run has 106 valid episodes and every large-board run 2. For a model behind an API
(docs/running.md), a refusal is a model failure, and a request stopped by the run's budget is an
infrastructure failure.

The result tables of the problem sets (`analysis/build_bench_tables.py`, `results/bench/`) count every planned
puzzle once, so that every run has the same denominator. A puzzle whose attempt ended in an infrastructure failure
is rerun once with the same settings, and the first valid attempt counts; a puzzle that still has no valid attempt
after its rerun counts as unsolved and is listed as `no_result`. A run that covers only part of a set, by plan,
counts only its planned puzzles, and the tables say so.

### Differences from Agent Horizon's native evaluation

The `native` profile shares Agent Horizon's context size, clearing thresholds, turn and token budgets,
thinking, context feedback, sampling and 2-hour episode limit. It differs in four ways:

- we run 8 episodes per GPU, the script 2 by default; under the 2-hour limit a busier GPU can turn a slow
  episode into a timeout, so the `episode_timeout` count is reported;
- we stop an episode at 300k generated tokens; the script has no cumulative cap;
- we sample through Murdoku Lab's OpenAI-compatible harness so that every model family runs the same way;
  the script uses Agent Horizon's token path, which only knows Qwen's tokenizer. Environment, tools and
  grader are the same;
- our base seed is 42, the script's 0.

## Earlier study: the 106 validation puzzles

Before the problem sets above, the benchmark's main test was the text view of Murdoku Lab's released validation
puzzles, with two large boards, under the `native` and `lab` profiles. Its results are in `results/text/` and
`results/vision/`.

### Validation set

The text view of the validation split released in the Murdoku Lab dataset
([`EverywhereSafety/murdoku-lab`](https://huggingface.co/datasets/EverywhereSafety/murdoku-lab), revision
`3fc8b23`): 106 generated puzzles, none of which appears in the released training data. The text and
screenshot views of a puzzle share a `paired_case_id`, so both views always fall in the same split.

| Board | Medium | Hard | Total |
|---|---:|---:|---:|
| 6×6 | 11 | 14 | 25 |
| 7×7 | 11 | 13 | 24 |
| 8×8 | 15 | 14 | 29 |
| 9×9 | 14 | 13 | 27 |
| 14×14 | 1 | 0 | 1 |
| Total | 52 | 54 | 106 |

`bench/make_shards.py` splits the set into four stratified shards of 27, 27, 26 and 26 puzzles. It groups
the puzzles by board size and difficulty band, sorts each group by `prompt_uid` and deals the groups
round-robin, so every shard gets a similar mix of short and long episodes; the split depends only on the
input file. It also writes `smoke.jsonl`: one puzzle per board size (6×6 to 9×9) and band, eight in total.

### Large boards

The two large cases that ship with Murdoku Lab's casebook (v0.2.0, commit `52f85f1`), exported as text
queries. Both are original puzzles with verified unique solutions, not official Murdoku puzzles.

| Case | Board | People | Clues | Rooms | Prompt |
|---|---|---:|---:|---:|---:|
| The Winter Garden Masquerade (`murdoku_lab/visual/cases/estate.json`) | 16×16 | 16 | 15 | 11 | about 2.4k tokens |
| The Museum After Hours (`murdoku_lab/visual/cases/museum.json`) | 24×24 | 24 | 24 | 15 | about 3.2k tokens |

Their prompts are short, but they need far more deductions than the validation puzzles, so they test how
far zero-shot skill reaches beyond the 6×6 to 9×9 range. With only two puzzles, every model makes four
independent attempts per puzzle (seeds 42, 1042, 2042 and 3042), reported per puzzle and as pass@4.

## Smoke test

Before running a model on the full set, run it on a `smoke.jsonl` (for the problem sets, the one of the validation
rows in `data/v2/v2dev.text-s1`) with at most 15 turns and 60k generated tokens per puzzle
(`scripts/plan_runs.py --smoke`), and check that:

- tool calls are parsed (`valid_calls` high and `errors` low in the harness's per-puzzle summaries);
- there are no infrastructure failures;
- reasoning arrives in the `reasoning` field of the events, not in the message text;
- the throughput fits the time limit.

If the harness cannot parse a model's tool calls, the model cannot be evaluated with this protocol; do not
report it as unable to solve.
