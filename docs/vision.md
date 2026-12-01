# The screenshot track

## What it measures

A puzzle in the real world comes as a picture. This track asks whether one natively multimodal model can read the
board from an image and then solve the puzzle end to end, with the same tools and budget as the text track.

On the problem sets it uses the main test with fluent screenshots and the lite subset with casebook screenshots
(below); the earlier study used the 106 validation puzzles. Murdoku Lab's dataset holds a screenshot view of each,
paired with its text view by `paired_case_id`: **the board is an image, and the clues, people and rules stay in
text**. A two-stage
pipeline, where one model transcribes and another solves, is not what this track scores.

## Conditions

| Condition | Input | Question |
|---|---|---|
| `T` | The text view: the *native* run of the text track | How well does the model solve when reading is not needed? |
| `V` | The board as an image, the published PNG of the dataset (100 px per cell) | The score of this track |
| `VT` | `V` plus the true scene as text, appended to the first message | Is the image the obstacle, or something else? |
| `VX`, `VX-T` | `V` plus, or text with, the model's own transcription of the board | Optional; in the code, not in the reported tables |

Comparing the three on the same puzzles separates reading from solving: a model strong in `T` and `VT` but weak in `V`
loses to perception. Everything is scored strictly: the submitted arrangement and the named murderer must both be right.

## Protocol

Runs on the problem sets use `native-v2`; the earlier study's episodes use the *native* profile of
[`protocol.md`](protocol.md) unchanged: seed 42, 8 parallel episodes, 50 turns of up to
81,920 tokens, a 131,072-token context cleared from 49,152 back to 32,768, 300k generated tokens per episode, 2 hours
per episode. The harness is Murdoku Lab's, run through `vision/vision_bench.py`, which changes three things inside the process:

- **Frames.** `murdoku(action="board")` returns a new image. Frames are rendered in the style of the published screenshots
  by a pinned rasterizer (`vision/kit_raster.py`): Node.js 20.20.2, resvg-js 2.6.2, system fonts off, and the DejaVu Sans
  files in `vision/raster/fonts/`, checked by SHA-256. Each frame is stored and logged.
- **Token audit.** Every `/tokenize` and `/chat/completions` call of an episode is logged, and the image's cost is
  measured by counting the same request with and without it.
- **Preflight.** Before the first episode, the first puzzle's prompt is sent with 0, 1, 2 and 4 images to both endpoints.
  The two counts must agree, every request must return 200, and each step must add exactly the tokens the model's
  own image processor predicts. The processor runs with the serve flags' `--mm-processor-kwargs`, so a setting the
  server ignored fails here. Qwen-VL-family processors report `image_grid_thw` and Gemma 4's report
  `num_soft_tokens_per_image`; any other processor is refused. A failure ends the job before any episode runs.

`vision_bench.py` also refuses to start unless Murdoku Lab is at the pinned commit with no local changes, because it
patches that commit's harness and renderer.

Rows of `V` and `VT` are checked before a job starts (`vision/check_assets.py`): every image must exist and match the
dataset's `receipt.json`.

### Casebook frames

The problem sets (docs/protocol.md) have screenshots in two styles: fluent, as above, and casebook, the illustrated style of
Murdoku Lab's art commit (`MURDOKU_LAB_ART_COMMIT` in `env/pins.env`). Frames are drawn in the style of the rows'
published images; `scripts/plan_runs.py --frame-style casebook` sets it for a casebook set and refuses a style that does
not match the image names (`images/<case>-<style>.png`).

The art commit is not in Murdoku Lab's repository. It is the repository's commit `MURDOKU_LAB_ART_BASE` plus one
fix, [`env/murdoku-lab-art.patch`](../env/murdoku-lab-art.patch): vehicles that stand vertically are drawn on every
square they occupy, where the base commit drew them on the lower square only. `scripts/setup_env.sh` checks out the
base commit and commits the patch as its author at its date, which rebuilds the art commit with the same hash; it
stops if the hash differs. The published casebook images and the reported runs used commit `ea96d1a`, which has the
same files (git tree `ae7427e`) and differs only in the author's address, which the patch replaces with a
placeholder.

The episode harness runs at the generator commit, which has no casebook style, and one process cannot import two
versions of Murdoku Lab. So each casebook frame is drawn by `vision/casebook_render.py` in a second checkout at the
art commit (`scripts/setup_env.sh` builds it and writes `KIT_CASEBOOK_LAB` and `KIT_CASEBOOK_PYTHON` into
`local.env`), called through `vision/casebook_frames.py` with the row's own case and theme and the scratchpad's
placements and marks. The recipe is the published images' (`board_svg(public_observation(...), style="casebook",
theme="day")`, rasterized with the Lab's bundled fonts), so the preflight requires the revision-0 frame to equal the
published image byte for byte. The theme is taken from the row as it is: the generator commit drops the setting
pack's casebook fields (`setting_id`, `visual`) when it reads a theme.

Under the `native-v2` profile the episode budget, sampling and tool-exit rule are those of the text track.

## Perception probe

The probe asks the model to transcribe a board into JSON: one request per group, with no tools and no episode.

| Group | Input | Settings | Purpose |
|---|---|---|---|
| `V-off` | The puzzle's own image | Thinking off, temperature 0, at most 4,096 tokens | The primary measure of perception |
| `V2-off` | The own image, upscaled 2x (nearest neighbour) | As `V-off` | Is resolution the limit? |
| `V-on` | The own image | Thinking on, temperature 1.0, top-p 0.95, top-k 20, at most 16,384 tokens | Does thinking help? |
| `T-off` | No image; the text view's scene | As `V-off` | The format ceiling: can the model produce this JSON at all? |
| `S-off` | Another puzzle's image of the same size (`data/probe_permutation.json`) | As `V-off` | Does the answer depend on the image? |
| `N-off` | No image, the same text | As `V-off` | The floor, and the base of the token canary |

Grading (`vision_report.py grade-probe`, needs the pinned lab) gives `board_exact`, per-layer scores, `cells_all_layers_acc`
and `P*`: with the true clues, the transcribed board still proves the recorded solution and verdict.

Each group passes a uniform gate: `parsed >= ceil(7n/8)` and `truncated <= n - ceil(7n/8)`, where `n` counts the records
that requested the group. A group that fails has no metrics and an `na_reason` (`protocol_truncation`, `parse_failure`
or `no_responses`). The default probe is valid when `V-off`, `T-off` and `S-off` pass and `V-off` beats `S-off` on at
least 7/8 of the puzzles.

## Acceptance layers

`vision_report.py check` reports three separate flags:

- `execution_complete`: no blocking check other than #8 failed (jobs finished, rows, preflight, canary, per-turn tokens,
  frames, leak scan).
- `coverage_complete`: every planned episode has a result that is not an infrastructure failure, with no extra puzzles,
  and every planned probe record exists.
- `measurement_valid`: the default probe is valid and every episode is scored. Model failures, such as wrong answers,
  turn limits and tool-protocol errors, never make episodes invalid.

`ok` keeps an older formula, no blocking check failed, and is not a coverage or measurement flag. Since #8 gates every
probe run, exit status 1 from `check` does not by itself mean an execution failure: read `execution_complete`.

Report commands that need only the standard library and the run directories:

| Command | Output |
|---|---|
| `probe-stats <probe run> --grades grades.jsonl --queries <V rows> [--episodes <V run>]` | `probe_validity.{json,md,csv}`: parse and truncation counts, the gate, image dependence, the 2x contrast, `P*` against strict `V` solved |
| `image-stats <probe run> <V run> <VT run> --queries <rows> [--receipt receipt.json]` | `image_stats.{json,md}`: PNG sizes, scaling, image tokens, frames, processor |
| `failures <T, V, VT runs> --queries <rows>` | `failures.{json,md,csv}`, `cases.jsonl`: one failure type per episode, flags, tool-error classes |
| `compare <V, VT, T runs> --queries <rows>` | `compare.{md,csv}`: conditions paired by puzzle, McNemar and Wilcoxon tests |

Failure types are mutually exclusive, taken in this order: solved (the strict score), infrastructure, every placement
right but the verdict unparsed, every placement right but the wrong verdict, a wrong placement submitted, episode timeout,
generation or context limit, turn limit with tool-protocol errors in at least half of the turns, other turn limits, other.

## Running it

After `scripts/setup_env.sh` and `scripts/prepare_sets.sh`, which also build the screenshot inputs:

```bash
# Episodes: V, one job per shard. Add --smoke for the 8-puzzle check at 15 turns and 60k tokens.
python3 scripts/plan_runs.py --shards-dir data/validation-vision-s4 --set-name vision106 --profile native \
    --bench-module vision_bench --asset-root data/hf --runs qwen3.5-4b-think
# VT, the same with its own shards
python3 scripts/plan_runs.py --shards-dir data/validation-vision-vt-s4 --set-name vision106vt --profile native \
    --bench-module vision_bench --asset-root data/hf --runs qwen3.5-4b-think
# The perception probe, one job for all 106
python3 scripts/plan_runs.py --input data/validation.vision.jsonl --set-name vision106 --profile probe \
    --bench-module perception_probe --asset-root data/hf --runs qwen3.5-4b-think
```

Run the printed commands, or add `--slurm` and your cluster's `--sbatch-arg` options. Then, with `PY` the grader's Python
(`$MURDOKU_LAB/.venv/bin/python`):

```bash
"$PY" vision/vision_report.py grade-probe runs/qwen3.5-4b-think.probe.vision106/* \
    --queries data/validation.vision.jsonl --out summary/vision/grades
"$PY" vision/vision_report.py check runs/qwen3.5-4b-think.probe.vision106/* \
    runs/qwen3.5-4b-think.native.vision106/* runs/qwen3.5-4b-think.native.vision106vt/* \
    --queries data/comparison_queries.jsonl --grades summary/vision/grades/grades.jsonl --out summary/vision/check.json
python3 bench/summarize.py runs/qwen3.5-4b-think.native.vision106/* runs/qwen3.5-4b-think.native.vision106vt/* \
    --queries data/comparison_queries.jsonl --out summary/vision/episodes
python3 vision/vision_report.py compare runs/qwen3.5-4b-think.native.vision106/* \
    runs/qwen3.5-4b-think.native.vision106vt/* runs/qwen3.5-4b-think.native/* \
    --queries data/comparison_queries.jsonl --out summary/vision/compare
```

Leave probe runs out of `bench/summarize.py`: a probe is not an episode. `data/comparison_queries.jsonl` holds the `T`, `V`
and `VT` rows of all 106 puzzles.

## Differences from the reported runs

The inputs, profile, seed, rasterizer and model revisions are the reported ones, and `scripts/prepare_sets.sh` checks the
inputs byte for byte. Two things differ:

- For Qwen3.8-27B, Muse-Glimmer-30B and Qwen3.8-Flash-Next, the reported jobs ran several conditions against one vLLM
  server to save loading time (`server_shared` in their manifests). This repository's planner starts one server per job.
  The harness settings are the same; the probe's server then has the probe profile's `--max-model-len`.
- Qwen3.8-Flash-Next is a four-GPU reference and ran its 106 puzzles in one job, not four shards.

One infrastructure failure was rerun: Qwen3.8-27B `V`, `bd8a75b1efb6a2d4-vision`.

## MPP-1: a second protocol, in pilot

`V` above has known weaknesses as a measure: a validity gate on the probe that can declare a model N/A, a 2-hour limit
the slowest models touch, one sampling setting for every family, and context clearing counted in each model's own
tokenizer. **MPP-1** is a proposed protocol that addresses these: uniform reference-unit clearing, reasoning removed
from replayed history for every model, sampling from each model's card, an action budget of 2 × turns, a text fallback for
tool calls, native re-rendering at one scale (1.3×), and gates that check only the harness.

**It is not frozen, and it does not replace `V`.** Its scores are not comparable with the tables in `results/vision/`.
This repository holds its code and its unit tests, so it can be reviewed; the tools that build its development puzzles and
its job files are not here yet, so `scripts/plan_runs.py` cannot plan it.

| File | Role |
|---|---|
| `vision/mpp1.py`, `vision/protocols/mpp1.json` | The protocol layer and its config |
| `vision/mpp1_vision_bench.py`, `vision/mpp1_text_bench.py` | Bench modules, for `BENCH_MODULE` |
| `vision/onboard.py` | The in-job preflight and the offline harness gates G1 to G6 |
| `vision/text_calls.py` | The text tool-call grammar and think splitting |

With none of its variables set (`KIT_PROTOCOL`, `KIT_PROTOCOL_CONFIG`, `KIT_RENDER_SCALE`, `KIT_PROBE_EXTRA` and others), nothing
above changes behaviour.
