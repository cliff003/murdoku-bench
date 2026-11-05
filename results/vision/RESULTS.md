# Screenshot track: results

The 106 validation puzzles under the conditions of [`docs/vision.md`](../../docs/vision.md), for four models. `T`
is the model's *native* run in the text track. "teacher" is Qwen3.8-27B, the model the project's distillation data
came from. Column definitions are in [`README.md`](README.md); `summary.json` holds every number below.

Generated with `vision/vision_report.py` from the raw records of the reported runs, which are not part of this
repository.

## 1. Acceptance split

| Model | Execution complete | Coverage complete | Measurement valid | New ok | Legacy ok / complete | Failed items |
|---|---|---|---|---|---|---|
| Qwen3.5-4B (think) | yes | yes | yes | yes | True / True | -- |
| Qwen3.8-27B, teacher (think) | yes | yes | yes | yes | True / True | -- |
| Muse-Glimmer-30B (think) | yes | yes | **no** | **no** | True / True | probe_default: V-off parsed 0/106 < 93 (protocol_truncation); probe_default: T-off parsed 70/106 < 93 (protocol_truncation); probe_default: S-off parsed 0/105 < 92 (protocol_truncation); probe_default: image_dependence N/A (input_na:V-off) |
| Qwen3.8-Flash-Next (think) | yes | yes | yes | yes | True / True | -- |

## 2. Episodes (strict scores unchanged)

| Model | Cond | n | Strict solved | Placements all correct | Verdict correct | Verdict matches own placement |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B (think) | T | 106 | 4 | 4 | 10 | 13 |
| Qwen3.5-4B (think) | V | 106 | 0 | 0 | 4 | 6 |
| Qwen3.5-4B (think) | VT | 106 | 0 | 0 | 4 | 7 |
| Qwen3.8-27B, teacher (think) | T | 106 | 105 | 105 | 105 | 106 |
| Qwen3.8-27B, teacher (think) | V | 106 | 55 | 56 | 80 | 92 |
| Qwen3.8-27B, teacher (think) | VT | 106 | 102 | 102 | 104 | 105 |
| Muse-Glimmer-30B (think) | T | 106 | 104 | 104 | 104 | 105 |
| Muse-Glimmer-30B (think) | V | 106 | 41 | 42 | 72 | 78 |
| Muse-Glimmer-30B (think) | VT | 106 | 101 | 101 | 103 | 103 |
| Qwen3.8-Flash-Next (think) | T | 106 | 103 | 104 | 105 | 104 |
| Qwen3.8-Flash-Next (think) | V | 106 | 75 | 76 | 84 | 90 |
| Qwen3.8-Flash-Next (think) | VT | 106 | 102 | 104 | 104 | 102 |

The verdict is one of a few and guessable, so verdict-correct alone overstates.

## 3. Failure types (mutually exclusive; each row sums to n)

| Model | Cond | solved | infrastructure | correct_placement_verdict_unparsed | correct_placement_wrong_verdict | wrong_placement_submitted | episode_timeout | generation_or_context_limit | turn_limit_tool_protocol | turn_limit_other | unsubmitted_other |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B (think) | T | 4 | 0 | 0 | 0 | 13 | 0 | 0 | 0 | 89 | 0 |
| Qwen3.5-4B (think) | V | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 88 | 0 |
| Qwen3.5-4B (think) | VT | 0 | 0 | 0 | 0 | 22 | 0 | 0 | 0 | 84 | 0 |
| Qwen3.8-27B, teacher (think) | T | 105 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8-27B, teacher (think) | V | 55 | 0 | 0 | 1 | 43 | 0 | 0 | 0 | 7 | 0 |
| Qwen3.8-27B, teacher (think) | VT | 102 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 1 | 0 |
| Muse-Glimmer-30B (think) | T | 104 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| Muse-Glimmer-30B (think) | V | 41 | 0 | 0 | 1 | 55 | 0 | 0 | 1 | 8 | 0 |
| Muse-Glimmer-30B (think) | VT | 101 | 0 | 0 | 0 | 2 | 0 | 0 | 3 | 0 | 0 |
| Qwen3.8-Flash-Next (think) | T | 103 | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8-Flash-Next (think) | V | 75 | 0 | 0 | 1 | 18 | 0 | 0 | 0 | 12 | 0 |
| Qwen3.8-Flash-Next (think) | VT | 102 | 0 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |

Flags among failed episodes (k/failed):

| Model | Cond | no_native_call | unknown_tool | arg_validation_harness | arg_validation_other_tool | python_exception | python_timeout | truncated_turn | cannot_stand_feedback | answer_is_coordinate | answer_is_json_blob |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B (think) | T | 0/102 | 2/102 | 0/102 | 70/102 | 102/102 | 61/102 | 0/102 | 0/102 | 1/102 | 0/102 |
| Qwen3.5-4B (think) | V | 4/106 | 0/106 | 28/106 | 64/106 | 93/106 | 50/106 | 3/106 | 15/106 | 2/106 | 0/106 |
| Qwen3.5-4B (think) | VT | 6/106 | 1/106 | 24/106 | 53/106 | 94/106 | 46/106 | 3/106 | 3/106 | 3/106 | 0/106 |
| Qwen3.8-27B, teacher (think) | T | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| Qwen3.8-27B, teacher (think) | V | 0/51 | 0/51 | 4/51 | 19/51 | 43/51 | 4/51 | 0/51 | 6/51 | 0/51 | 0/51 |
| Qwen3.8-27B, teacher (think) | VT | 0/4 | 0/4 | 0/4 | 2/4 | 3/4 | 1/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| Muse-Glimmer-30B (think) | T | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| Muse-Glimmer-30B (think) | V | 4/65 | 5/65 | 0/65 | 6/65 | 24/65 | 6/65 | 0/65 | 4/65 | 0/65 | 0/65 |
| Muse-Glimmer-30B (think) | VT | 4/5 | 3/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Qwen3.8-Flash-Next (think) | T | 0/3 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 |
| Qwen3.8-Flash-Next (think) | V | 0/31 | 0/31 | 15/31 | 29/31 | 29/31 | 8/31 | 0/31 | 6/31 | 1/31 | 0/31 |
| Qwen3.8-Flash-Next (think) | VT | 1/4 | 0/4 | 3/4 | 4/4 | 0/4 | 0/4 | 0/4 | 0/4 | 1/4 | 1/4 |

## 4. Perception probe

| Model | Group | Parsed k/n | Truncated k/n | Need | Status | board_exact | P* | cells_all_layers_acc | Parsed only (not comparable) |
|---|---|---|---|---:|---|---|---|---|---|
| Qwen3.5-4B (think) | V-off | 106/106 | 0/106 | 93 | valid | 0/106 | 8/106 | 0.483 | -- |
| Qwen3.5-4B (think) | V2-off | 106/106 | 0/106 | 93 | valid | 0/106 | 10/106 | 0.525 | -- |
| Qwen3.5-4B (think) | V-on | 28/106 | 78/106 | 93 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | k 28: P* 9, cells 0.670 |
| Qwen3.5-4B (think) | T-off | 106/106 | 0/106 | 93 | valid | 55/106 | 67/106 | 0.935 | -- |
| Qwen3.5-4B (think) | S-off | 105/105 | 0/105 | 92 | valid | 0/105 | 0/105 | 0.073 | -- |
| Qwen3.5-4B (think) | N-off | 71/106 | 27/106 | 93 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | k 71: P* 0, cells 0.055 |
| Qwen3.8-27B, teacher (think) | V-off | 106/106 | 0/106 | 93 | valid | 1/106 | 37/106 | 0.814 | -- |
| Qwen3.8-27B, teacher (think) | V2-off | 106/106 | 0/106 | 93 | valid | 18/106 | 69/106 | 0.921 | -- |
| Qwen3.8-27B, teacher (think) | V-on | 103/106 | 3/106 | 93 | valid | 5/106 | 47/106 | 0.891 | -- |
| Qwen3.8-27B, teacher (think) | T-off | 106/106 | 0/106 | 93 | valid | 104/106 | 105/106 | 0.998 | -- |
| Qwen3.8-27B, teacher (think) | S-off | 105/105 | 0/105 | 92 | valid | 0/105 | 0/105 | 0.085 | -- |
| Qwen3.8-27B, teacher (think) | N-off | 106/106 | 0/106 | 93 | valid | 0/106 | 0/106 | 0.011 | -- |
| Muse-Glimmer-30B (think) | V-off | 0/106 | 106/106 | 93 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | -- |
| Muse-Glimmer-30B (think) | V2-off | 0/106 | 106/106 | 93 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | -- |
| Muse-Glimmer-30B (think) | V-on | 51/106 | 55/106 | 93 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | k 51: P* 26, cells 0.845 |
| Muse-Glimmer-30B (think) | T-off | 70/106 | 36/106 | 93 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | k 70: P* 70, cells 1.000 |
| Muse-Glimmer-30B (think) | S-off | 0/105 | 105/105 | 92 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | -- |
| Muse-Glimmer-30B (think) | N-off | 97/106 | 6/106 | 93 | valid | 0/106 | 0/106 | 0.024 | -- |
| Qwen3.8-Flash-Next (think) | V-off | 106/106 | 0/106 | 93 | valid | 2/106 | 38/106 | 0.838 | -- |
| Qwen3.8-Flash-Next (think) | V2-off | 106/106 | 0/106 | 93 | valid | 22/106 | 82/106 | 0.941 | -- |
| Qwen3.8-Flash-Next (think) | V-on | 91/106 | 15/106 | 93 | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | N/A (protocol truncation) | k 91: P* 33, cells 0.875 |
| Qwen3.8-Flash-Next (think) | T-off | 106/106 | 0/106 | 93 | valid | 97/106 | 102/106 | 0.996 | -- |
| Qwen3.8-Flash-Next (think) | S-off | 105/105 | 0/105 | 92 | valid | 0/105 | 0/105 | 0.093 | -- |
| Qwen3.8-Flash-Next (think) | N-off | 105/106 | 0/106 | 93 | valid | 0/106 | 0/106 | 0.048 | -- |

Derived contrasts (exploratory):

| Model | Default probe valid | Image dependence V>S | 2x scale P* (a/b, a_only/b_only, McNemar p) | P* x V solved (TT/TF/FT/FF) |
|---|---|---|---|---|
| Qwen3.5-4B (think) | yes | 98/105 (k 105) | 8/10, 5/7, 0.774 | 0/8/0/98 |
| Qwen3.8-27B, teacher (think) | yes | 104/105 (k 105) | 37/69, 3/35, 6.68e-08 | 29/8/26/43 |
| Muse-Glimmer-30B (think) | **no** | N/A (input_na:V-off) | N/A (input_na:V-off) | N/A (input_na:V-off) |
| Qwen3.8-Flash-Next (think) | yes | 104/105 (k 105) | 38/82, 1/45, 1.34e-12 | 34/4/41/27 |

## 5. Image sizes and vision tokens

| Model | Condition | n | PNG sizes (kinds: range) | Scale | Tokens median [min, max] | Frames (total / episodes) |
|---|---|---:|---|---|---|---|
| Qwen3.5-4B (think) | probe V-off | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | -- / -- |
| Qwen3.5-4B (think) | probe V2-off | 106 | 10: 1360x2158 .. 2960x3602 | 2x nearest-neighbour upscale of the published PNG | 4402 [2816, 10398] | -- / -- |
| Qwen3.5-4B (think) | probe V-on | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | -- / -- |
| Qwen3.5-4B (think) | probe S-off | 105 | 9: 680x1079 .. 980x1457 | published PNG of another puzzle of the same size | 1122 [716, 1428] | -- / -- |
| Qwen3.5-4B (think) | V | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | 89 / 70 |
| Qwen3.5-4B (think) | VT | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | 89 / 61 |
| Qwen3.8-27B, teacher (think) | probe V-off | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | -- / -- |
| Qwen3.8-27B, teacher (think) | probe V2-off | 106 | 10: 1360x2158 .. 2960x3602 | 2x nearest-neighbour upscale of the published PNG | 4402 [2816, 10398] | -- / -- |
| Qwen3.8-27B, teacher (think) | probe V-on | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | -- / -- |
| Qwen3.8-27B, teacher (think) | probe S-off | 105 | 9: 680x1079 .. 980x1457 | published PNG of another puzzle of the same size | 1122 [716, 1428] | -- / -- |
| Qwen3.8-27B, teacher (think) | V | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | 61 / 50 |
| Qwen3.8-27B, teacher (think) | VT | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | 13 / 13 |
| Muse-Glimmer-30B (think) | probe V-off | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1397 [914, 3394] | -- / -- |
| Muse-Glimmer-30B (think) | probe V2-off | 106 | 10: 1360x2158 .. 2960x3602 | 2x nearest-neighbour upscale of the published PNG | 4031 [3824, 4083] | -- / -- |
| Muse-Glimmer-30B (think) | probe V-on | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1397 [914, 3394] | -- / -- |
| Muse-Glimmer-30B (think) | probe S-off | 105 | 9: 680x1079 .. 980x1457 | published PNG of another puzzle of the same size | 1397 [914, 1822] | -- / -- |
| Muse-Glimmer-30B (think) | V | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1397 [914, 3394] | 6 / 6 |
| Muse-Glimmer-30B (think) | VT | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1397 [914, 3394] | 4 / 4 |
| Qwen3.8-Flash-Next (think) | probe V-off | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | -- / -- |
| Qwen3.8-Flash-Next (think) | probe V2-off | 106 | 10: 1360x2158 .. 2960x3602 | 2x nearest-neighbour upscale of the published PNG | 4402 [2816, 10398] | -- / -- |
| Qwen3.8-Flash-Next (think) | probe V-on | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | -- / -- |
| Qwen3.8-Flash-Next (think) | probe S-off | 105 | 9: 680x1079 .. 980x1457 | published PNG of another puzzle of the same size | 1122 [716, 1428] | -- / -- |
| Qwen3.8-Flash-Next (think) | V | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | 130 / 104 |
| Qwen3.8-Flash-Next (think) | VT | 106 | 10: 680x1079 .. 1480x1801 | published PNG, no resize | 1122 [716, 2578] | 98 / 98 |

| Model | Processor class | transformers | merge_size | Formula matches processor | Pixel limits |
|---|---|---|---|---|---|
| Qwen3.5-4B (think) | Qwen2VLImageProcessor | 5.17.0 | 2 | [True] on 8 shards | min/max pixel limits not recorded in synced files |
| Qwen3.8-27B, teacher (think) | Qwen2VLImageProcessor | 5.17.0 | 2 | [True] on 9 shards | min/max pixel limits not recorded in synced files |
| Muse-Glimmer-30B (think) | MuseGlimmerImageProcessor | 5.17.0 | 2 | [False] on 8 shards | min/max pixel limits not recorded in synced files |
| Qwen3.8-Flash-Next (think) | Qwen2VLImageProcessor | 5.17.0 | 2 | [True] on 2 shards | min/max pixel limits not recorded in synced files |
