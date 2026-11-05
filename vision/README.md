# Screenshot track: code

[`docs/vision.md`](../docs/vision.md) describes the track; [`results/vision/`](../results/vision/) holds its results.

| File | Purpose |
|---|---|
| `vision_prep.py` | Builds the inputs: the `V` rows and `probe_permutation.json`, the `VT` rows, and `VX` rows from a probe |
| `check_assets.py` | Before a job: every image exists and matches the dataset's receipt |
| `vision_bench.py` | Runs one screenshot episode: Murdoku Lab's harness with pinned frames, a frame audit, a token audit and a preflight |
| `perception_probe.py` | The transcription probe, one request per group |
| `probe_grading.py` | Parses and grades a transcription, rebuilds the scene and computes `P*` |
| `perception_probe_selftest.py` | Checks the grading on true transcriptions and on simulated reading errors |
| `vision_report.py` | `check`, `grade-probe`, `probe-stats`, `image-stats`, `failures`, `compare`, `revalidate` |
| `image_tokens.py` | Expected image tokens, from the model's own processor |
| `kit_raster.py`, `raster/` | The pinned SVG-to-PNG rasterizer and its fonts |
| `png_util.py` | PNG sizes and the 2x upscale of `V2-off` |
| `lab_commit.py` | Asserts the pinned Murdoku Lab commit |
| `mpp1*.py`, `onboard.py`, `text_calls.py`, `protocols/` | The MPP-1 pilot: code for review, not yet plannable |
| `tests/` | `python3 -m unittest discover -s vision/tests`. Tests that need Murdoku Lab skip without it; `scripts/self_test.py --track vision` runs the end-to-end test |

`bench/` holds what both tracks share: the planner's run matrix, shards, the shard runner and the summarizer.

The DejaVu fonts in `raster/fonts/` keep their own license, `raster/fonts/LICENSE`.
