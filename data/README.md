# Evaluation inputs

The inputs are not stored here; `scripts/prepare_sets.sh` builds them from public sources and checks them
against [`expected/sets.json`](expected/sets.json). Everything it writes in this folder is ignored by git,
except this file and `expected/`.

| File | Source | Rows |
|---|---|---:|
| `hf/` | Murdoku Lab's dataset [`EverywhereSafety/murdoku-lab`](https://huggingface.co/datasets/EverywhereSafety/murdoku-lab) at revision `3fc8b232c65573cb04e6cf06a3ac984402b64460`, downloaded with Murdoku Lab's `scripts/download_data.py` (its `receipt.json` lists every file's hash) | 1,410 query rows |
| `validation.text.jsonl` | The text-view rows of the validation split (`scripts/extract_validation.py`) | 106 |
| `validation-s4/shard-0{1..4}-of-04.jsonl` | `bench/make_shards.py --shards 4`: stratified by board size and band | 27, 27, 26, 26 |
| `validation-s4/smoke.jsonl` | One puzzle per board size (6×6 to 9×9) and band | 8 |
| `validation-s4/manifest.json` | The split: every shard's puzzle ids and composition | |
| `large/large.text.jsonl` | The casebook's `estate` (16×16) and `museum` (24×24) cases, exported with `murdoku_lab.setter.export_queries --views text` at Murdoku Lab commit `52f85f1` | 2 |
| `validation.vision.jsonl` | The screenshot-view rows of the validation split (`vision/vision_prep.py data`); the images are in `hf/images/` | 106 |
| `probe_permutation.json` | Which other puzzle's image the perception probe's `S-off` group shows (`vision/vision_prep.py data`) | |
| `validation.vision-vt.jsonl` | The same rows with the true scene text added (`vision/vision_prep.py vt`) | 106 |
| `validation-vision-s4/`, `validation-vision-vt-s4/` | Their shards and smoke subsets: `bench/make_shards.py --observation vision --shards 4` | 27, 27, 26, 26; 8 |
| `comparison_queries.jsonl` | The text, screenshot and scene-text rows together, for reports that pair them by puzzle | 318 |

`expected/sets.json` records the SHA-256 hash and the puzzle ids of every file above, and
`expected/validation-s4.manifest.json` is the split the reported runs used. With the pinned dataset
revision and Murdoku Lab commit, the rebuilt files are byte-identical to the reported runs' inputs.

## Murdoku Bench v2

`scripts/prepare_sets_v2.sh` writes `v2/` from the v2.0 sets (the dataset `EverywhereSafety/murdoku-bench` at tag
v2.0, or a local copy named by `BENCH_V2_SOURCE`) and checks every file against
[`expected/sets-v2.json`](expected/sets-v2.json). The list of files and their rows is in the script's header:
the main test, the course ladder, the lite subset with three themes, the validation rows for smoke tests, the
fluent and casebook screenshot rows, the probe's permutation tables and the shards of each set.
