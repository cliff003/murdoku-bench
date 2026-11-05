#!/usr/bin/env bash
# Build the evaluation inputs from public sources and check them against the reported runs.
#
#   MURDOKU_LAB=/path/to/murdoku-lab bash scripts/prepare_sets.sh [DATA_DIR]
#
# Writes into DATA_DIR (default: data/):
#   hf/                     the released dataset at the pinned revision (Murdoku Lab's downloader)
#   validation.text.jsonl   the 106 text-view validation puzzles
#   validation-s4/          four stratified shards, smoke.jsonl (8 puzzles) and manifest.json
#   large/large.text.jsonl  the two large casebook boards (16x16 and 24x24), exported as text queries
#   validation.vision.jsonl the same 106 puzzles, screenshot view (the board images are in hf/images/)
#   probe_permutation.json  which other puzzle's image the perception probe's S-off group shows
#   validation-vision-s4/   its shards and smoke subset (the V condition of the screenshot track)
#   validation-vision-vt-s4/  the same with the true scene text added (the VT condition)
#   comparison_queries.jsonl  the text, screenshot and scene-text rows, for reports that pair them
# and ends with scripts/check_sets.py, which compares every file with data/expected/sets.json.
# MURDOKU_LAB must be a checkout of Murdoku Lab v0.2.0 with its .venv; scripts/setup_env.sh builds one.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -f "$REPO/local.env" ]; then
    # shellcheck disable=SC1091
    source "$REPO/local.env"
fi
# shellcheck disable=SC1091
source "$REPO/env/pins.env"
: "${MURDOKU_LAB:?set MURDOKU_LAB in local.env; scripts/setup_env.sh builds a checkout and writes the file}"
DATA=$(mkdir -p "${1:-$REPO/data}" && cd "${1:-$REPO/data}" && pwd)
PY="${PYTHON:-$MURDOKU_LAB/.venv/bin/python}"

commit=$(git -C "$MURDOKU_LAB" rev-parse HEAD 2>/dev/null || echo unknown)
if [ "$commit" != "$MURDOKU_LAB_COMMIT" ]; then
    echo "warning: $MURDOKU_LAB is at $commit, not $MURDOKU_LAB_COMMIT (v0.2.0); the large-board prompts may differ" >&2
fi

echo "== dataset EverywhereSafety/murdoku-lab @ $DATASET_REVISION"
(cd "$MURDOKU_LAB" && "$PY" scripts/download_data.py --repo EverywhereSafety/murdoku-lab \
    --revision "$DATASET_REVISION" --output "$DATA/hf")

echo "== validation split, text view"
python3 "$REPO/scripts/extract_validation.py" "$DATA/hf/query_rollouts.jsonl" "$DATA/validation.text.jsonl"

echo "== shards and smoke subset"
if [ -e "$DATA/validation-s4" ]; then
    echo "keeping the existing $DATA/validation-s4 (delete it to rebuild)"
else
    python3 "$REPO/bench/make_shards.py" "$DATA/validation.text.jsonl" --shards 4 --out "$DATA/validation-s4"
fi

echo "== large boards"
mkdir -p "$DATA/large"
for case in estate museum; do
    rm -rf "${DATA:?}/large/$case"  # the exporter refuses an existing directory; this script can run again
    (cd "$MURDOKU_LAB" && "$PY" -m murdoku_lab.setter.export_queries \
        --input "murdoku_lab/visual/cases/$case.json" --out "$DATA/large/$case" --views text)
done
cat "$DATA/large/estate/text.rl.jsonl" "$DATA/large/museum/text.rl.jsonl" >"$DATA/large/large.text.jsonl"

echo "== validation split, screenshot view"
python3 "$REPO/vision/vision_prep.py" data "$DATA/hf/query_rollouts.jsonl" --out "$DATA/validation.vision.jsonl" \
    --asset-root "$DATA/hf" --expect 106
"$PY" "$REPO/vision/vision_prep.py" vt --all --vision "$DATA/validation.vision.jsonl" \
    --text "$DATA/hf/query_rollouts.jsonl" --out "$DATA/validation.vision-vt.jsonl"
for set in vision:validation.vision.jsonl vision-vt:validation.vision-vt.jsonl; do
    dir="$DATA/validation-${set%%:*}-s4"
    if [ -e "$dir" ]; then
        echo "keeping the existing $dir (delete it to rebuild)"
    else
        python3 "$REPO/bench/make_shards.py" "$DATA/${set#*:}" --observation vision --shards 4 --out "$dir"
    fi
done
cat "$DATA/validation.text.jsonl" "$DATA/validation.vision.jsonl" "$DATA/validation.vision-vt.jsonl" \
    >"$DATA/comparison_queries.jsonl"

echo "== check against the reported runs"
python3 "$REPO/scripts/check_sets.py" "$DATA"
