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
# and ends with scripts/check_sets.py, which compares every file with data/expected/sets.json.
# MURDOKU_LAB must be a checkout of Murdoku Lab v0.2.0 (commit 52f85f1) with its .venv.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -f "$REPO/local.env" ]; then
    # shellcheck disable=SC1091
    source "$REPO/local.env"
fi
: "${MURDOKU_LAB:?set MURDOKU_LAB to a Murdoku Lab checkout (v0.2.0, commit 52f85f1)}"
DATA=$(mkdir -p "${1:-$REPO/data}" && cd "${1:-$REPO/data}" && pwd)
PY="${PYTHON:-$MURDOKU_LAB/.venv/bin/python}"
DATASET_REVISION=3fc8b232c65573cb04e6cf06a3ac984402b64460
LAB_COMMIT=52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd

commit=$(git -C "$MURDOKU_LAB" rev-parse HEAD 2>/dev/null || echo unknown)
if [ "$commit" != "$LAB_COMMIT" ]; then
    echo "warning: $MURDOKU_LAB is at $commit, not $LAB_COMMIT (v0.2.0); the large-board prompts may differ" >&2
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
    (cd "$MURDOKU_LAB" && "$PY" -m murdoku_lab.setter.export_queries \
        --input "murdoku_lab/visual/cases/$case.json" --out "$DATA/large/$case" --views text)
done
cat "$DATA/large/estate/text.rl.jsonl" "$DATA/large/museum/text.rl.jsonl" >"$DATA/large/large.text.jsonl"

echo "== check against the reported runs"
python3 "$REPO/scripts/check_sets.py" "$DATA"
