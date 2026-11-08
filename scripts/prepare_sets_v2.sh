#!/usr/bin/env bash
# Build the Murdoku Bench v2 evaluation inputs from the v2.1 problem sets and check them (docs/running.md).
#
#   bash scripts/prepare_sets_v2.sh [DATA_DIR]
#
# The sets are the dataset BENCH_V2_REPO at BENCH_V2_REVISION (env/pins.env, tag v2.1), downloaded with Murdoku
# Lab's downloader (MURDOKU_LAB from local.env; the dataset is private, so the Hugging Face token needs read
# access). Set BENCH_V2_SOURCE to a local copy (a folder with SHA256SUMS, main/, casebook/ and lite-preset/) to
# skip the download. Either way every file is checked against SHA256SUMS before anything is written.
#
# Writes into DATA_DIR/v2 (default data/v2):
#   release                       the sets: a symbolic link to BENCH_V2_SOURCE, or the downloaded folder
#   v2test.text.jsonl             main/ test text rows of the classic boards, 6x6 to 9x9 (1,000)
#   v2ladder.text.jsonl           main/ test text rows of the course boards, 10x10 to 24x24 (60)
#   v2ladder16.text.jsonl         the 16x16 course boards (10), for the 100-turn check
#   v2lite.text.jsonl             the lite cases (lite.json) of v2test (200)
#   v2lite-themeA.text.jsonl      lite-preset/ text rows: the lite cases with preset names (200)
#   v2lite-themeB.text.jsonl      casebook/ text rows: the lite cases with setting-pack themes (200)
#   v2dev.text.jsonl              main/ validation text rows (46)
#   v2test.vision-fluent.jsonl    main/ test screenshot rows (1,000); asset root release/main
#   v2dev.vision-fluent.jsonl     main/ validation screenshot rows (40); asset root release/main
#   v2lite.vision-casebook.jsonl  casebook/ screenshot rows (200); asset root release/casebook
#   probe_permutation.*.json      the perception probe's S-off tables of the three screenshot sets
#   <set>-s<N>/                   N stratified shards of a set, with its smoke.jsonl (bench/make_shards.py)
# and ends with scripts/check_sets.py against data/expected/sets-v2.json. Run it again after deleting DATA_DIR/v2.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -f "$REPO/local.env" ]; then
    # shellcheck disable=SC1091
    source "$REPO/local.env"
fi
# shellcheck disable=SC1091
source "$REPO/env/pins.env"
DATA=$(mkdir -p "${1:-$REPO/data}" && cd "${1:-$REPO/data}" && pwd)/v2
[ ! -e "$DATA" ] || { echo "error: $DATA exists; delete it to rebuild" >&2; exit 2; }
mkdir -p "$DATA"

if [ -n "${BENCH_V2_SOURCE:-}" ]; then
    SRC=$(cd "$BENCH_V2_SOURCE" && pwd -P)
    echo "== the v2.1 sets from $SRC"
    ln -s "$SRC" "$DATA/release"
else
    : "${MURDOKU_LAB:?set MURDOKU_LAB in local.env (scripts/setup_env.sh), or BENCH_V2_SOURCE to a local copy}"
    PY="${PYTHON:-$MURDOKU_LAB/.venv/bin/python}"
    echo "== dataset $BENCH_V2_REPO @ $BENCH_V2_REVISION"
    (cd "$MURDOKU_LAB" && "$PY" scripts/download_data.py --repo "$BENCH_V2_REPO" \
        --revision "$BENCH_V2_REVISION" --output "$DATA/release")
    SRC="$DATA/release"
fi
echo "== checksums"
if command -v sha256sum >/dev/null; then
    (cd "$SRC" && sha256sum -c --quiet SHA256SUMS)
else
    (cd "$SRC" && shasum -a 256 -c --quiet SHA256SUMS)
fi

X=(python3 "$REPO/scripts/extract_validation.py")
MAIN="$SRC/main/query_rollouts.jsonl"
echo "== text rows"
"${X[@]}" "$MAIN" "$DATA/v2test.text.jsonl" --split test --variant classic --expect 1000
"${X[@]}" "$MAIN" "$DATA/v2ladder.text.jsonl" --split test --variant course --expect 60
"${X[@]}" "$MAIN" "$DATA/v2ladder16.text.jsonl" --split test --variant course --side 16 --expect 10
"${X[@]}" "$MAIN" "$DATA/v2lite.text.jsonl" --split test --variant classic --only "$SRC/lite.json" --expect 200
"${X[@]}" "$SRC/lite-preset/query_rollouts.jsonl" "$DATA/v2lite-themeA.text.jsonl" --split test --expect 200
"${X[@]}" "$SRC/casebook/query_rollouts.jsonl" "$DATA/v2lite-themeB.text.jsonl" --split test --expect 200
"${X[@]}" "$MAIN" "$DATA/v2dev.text.jsonl" --split validation --expect 46

echo "== screenshot rows"
prep() {  # prep SOURCE SPLIT OUT ASSET_ROOT EXPECT PERMUTATION
    python3 "$REPO/vision/vision_prep.py" data "$1" --split "$2" --out "$DATA/$3" --asset-root "$4" --expect "$5" \
        --permutation "$DATA/$6"
}
prep "$MAIN" test v2test.vision-fluent.jsonl "$SRC/main" 1000 probe_permutation.v2test-fluent.json
prep "$MAIN" validation v2dev.vision-fluent.jsonl "$SRC/main" 40 probe_permutation.v2dev-fluent.json
prep "$SRC/casebook/query_rollouts.jsonl" test v2lite.vision-casebook.jsonl "$SRC/casebook" 200 \
    probe_permutation.v2lite-casebook.json

echo "== shards"
shard() {  # shard SET COUNT
    python3 "$REPO/bench/make_shards.py" "$DATA/$1.jsonl" --split '' --observation '' --shards "$2" \
        --out "$DATA/$1-s$2"
}
for count in 8 12 16 24; do
    shard v2test.text "$count"
    shard v2test.vision-fluent "$count"
done
for count in 2 4; do
    shard v2ladder.text "$count"
done
for set in v2lite.text v2lite-themeA.text v2lite-themeB.text v2lite.vision-casebook; do
    shard "$set" 4
done
shard v2dev.text 1
shard v2dev.vision-fluent 1

echo "== check"
python3 "$REPO/scripts/check_sets.py" "$DATA" --expected "$REPO/data/expected/sets-v2.json"
