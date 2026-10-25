#!/usr/bin/env python3
"""Split Murdoku evaluation queries into stratified shards for baseline runs.

Input is query JSONL as released by Murdoku Lab: each line is either a bare query
record or a unified {"query": ..., "rollout": ...} row. Rows are kept unchanged,
so the evaluator sees exactly the released prompt and tool schemas.

Rows are grouped by board size and difficulty band. Within a group they are
sorted by prompt_uid and dealt round-robin over the shards, with one counter that
runs across groups, so shard sizes differ by at most one and every shard gets a
similar mix of short and long episodes. The assignment depends only on the input
file and the shard count.

The smoke subset takes the first `--smoke-per-stratum` rows of every group whose
board side is at most `--smoke-max-side`; with the released validation split that
is one 6x6 to 9x9 puzzle per difficulty band, eight puzzles in total.

Example:
    python make_shards.py data/validation.text.jsonl --shards 4 --out data/baselines
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def query_of(row):
    return row.get("query", row)


def load_rows(path, split="validation", observation="text"):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            query = query_of(row)
            if split and query.get("split") != split:
                continue
            if observation and query.get("murdoku_observation", "text") != observation:
                continue
            rows.append(row)
    uids = [query_of(row)["prompt_uid"] for row in rows]
    duplicates = [uid for uid, n in Counter(uids).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate prompt_uid values: {duplicates[:5]}")
    return rows


def stratum(row):
    case = query_of(row)["murdoku_case"]
    scene = case["scene"]
    return int(scene["W"]), int(scene["H"]), case.get("target_band") or "unbanded"


BAND_ORDER = {"easy": 0, "medium": 1, "hard": 2, "expert": 3}


def stratum_sort_key(key):
    width, height, band = key
    return width, height, BAND_ORDER.get(band, len(BAND_ORDER)), band


def stratum_label(key):
    width, height, band = key
    return f"{width}x{height}/{band}"


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row)
    for key in groups:
        groups[key].sort(key=lambda row: query_of(row)["prompt_uid"])
    return {key: groups[key] for key in sorted(groups, key=stratum_sort_key)}


def assign(rows, shards):
    if shards < 1:
        raise ValueError("shards must be positive")
    out = [[] for _ in range(shards)]
    counter = 0
    for members in grouped(rows).values():
        for row in members:
            out[counter % shards].append(row)
            counter += 1
    return out


def smoke_subset(rows, per_stratum=1, max_side=9):
    subset = []
    for (width, height, _), members in grouped(rows).items():
        if max(width, height) <= max_side:
            subset.extend(members[:per_stratum])
    return subset


def composition(rows):
    counts = Counter(stratum(row) for row in rows)
    return {stratum_label(key): counts[key] for key in sorted(counts, key=stratum_sort_key)}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="query or unified query/rollout JSONL")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--split", default="validation", help="keep rows of this split ('' keeps all)")
    parser.add_argument("--observation", default="text", help="text or vision ('' keeps all)")
    parser.add_argument("--smoke-per-stratum", type=int, default=1)
    parser.add_argument("--smoke-max-side", type=int, default=9)
    args = parser.parse_args(argv)

    rows = load_rows(args.input, args.split, args.observation)
    if not rows:
        raise SystemExit("no rows left after filtering")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob("shard-*.jsonl"))
    if existing:
        raise SystemExit(f"{out} already contains shards; choose a new directory")

    manifest = {
        "input": str(Path(args.input).resolve()),
        "input_sha256": sha256(args.input),
        "split": args.split,
        "observation": args.observation,
        "rows": len(rows),
        "composition": composition(rows),
        "shards": [],
    }
    for index, members in enumerate(assign(rows, args.shards), start=1):
        name = f"shard-{index:02d}-of-{args.shards:02d}.jsonl"
        write_jsonl(out / name, members)
        manifest["shards"].append(
            {
                "file": name,
                "rows": len(members),
                "composition": composition(members),
                "prompt_uids": [query_of(row)["prompt_uid"] for row in members],
            }
        )
    smoke = smoke_subset(rows, args.smoke_per_stratum, args.smoke_max_side)
    write_jsonl(out / "smoke.jsonl", smoke)
    manifest["smoke"] = {
        "file": "smoke.jsonl",
        "rows": len(smoke),
        "composition": composition(smoke),
        "prompt_uids": [query_of(row)["prompt_uid"] for row in smoke],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows -> {args.shards} shards of {[s['rows'] for s in manifest['shards']]} rows; "
          f"smoke subset {len(smoke)} rows; manifest {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
