#!/usr/bin/env python3
"""Extract evaluation rows from a dataset's query_rollouts.jsonl, unchanged and in file order.

Without options it writes the text view of the released validation split: byte-identical to the input of
the reported runs when the dataset is downloaded at the revision in data/expected/sets.json (106 rows).
The options select other rows, as scripts/prepare_sets_v2.sh does for Murdoku Bench v2:

  --split NAME           rows of this split (default validation; '' keeps every split)
  --observation VIEW     text (default) or vision ('' keeps both)
  --variant NAME         only cases of this variant, such as classic or course
  --side N               only boards N squares wide
  --only FILE            only these cases: a JSON list of content hashes, or an object with one such list
                         (the dataset's lite.json)
  --expect N             fail unless exactly N rows are written

Each row is written as json.dumps of the dataset's row, as for the reported runs, so the evaluator sees exactly
the released prompt and tool schemas.

Usage:
    python scripts/extract_validation.py data/hf/query_rollouts.jsonl data/validation.text.jsonl
    python scripts/extract_validation.py RELEASE/main/query_rollouts.jsonl data/v2/v2test.text.jsonl \\
        --split test --variant classic --expect 1000
"""

import argparse
import json
import sys


def case_id(query):
    return query.get("paired_case_id") or query["prompt_uid"].split("-vision")[0]


def read_only(path):
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if isinstance(value, dict):
        lists = [v for v in value.values() if isinstance(v, list)]
        if len(lists) != 1:
            raise SystemExit(f"{path}: expected one list of content hashes, found {len(lists)}")
        value = lists[0]
    return set(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="query_rollouts.jsonl of the dataset")
    parser.add_argument("target", help="output JSONL")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--observation", default="text")
    parser.add_argument("--variant", default="")
    parser.add_argument("--side", type=int, default=0)
    parser.add_argument("--only", default="")
    parser.add_argument("--expect", type=int, default=None)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    only = read_only(args.only) if args.only else None
    with open(args.source, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    total, keep = len(rows), []
    for row in rows:
        query = row["query"]
        case = query.get("murdoku_case") or {}
        if args.split and query.get("split") != args.split:
            continue
        if args.observation and query.get("murdoku_observation", "text") != args.observation:
            continue
        if args.variant and case.get("variant") != args.variant:
            continue
        if args.side and int((case.get("scene") or {}).get("W", 0)) != args.side:
            continue
        if only is not None and case_id(query) not in only:
            continue
        keep.append(row)
    if args.expect is not None and len(keep) != args.expect:
        raise SystemExit(f"{args.source}: {len(keep)} rows match, expected {args.expect}")
    # json.dumps of each row, as for the reported runs: the content is the dataset's, unchanged.
    with open(args.target, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in keep)
    view = args.observation or "any view"
    print(f"{len(keep)} {args.split or 'any split'} {view} queries of {total} rows -> {args.target}")


if __name__ == "__main__":
    main()
