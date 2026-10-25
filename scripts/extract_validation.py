#!/usr/bin/env python3
"""Extract the text view of the released validation split from the dataset's query_rollouts.jsonl.

The output is byte-identical to the input of the reported runs when the dataset is downloaded at
the revision in data/expected/sets.json (106 rows). Rows are written as the dataset holds them,
so the evaluator sees exactly the released prompt and tool schemas.

Usage:
    python scripts/extract_validation.py data/hf/query_rollouts.jsonl data/validation.text.jsonl
"""

import json
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(__doc__)
    source, target = argv
    with open(source, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    keep = [r for r in rows if r["query"]["split"] == "validation"
            and r["query"].get("murdoku_observation", "text") == "text"]
    with open(target, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in keep)
    print(f"{len(keep)} validation text queries of {len(rows)} rows -> {target}")


if __name__ == "__main__":
    main()
