#!/usr/bin/env python3
"""Compare prepared evaluation inputs with the inputs of the reported runs (data/expected/sets.json).

Checks every file's SHA-256 and its prompt_uid list. A different hash with the same uids usually
means a different dataset revision or Murdoku Lab commit: the puzzles are the same, but the
prompts may differ, so results are not directly comparable.

Usage:
    python scripts/check_sets.py [DATA_DIR]      (default: data)
"""

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def uids(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                out.append(row.get("query", row)["prompt_uid"])
    return out


def content_digest(path, path_keys):
    """The hash of a JSON file without the fields that hold absolute paths of the machine that wrote it."""
    content = json.loads(path.read_text(encoding="utf-8"))
    for key in path_keys:
        content.pop(key, None)
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    data = Path(argv[0]) if argv else REPO / "data"
    expected = json.loads((REPO / "data" / "expected" / "sets.json").read_text(encoding="utf-8"))
    problems = 0
    for rel, want in expected["files"].items():
        path = data / rel
        if not path.exists():
            print(f"MISSING  {rel}")
            problems += 1
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        same_uids = uids(path) == want["prompt_uids"]
        if digest == want["sha256"]:
            print(f"ok       {rel} ({want['rows']} rows)")
        elif same_uids:
            print(f"DIFFERS  {rel}: same {want['rows']} puzzles, different bytes (dataset revision or Murdoku Lab commit?)")
            problems += 1
        else:
            print(f"DIFFERS  {rel}: other puzzles than the reported runs")
            problems += 1
    for rel, want in expected.get("other_files", {}).items():
        path = data / rel
        if not path.exists():
            print(f"MISSING  {rel}")
            problems += 1
        elif content_digest(path, want["path_keys"]) == want["sha256_without_paths"]:
            print(f"ok       {rel}")
        else:
            print(f"DIFFERS  {rel}")
            problems += 1
    if problems:
        raise SystemExit(f"{problems} file(s) differ from data/expected/sets.json")
    print("all inputs match the reported runs")


if __name__ == "__main__":
    main()
