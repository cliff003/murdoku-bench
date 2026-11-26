#!/usr/bin/env python3
"""Compare prepared evaluation inputs with the expected ones (data/expected/sets.json, or another --expected file).

Checks every file's SHA-256 and its prompt_uid list. A different hash with the same uids usually
means a different dataset revision or Murdoku Lab commit: the puzzles are the same, but the
prompts may differ, so results are not directly comparable.

An expected file lists each query file with "sha256", "rows" and either "prompt_uids" (the list) or
"prompt_uids_sha256" (the SHA-256 of the uids joined by newlines, for large sets), and each JSON file whose
content depends on the machine's paths under "other_files" with the keys to ignore.

Usage:
    python scripts/check_sets.py [DATA_DIR]      (default: data; expected: data/expected/sets.json)
    python scripts/check_sets.py data/v2 --expected data/expected/sets-v2.json
    python scripts/check_sets.py data/v2 --expected data/expected/sets-v2.json --write   (maintainers: record)
"""

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_EXPECTED = REPO / "data" / "expected" / "sets.json"
PERMUTATION_PATH_KEYS = ["input", "output"]


def uids(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                out.append(row.get("query", row)["prompt_uid"])
    return out


def uids_digest(values):
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def content_digest(path, path_keys):
    """The hash of a JSON file without the fields that hold absolute paths of the machine that wrote it."""
    content = json.loads(path.read_text(encoding="utf-8"))
    for key in path_keys:
        content.pop(key, None)
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def same_uids(found, want):
    if "prompt_uids" in want:
        return found == want["prompt_uids"]
    return uids_digest(found) == want.get("prompt_uids_sha256")


def write_expected(data, expected_path, comment):
    """Record every query file (*.jsonl, recursively) and probe permutation of data as the expected inputs."""
    files = {}
    for path in sorted(data.rglob("*.jsonl")):
        if "release" in path.relative_to(data).parts:
            continue
        found = uids(path)
        files[str(path.relative_to(data))] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                              "rows": len(found), "prompt_uids_sha256": uids_digest(found)}
    other = {str(path.relative_to(data)): {"path_keys": PERMUTATION_PATH_KEYS,
                                           "sha256_without_paths": content_digest(path, PERMUTATION_PATH_KEYS)}
             for path in sorted(data.glob("probe_permutation*.json"))}
    expected_path.write_text(json.dumps({"comment": comment, "files": files, "other_files": other}, indent=1)
                             + "\n", encoding="utf-8")
    print(f"wrote {expected_path}: {len(files)} query files, {len(other)} other files")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="?", default=str(REPO / "data"))
    parser.add_argument("--expected", default=str(DEFAULT_EXPECTED))
    parser.add_argument("--write", action="store_true", help="record DATA as the expected inputs instead of checking")
    parser.add_argument("--comment", default="", help="with --write: the comment of the expected file")
    args = parser.parse_args(argv)
    data, expected_path = Path(args.data), Path(args.expected)
    if args.write:
        write_expected(data, expected_path, args.comment)
        return
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    label = "the reported runs" if expected_path.resolve() == DEFAULT_EXPECTED.resolve() else expected_path.name
    problems = 0
    for rel, want in expected["files"].items():
        path = data / rel
        if not path.exists():
            print(f"MISSING  {rel}")
            problems += 1
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest == want["sha256"]:
            print(f"ok       {rel} ({want['rows']} rows)")
        elif same_uids(uids(path), want):
            print(f"DIFFERS  {rel}: same {want['rows']} puzzles, different bytes (dataset revision or Murdoku Lab commit?)")
            problems += 1
        else:
            print(f"DIFFERS  {rel}: other puzzles than {label}")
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
        raise SystemExit(f"{problems} file(s) differ from {expected_path}")
    print(f"all inputs match {label}")


if __name__ == "__main__":
    main()
