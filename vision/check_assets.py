#!/usr/bin/env python3
"""Check a shard's screenshot files before the GPU job starts (called by scripts/run_local.sh).

For every screenshot (murdoku_observation == "vision") row of --input, each image part that is a
relative path must exist under --asset-root and have the sha256 that --asset-root/receipt.json
(the dataset downloader's receipt: {"revision", "files": {path: sha256}}) lists for it. Inline
data: URLs are not files and are skipped. Optional extras:

  --permutation FILE   the probe's S-off table (vision_prep.py data): the partner image of every
                       row's case is checked the same way, and against the table's own sha256
  --full-dir DIR       the probe's VF pages: DIR/images/<case>-full-fluent.png of every row's case
                       must match DIR/receipt.json when either the file or its receipt entry exists

Text-only shards (T, VX-T) have no image parts and pass at once, so the call is harmless for
every job. No pixel comparison. Exit 0 when everything matches, 1 when a file
is missing or differs, 2 for unusable arguments or inputs.

Self-contained, standard library only (Python 3.9+): run_local.sh runs it with `python -I`, which
does not put this directory on sys.path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MAX_LISTED = 20


class InputError(Exception):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        row = json.loads(line)
                    except ValueError as exc:
                        raise InputError(f"{path}:{number}: not JSON ({exc})")
                    rows.append(row.get("query", row) if isinstance(row, dict) else {})
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc}")
    return rows


def image_urls(query):
    urls = []
    for message in query.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    urls.append(str((part.get("image_url") or {}).get("url", "")))
    return urls


def load_receipt(root):
    path = Path(root) / "receipt.json"
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputError(f"{path}: {exc}")
    files = receipt.get("files")
    if not isinstance(files, dict) or not files:
        raise InputError(f"{path}: no files map")
    return files, receipt.get("revision")


class Checker:
    def __init__(self):
        self.problems = []
        self.checked = {}

    def file(self, root, relative, receipt, *, label, expected=None):
        """One relative file under root against the receipt (and an extra expected sha256)."""
        key = (str(root), relative)
        if key in self.checked:
            return
        root = Path(root).resolve()
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or root not in path.parents:
            self.problems.append(f"{label}: {relative!r} is outside {root}")
        elif relative not in receipt:
            self.problems.append(f"{label}: {relative} is not listed in {root}/receipt.json")
        elif not path.is_file():
            self.problems.append(f"{label}: {path} does not exist")
        else:
            actual = sha256_file(path)
            if actual != receipt[relative]:
                self.problems.append(f"{label}: {path} sha256 {actual} != receipt {receipt[relative]}")
            elif expected and actual != expected:
                self.problems.append(f"{label}: {path} sha256 {actual} != {expected}")
        self.checked[key] = True


def check(args):
    rows = read_rows(args.input)
    vision = [q for q in rows if q.get("murdoku_observation", "text") == "vision"]
    if not vision:
        print(f"[check_assets] {args.input}: {len(rows)} rows, no screenshot rows; nothing to check")
        return 0
    if not args.asset_root:
        raise InputError(f"{args.input}: {len(vision)} screenshot rows but no --asset-root (ASSET_ROOT)")
    receipt, revision = load_receipt(args.asset_root)
    checker = Checker()
    cases = []
    for query in vision:
        uid = query.get("prompt_uid", "?")
        cases.append(query.get("paired_case_id"))
        urls = image_urls(query)
        if not urls:
            checker.problems.append(f"{uid}: screenshot row without an image part")
        for url in urls:
            if url.startswith("data:"):
                continue
            checker.file(args.asset_root, url, receipt, label=uid)
    if args.permutation:
        try:
            perm = json.loads(Path(args.permutation).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise InputError(f"--permutation {args.permutation}: {exc}")
        pairs, singletons = perm.get("pairs") or {}, set(perm.get("singletons") or [])
        for case in cases:
            pair = pairs.get(case)
            if pair:
                checker.file(args.asset_root, pair.get("image", ""), receipt, label=f"{case} S-off partner",
                             expected=pair.get("sha256"))
            elif case not in singletons:
                checker.problems.append(f"{case}: neither paired nor a singleton in {args.permutation}")
    full = 0
    if args.full_dir:
        full_receipt, _ = load_receipt(args.full_dir)
        for case in cases:
            relative = f"images/{case}-full-fluent.png"
            if relative in full_receipt or (Path(args.full_dir) / relative).exists():
                full += 1
                checker.file(args.full_dir, relative, full_receipt, label=f"{case} VF page")
    files = len(checker.checked)
    if checker.problems:
        for problem in checker.problems[:MAX_LISTED]:
            print("error: " + problem, file=sys.stderr)
        if len(checker.problems) > MAX_LISTED:
            print(f"error: ... {len(checker.problems) - MAX_LISTED} more", file=sys.stderr)
        print(f"[check_assets] FAILED: {len(checker.problems)} problems in {len(vision)} screenshot rows",
              file=sys.stderr)
        return 1
    print(f"[check_assets] {len(vision)} screenshot rows, {files} files ({full} VF pages) match the receipt"
          f"{' @' + str(revision)[:12] if revision else ''}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="shard JSONL (INPUT)")
    parser.add_argument("--asset-root", default="", help="dataset root holding images/ and receipt.json (ASSET_ROOT)")
    parser.add_argument("--permutation", default="", help="probe_permutation.json (PROBE_PERMUTATION)")
    parser.add_argument("--full-dir", default="", help="VF page directory with images/ and receipt.json (PROBE_FULL_DIR)")
    args = parser.parse_args(argv)
    try:
        return check(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
