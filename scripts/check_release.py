#!/usr/bin/env python3
"""Scan the repository for what must not reach a public repository.

    python3 scripts/check_release.py [PATH ...]      (default: every file git tracks or would track)

Reports text outside the repository's working language, absolute paths from someone's machine and
strings shaped like credentials, one line per hit. The exit status is 1 if there are any.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

RULES = (
    # Chinese, Japanese and Korean text, including full-width punctuation. Publishable files are English only.
    ("non-English text", re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")),
    ("machine-specific path", re.compile(r"(?<![\w./-])/(?:home|Users|storage|scratch|nethome|gpfs|lustre|mnt|data)/[\w.-]+/")),
    ("credential", re.compile(r"\b(?:hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})\b")),
    ("credential", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    # The repository is for any machine: no names of one cluster, and no ids of its jobs.
    ("cluster-specific text", re.compile(r"\b(?:P[A]CE|co[c]-ice|ic[e]-gpu|ic[e]-bw-gpu|logi[n]-ice[\w-]*|at[l]1-\d[\w-]*|kya[n]66)\b")),
    ("cluster-specific text", re.compile(r"\bjobs? \d{7}\b")),
)


def repository_files():
    """Everything git tracks or would track, so that new files are scanned before their first commit."""
    listing = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             check=True, capture_output=True, text=True)
    return [REPO / name for name in listing.stdout.split("\0") if name]


def scan_text(text):
    """(line number, rule, matched text) for every hit in a file's text."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        for label, pattern in RULES:
            found = pattern.search(line)
            if found:
                hits.append((number, label, found.group(0)))
    return hits


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    paths = [Path(name) for name in argv] or repository_files()
    total = 0
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue  # binary files, submodule entries and files deleted from the working tree
        for number, label, match in scan_text(text):
            total += 1
            print(f"{path}:{number}: {label}: {match}")
    print(f"{len(paths)} files scanned, {total} problems")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
