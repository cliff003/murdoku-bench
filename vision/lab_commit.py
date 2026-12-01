"""The Murdoku Lab commit the kit's lab-backed modules are written against, and the check for it.

vision_bench.py, perception_probe.py, vision_prep.py (vt, vx), vision_report.py (grade-probe,
check #7) and perception_probe_selftest.py patch or import murdoku_lab internals of one commit,
EXPECTED_LAB_COMMIT (52f85f1, the commit in env/pins.env). They call assert_lab_commit(who) at start-up,
which exits with status 1 unless the imported murdoku_lab package lives in a checkout at exactly
that commit with no tracked changes and no untracked files inside murdoku_lab/. Untracked files
elsewhere in the checkout do not count.

Test override, for local tests only: a lab tree WITHOUT .git (a `git archive` extract) cannot be
asked for its commit, so KIT_LAB_COMMIT_STAMP may name a JSON file {"commit": "<40 hex>", ...}
whose commit is then used (source "stamp"). The stamp is ignored, with a warning, whenever the
tree has .git, so it can never override git in a real run. Every record that carries the lab info
keeps "source"; vision_report.py check rejects "stamp" unless --allow-test-stamp is given.

Standard library only (Python 3.9+).

Usage (prints the info as JSON; exit 1 when it is not the expected commit):
    python lab_commit.py [LAB_ROOT]
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

EXPECTED_LAB_COMMIT = "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd"
# The art commit: the second checkout that draws casebook frames (casebook_render.py), with the files of the commit
# that drew the published casebook images of Murdoku Bench v2 (MURDOKU_LAB_ART_COMMIT in env/pins.env). It is not
# in Murdoku Lab's repository: scripts/setup_env.sh rebuilds it from MURDOKU_LAB_ART_BASE and
# env/murdoku-lab-art.patch.
EXPECTED_ART_COMMIT = "1ae722c11358d8e7065ad8130a41be989b8def73"
STAMP_ENV = "KIT_LAB_COMMIT_STAMP"
PACKAGE = "murdoku_lab"


class LabCommitError(RuntimeError):
    pass


def lab_root() -> Path:
    """The directory holding the murdoku_lab package that `import murdoku_lab` would load."""
    spec = importlib.util.find_spec(PACKAGE)
    if spec is None or not spec.origin:
        raise LabCommitError(f"{PACKAGE} is not importable")
    return Path(spec.origin).resolve().parents[1]


def _git(root, *args):
    # --no-optional-locks: concurrent jobs share the checkout; status must not rewrite its index.
    return subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args], capture_output=True, text=True,
                          check=True, timeout=60).stdout


def lab_commit_info(root=None) -> dict:
    """{"commit", "source" ("git" | "stamp" | None), "dirty", "dirty_files", "root", "stamp", "error"}."""
    info = {"commit": None, "source": None, "dirty": False, "dirty_files": [], "root": None,
            "stamp": None, "error": None}
    try:
        root = Path(root).resolve() if root else lab_root()
    except LabCommitError as exc:
        info["error"] = str(exc)
        return info
    info["root"] = str(root)
    stamp = os.environ.get(STAMP_ENV)
    if (root / ".git").exists():
        if stamp:
            print(f"warning: {STAMP_ENV} ignored: {root} has .git", file=sys.stderr)
        try:
            info["commit"] = _git(root, "rev-parse", "HEAD").strip()
            tracked = _git(root, "status", "--porcelain", "--untracked-files=no").splitlines()
            untracked = _git(root, "status", "--porcelain", "--untracked-files=all", "--", PACKAGE).splitlines()
            changed = sorted({line for line in tracked + untracked if line.strip()})
            info["dirty"] = bool(changed)
            info["dirty_files"] = changed[:20]
            info["source"] = "git"
        except (OSError, subprocess.SubprocessError) as exc:
            info["error"] = f"git failed in {root}: {exc!r}"[:500]
        return info
    if not stamp:
        info["error"] = f"{root} has no .git and {STAMP_ENV} is not set"
        return info
    info["stamp"] = str(Path(stamp).resolve())
    try:
        commit = json.loads(Path(stamp).read_text(encoding="utf-8"))["commit"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        info["error"] = f"unreadable {STAMP_ENV} {stamp}: {exc!r}"[:500]
        return info
    if not (isinstance(commit, str) and len(commit) == 40):
        info["error"] = f"{STAMP_ENV} {stamp}: commit must be 40 hex characters"
        return info
    print(f"warning: murdoku_lab commit taken from the test stamp {stamp} ({root} has no .git)", file=sys.stderr)
    info["commit"], info["source"] = commit, "stamp"
    return info


def problems(info, expected=EXPECTED_LAB_COMMIT):
    found = []
    if info.get("error"):
        found.append(info["error"])
    elif info.get("commit") != expected:
        found.append(f"commit {info.get('commit')}, expected {expected}")
    if info.get("dirty"):
        found.append(f"tree is dirty: {info.get('dirty_files')}")
    return found


def assert_lab_commit(who, expected=EXPECTED_LAB_COMMIT) -> dict:
    """The lab info when murdoku_lab is the expected clean commit; otherwise SystemExit (status 1)."""
    info = lab_commit_info()
    found = problems(info, expected)
    if found:
        raise SystemExit(f"{who}: murdoku_lab at {info.get('root')} is not usable ({'; '.join(found)}); "
                         f"the kit needs commit {expected}")
    return info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    info = lab_commit_info(argv[0] if argv else None)
    print(json.dumps(info, indent=2))
    found = problems(info)
    for problem in found:
        print("error: " + problem, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
