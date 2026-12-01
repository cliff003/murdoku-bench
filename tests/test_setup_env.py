"""scripts/setup_env.sh rebuilds a pinned commit that its repository does not have from a base commit and a patch."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / "scripts" / "setup_env.sh"
PATCH = REPO / "env" / "murdoku-lab-art.patch"


def pins():
    lines = (REPO / "env" / "pins.env").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def git(directory, *args, **env):
    result = subprocess.run(["git", "-C", str(directory), *args], check=True, capture_output=True, text=True,
                            env={**os.environ, **env})
    return result.stdout.strip()


@unittest.skipUnless(shutil.which("git") and shutil.which("bash"), "needs git and bash")
class PinnedCheckoutTest(unittest.TestCase):
    """The function runs as written in the script, against a repository built here."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        function = re.search(r"^pinned_checkout\(\) \{\n.*?^\}\n", SETUP.read_text(encoding="utf-8"), re.M | re.S)
        (cls.root / "run.sh").write_text('set -euo pipefail\ndie() { echo "error: $*" >&2; exit 1; }\n'
                                         + function.group(0) + 'pinned_checkout "$@"\n', encoding="utf-8")
        # The upstream repository has only the base commit; the fix exists as a patch file.
        cls.upstream = cls.root / "upstream"
        who = {"GIT_AUTHOR_NAME": "First Author", "GIT_AUTHOR_EMAIL": "first@example.org",
               "GIT_COMMITTER_NAME": "First Author", "GIT_COMMITTER_EMAIL": "first@example.org"}
        when = {"GIT_AUTHOR_DATE": "2026-01-02T03:04:05+09:00", "GIT_COMMITTER_DATE": "2026-01-02T03:04:05+09:00"}
        subprocess.run(["git", "init", "-q", str(cls.upstream)], check=True)
        git(cls.upstream, "config", "uploadpack.allowAnySHA1InWant", "true")
        (cls.upstream / "board.txt").write_text("one square\n", encoding="utf-8")
        git(cls.upstream, "add", "board.txt")
        git(cls.upstream, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "Base", **who, **when)
        cls.base = git(cls.upstream, "rev-parse", "HEAD")
        (cls.upstream / "board.txt").write_text("every square\n", encoding="utf-8")
        git(cls.upstream, "-c", "commit.gpgsign=false", "commit", "-q", "-am", "Draw every square\n\nWhy it matters.",
            **who, **when)
        cls.commit = git(cls.upstream, "rev-parse", "HEAD")
        cls.patch = cls.root / "fix.patch"
        cls.patch.write_text(git(cls.upstream, "format-patch", "-1", "--stdout", "--no-signature") + "\n",
                             encoding="utf-8")
        git(cls.upstream, "reset", "-q", "--hard", cls.base)
        git(cls.upstream, "reflog", "expire", "--expire=now", "--all")
        git(cls.upstream, "gc", "-q", "--prune=now")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_checkout(self, name, *extra):
        # Another identity and time zone in the environment must not change the rebuilt commit.
        env = {**os.environ, "GIT_AUTHOR_NAME": "Someone Else", "GIT_AUTHOR_EMAIL": "else@example.org",
               "GIT_COMMITTER_NAME": "Someone Else", "GIT_COMMITTER_EMAIL": "else@example.org", "TZ": "UTC"}
        env.pop("GIT_AUTHOR_DATE", None), env.pop("GIT_COMMITTER_DATE", None)
        return subprocess.run(["bash", str(self.root / "run.sh"), self.upstream.as_uri(), *extra[:1],
                               str(self.root / name), *extra[1:]], capture_output=True, text=True, env=env)

    def test_the_base_and_the_patch_rebuild_the_commit(self):
        self.assertNotEqual(subprocess.run(["git", "-C", str(self.upstream), "cat-file", "-e", self.commit]).returncode, 0)
        result = self.run_checkout("patched", self.commit, self.base, str(self.patch))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(self.root / "patched", "rev-parse", "HEAD"), self.commit)
        self.assertEqual((self.root / "patched" / "board.txt").read_text(encoding="utf-8"), "every square\n")
        again = self.run_checkout("patched", self.commit, self.base, str(self.patch))
        self.assertEqual(again.returncode, 0, again.stderr)

    def test_a_patch_that_gives_another_commit_stops_the_setup(self):
        other = self.root / "other.patch"
        other.write_text(self.patch.read_text(encoding="utf-8").replace("Why it matters.", "Another message."),
                         encoding="utf-8")
        result = self.run_checkout("mismatch", self.commit, self.base, str(other))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"not {self.commit}", result.stderr)
        self.assertFalse((self.root / "mismatch").exists())

    def test_a_commit_in_the_repository_needs_no_patch(self):
        result = self.run_checkout("plain", self.base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(self.root / "plain", "rev-parse", "HEAD"), self.base)


class ArtPatchTest(unittest.TestCase):
    def test_the_patch_is_the_pinned_commit_on_the_pinned_base(self):
        head = PATCH.read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(head.split()[1], pins()["MURDOKU_LAB_ART_COMMIT"])
        self.assertEqual(len(pins()["MURDOKU_LAB_ART_BASE"]), 40)
        setup = SETUP.read_text(encoding="utf-8")
        self.assertIn('"$MURDOKU_LAB_ART_BASE" "$REPO/env/murdoku-lab-art.patch"', setup)


if __name__ == "__main__":
    unittest.main()
