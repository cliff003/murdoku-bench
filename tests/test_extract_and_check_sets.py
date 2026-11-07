"""scripts/extract_validation.py row selection and scripts/check_sets.py with another expected file."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import check_sets  # noqa: E402
import extract_validation  # noqa: E402


def query(uid, split="test", view="text", variant="classic", side=6):
    q = {"prompt_uid": uid if view == "text" else f"{uid}-vision", "paired_case_id": uid, "split": split,
         "murdoku_observation": view, "murdoku_case": {"variant": variant, "scene": {"W": side, "H": side}}}
    return {"query": q, "rollout": None}


class ExtractTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rows = [query("a"), query("b", side=7), query("c", variant="course", side=16), query("d", split="validation"),
                query("a", view="vision"), query("e", variant="course", side=10)]
        self.source = self.root / "query_rollouts.jsonl"
        # compact separators: the output is json.dumps of each row, as for the reported runs, not the file's bytes
        self.source.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
        self.target = self.root / "out.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def extract(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            extract_validation.main([str(self.source), str(self.target), *argv])
        return [json.loads(line)["query"]["prompt_uid"] for line in self.target.read_text().splitlines()]

    def test_default_is_the_validation_text_view(self):
        self.assertEqual(self.extract(), ["d"])
        line = self.target.read_text().splitlines()[0]
        self.assertEqual(line, json.dumps(query("d", split="validation")))

    def test_filters(self):
        self.assertEqual(self.extract("--split", "test"), ["a", "b", "c", "e"])
        self.assertEqual(self.extract("--split", "test", "--variant", "classic"), ["a", "b"])
        self.assertEqual(self.extract("--split", "test", "--variant", "course", "--side", "16"), ["c"])
        self.assertEqual(self.extract("--split", "test", "--observation", "vision"), ["a-vision"])
        self.assertEqual(self.extract("--split", "", "--observation", ""), ["a", "b", "c", "d", "a-vision", "e"])
        only = self.root / "lite.json"
        only.write_text(json.dumps({"rule": "first", "content_hashes": ["a", "c"]}))
        self.assertEqual(self.extract("--split", "test", "--observation", "", "--only", str(only)),
                         ["a", "c", "a-vision"])

    def test_expect(self):
        self.assertEqual(self.extract("--split", "test", "--expect", "4"), ["a", "b", "c", "e"])
        with self.assertRaises(SystemExit):
            self.extract("--split", "test", "--expect", "5")


class CheckSetsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "v2"
        (self.data / "set-s2").mkdir(parents=True)
        (self.data / "set.jsonl").write_text(json.dumps(query("a")) + "\n" + json.dumps(query("b")) + "\n")
        (self.data / "set-s2" / "shard-01-of-02.jsonl").write_text(json.dumps(query("a")) + "\n")
        (self.data / "probe_permutation.set.json").write_text(json.dumps({"input": "/x", "output": "/y", "pairs": []}))
        self.expected = Path(self.tmp.name) / "sets-v2.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_check(self, *argv):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            check_sets.main([str(self.data), "--expected", str(self.expected), *argv])
        return printed.getvalue()

    def test_write_then_check(self):
        self.run_check("--write", "--comment", "test")
        recorded = json.loads(self.expected.read_text())
        self.assertEqual(sorted(recorded["files"]), ["set-s2/shard-01-of-02.jsonl", "set.jsonl"])
        self.assertEqual(recorded["files"]["set.jsonl"]["rows"], 2)
        self.assertIn("probe_permutation.set.json", recorded["other_files"])
        self.assertIn("all inputs match sets-v2.json", self.run_check())
        # a permutation written on another machine (other absolute paths) still matches
        (self.data / "probe_permutation.set.json").write_text(json.dumps({"input": "/z", "output": "/w", "pairs": []}))
        self.run_check()
        (self.data / "set.jsonl").write_text(json.dumps(query("a"), separators=(",", ":")) + "\n"
                                             + json.dumps(query("b")) + "\n")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), self.assertRaises(SystemExit):
            check_sets.main([str(self.data), "--expected", str(self.expected)])
        self.assertIn("same 2 puzzles, different bytes", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
