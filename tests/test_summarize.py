import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import summarize  # noqa: E402


def query(uid, side, band):
    return {"query": {"prompt_uid": uid, "murdoku_case": {"scene": {"W": side, "H": side}, "target_band": band}}}


def result(uid, solved=False, infra=False, accuracy=0.0, turns=10, tokens=5000, submitted=True):
    if infra:
        return {"case_id": uid, "reward": None, "termination": "request_or_environment_failure",
                "turns": 1, "generated_tokens": 100, "seconds": 5.0, "score": None, "submit_turn": None}
    return {
        "case_id": uid,
        "reward": 1.0 if solved else 0.0,
        "termination": "terminal" if submitted else "turn_limit",
        "turns": turns,
        "generated_tokens": tokens,
        "seconds": 60.0,
        "errors": 1,
        "submit_turn": turns if submitted else None,
        "score": {"solved": solved, "placement_accuracy": 1.0 if solved else accuracy},
    }


class StatisticsTest(unittest.TestCase):
    def test_wilson(self):
        low, high = summarize.wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)
        self.assertEqual(summarize.wilson(0, 10)[0], 0.0)
        self.assertTrue(all(math.isnan(x) for x in summarize.wilson(0, 0)))

    def test_mcnemar_exact(self):
        self.assertEqual(summarize.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(summarize.mcnemar_exact(5, 0), 0.0625)
        self.assertEqual(summarize.mcnemar_exact(3, 3), 1.0)


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.queries = root / "queries.jsonl"
        rows = [query("c1", 6, "medium"), query("c2", 6, "hard"), query("c3", 7, "hard"), query("c4", 7, "medium")]
        self.queries.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.shard = root / "shard.jsonl"
        self.shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.dirs = []
        # first pass: c1 solved, c2 infrastructure failure, c3 unsolved, c4 never finished
        self.dirs.append(self.make_dir(root / "x" / "s1", "x", "2026-10-16T00:00:00",
                                       [result("c1", solved=True), result("c2", infra=True),
                                        result("c3", accuracy=0.5, submitted=False, turns=100)]))
        # rerun of the failure: c2 now valid and solved
        self.dirs.append(self.make_dir(root / "x" / "s1-rerun", "x", "2026-10-16T05:00:00",
                                       [result("c2", solved=True)]))
        # a second run on the same puzzles: solves only c1
        self.dirs.append(self.make_dir(root / "y" / "s1", "y", "2026-10-16T01:00:00",
                                       [result("c1", solved=True), result("c2"), result("c3"), result("c4")]))
        self.out = root / "summary"

    def tearDown(self):
        self.tmp.cleanup()

    def make_dir(self, path, run, started, results):
        (path / "attempts").mkdir(parents=True)
        manifest = {"run_name": run, "input": str(self.shard), "started_at": started}
        (path / "manifest.json").write_text(json.dumps(manifest))
        for r in results:
            (path / "attempts" / f"{r['case_id']}.json").write_text(json.dumps({"result": r, "events": []}))
        (path / "attempts" / "summary.json").write_text("{}")
        (path / "attempts" / "c1.partial.json").write_text("{}")
        return str(path)

    def test_merge_prefers_valid_rerun_and_lists_missing(self):
        runs = summarize.merge_runs([summarize.load_shard(d) for d in self.dirs])
        x = runs["x"]
        self.assertFalse(summarize.is_infra(x["cases"]["c2"]))
        self.assertEqual(summarize.rerun_uids(x), ["c4"])
        overall = summarize.metrics(list(x["cases"].values()))
        self.assertEqual((overall["solved"], overall["valid"]), (2, 3))
        self.assertAlmostEqual(overall["placement_accuracy"], (1.0 + 1.0 + 0.5) / 3)
        self.assertEqual(overall["submitted"], 2)

    @unittest.skipIf(os.geteuid() == 0, "root can read every path")
    def test_an_input_path_that_cannot_be_read_counts_as_absent(self):
        root = Path(self.tmp.name)
        locked = root / "other-machine"
        locked.mkdir()
        directory = Path(self.make_dir(root / "w" / "s1", "w", "2026-10-16T06:00:00", [result("c1", solved=True)]))
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["input"] = str(locked / "shard.jsonl")
        (directory / "manifest.json").write_text(json.dumps(manifest))
        locked.chmod(0)
        try:
            shard = summarize.load_shard(directory)
        finally:
            locked.chmod(0o700)
        self.assertEqual((shard["planned"], list(shard["results"])), ([], ["c1"]))

    def test_replicates_report_mean_and_pass_at_k(self):
        root = Path(self.tmp.name)
        dirs = [
            self.make_dir(root / "z-r1" / "s", "z.lab.large-r1", "2026-10-16T02:00:00",
                          [result("c1", solved=True), result("c2")]),
            self.make_dir(root / "z-r2" / "s", "z.lab.large-r2", "2026-10-16T03:00:00",
                          [result("c1"), result("c2")]),
        ]
        runs = summarize.merge_runs([summarize.load_shard(d) for d in dirs])
        groups = summarize.replicate_groups(runs)
        self.assertEqual(list(groups), ["z.lab.large"])
        summarize.write_replicates(self.out.with_suffix(".md"), groups, summarize.load_queries(self.queries))
        text = self.out.with_suffix(".md").read_text()
        self.assertIn("| z.lab.large | 2 | 2 | 25.0 | 50.0 | r1: 1/2, r2: 0/2 |", text)
        self.assertIn("| z.lab.large | c1 | 6x6 | 1/2 |", text)

    def test_main_writes_reports(self):
        summarize.main(self.dirs + ["--queries", str(self.queries), "--out", str(self.out), "--sizes", "6x6,7x7"])
        for name in ("summary.csv", "summary.md", "table.tex", "paired.md"):
            self.assertTrue((self.out / name).exists(), name)
        table = (self.out / "table.tex").read_text()
        self.assertIn(r"$6\times6$", table)
        self.assertIn("x &", table)
        rerun = (self.out / "reruns" / "x.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(l)["query"]["prompt_uid"] for l in rerun], ["c4"])
        self.assertFalse((self.out / "reruns" / "y.jsonl").exists())
        paired = (self.out / "paired.md").read_text()
        self.assertIn("| x | y | 3 | 1 | 0 |", paired)


if __name__ == "__main__":
    unittest.main()
