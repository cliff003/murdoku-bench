"""analysis/build_bench_tables.py counts each planned puzzle once, and analysis/render_bench.py prints from counts."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
import bench_study as study  # noqa: E402
import build_bench_tables as build  # noqa: E402
import render_bench as render  # noqa: E402

INFRA = "request_or_environment_failure"
RUN, PARTIAL_RUN = "qwen3.5-4b-think", "muse-glimmer-30b-think"
PARTIAL = {(PARTIAL_RUN, "v2test-vision-fluent"): ([f"part/shard-{i:02d}-of-24.jsonl" for i in range(1, 6)],
                                                   "the first 5 of 24 stratified shards")}


def query(uid, side):
    return {"query": {"prompt_uid": uid, "murdoku_case": {"variant": "classic", "scene": {"W": side, "H": side},
                                                          "target_band": "easy"}}}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def shard(runs, folder, name, started, results, finished="2026-01-01T02:00:00Z"):
    """A shard folder; results maps a puzzle id to (solved, termination)."""
    directory = runs / folder / name
    (directory / "attempts").mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps({
        "run_name": folder, "started_at": started, "gpu": "Example GPU 80GB, 80000 MiB, 1.0", "slurm_job_id": "1"}))
    if finished:
        (directory / "done.json").write_text(json.dumps({"exit_status": 0, "finished_at": finished}))
    for uid, (solved, termination) in results.items():
        infra = termination == INFRA
        result = {"case_id": uid, "reward": None if infra else float(solved), "termination": termination, "turns": 5,
                  "valid_calls": 4, "errors": 0, "generated_tokens": 100, "seconds": 12.34,
                  "submit_turn": 5 if termination == "terminal" else None,
                  "score": {"solved": bool(solved), "answer_parsed": "A" if termination == "terminal" else None,
                            "answer_correct": bool(solved), "placement_accuracy": 1.0 if solved else 0.5}}
        (directory / "attempts" / uid).mkdir()
        (directory / "attempts" / uid / f"{uid}.json").write_text(json.dumps({"result": result, "events": []}))


def read(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.partial = mock.patch.dict(study.PARTIAL, PARTIAL)  # the study itself has no partial run
        cls.partial.start()
        root = Path(cls.tmp.name)
        data, runs, cls.out = root / "data", root / "runs", root / "out"
        uids = [f"u{i}" for i in range(6)]
        for name, spec in study.SETS.items():
            suffix = "-vision" if spec[0] == "screenshot" else ""
            write_rows(data / spec[2], [query(uid + suffix, 6 + i % 2) for i, uid in enumerate(uids)])
        write_rows(data / study.LITE, [query(uid, 6) for uid in uids[:3]])
        for i, name in enumerate(PARTIAL[(PARTIAL_RUN, "v2test-vision-fluent")][0]):
            write_rows(data / name, [query(f"u{i}-vision", 6)] if i < 2 else [])

        main = study.run_folder(RUN, "v2test")
        shard(runs, main, "shard-01-of-02-1", "2026-01-01T00:00:00+00:00",
              {"u0": (1, "terminal"), "u1": (0, INFRA), "u2": (0, INFRA), "u3": (0, "turn_limit")})
        shard(runs, main, "shard-02-of-02-2", "2026-01-01T00:10:00+00:00", {"u4": (0, "terminal")}, finished=None)
        shard(runs, main, "rerun-3", "2026-01-01T03:00:00+00:00", {"u1": (1, "terminal"), "u2": (0, INFRA)},
              finished="2026-01-01T04:00:00Z")
        shard(runs, study.run_folder(PARTIAL_RUN, "v2test-vision-fluent"), "shard-01-of-24-9",
              "2026-01-01T00:00:00+00:00", {"u1-vision": (1, "terminal")})
        with contextlib.redirect_stdout(io.StringIO()):
            build.main(["--runs-dir", str(runs), "--data-dir", str(data), "--out-dir", str(cls.out),
                        "--jobs-csv", str(root / "jobs.csv"), "--workers", "1"])
        cls.episodes = {(e["run"], e["prompt_uid"]): e for e in read(cls.out / "episodes.csv")}
        cls.runs = {(r["run"], r["set"]): r for r in read(cls.out / "runs.csv")}
        cls.jobs = read(root / "jobs.csv")

    @classmethod
    def tearDownClass(cls):
        cls.partial.stop()
        cls.tmp.cleanup()

    def test_every_planned_puzzle_counts_once(self):
        row = self.runs[(RUN, "v2test")]
        self.assertEqual((row["planned"], row["solved"], row["no_result"]), ("6", "2", "2"))
        self.assertEqual(row["solve_rate"], "0.3333")
        self.assertEqual(len([key for key in self.episodes if key[0] == RUN]), 6)

    def test_a_rerun_replaces_an_infrastructure_failure(self):
        row = self.episodes[(RUN, "u1")]
        self.assertEqual((row["outcome"], row["attempts"], row["valid_attempts"], row["counted_attempt"]),
                         ("solved", "2", "1", "2"))
        self.assertEqual(self.runs[(RUN, "v2test")]["counted_from_rerun"], "1")

    def test_no_valid_attempt_counts_as_unsolved(self):
        failed, missing = self.episodes[(RUN, "u2")], self.episodes[(RUN, "u5")]
        self.assertEqual((failed["outcome"], failed["solved"], failed["termination"]), ("no_result", "0", INFRA))
        self.assertEqual((missing["outcome"], missing["solved"], missing["termination"], missing["attempts"]),
                         ("no_result", "0", "missing", "0"))
        self.assertEqual(failed["turns"], "")

    def test_outcomes_and_puzzle_columns(self):
        self.assertEqual(self.episodes[(RUN, "u3")]["outcome"], "no_submission")
        self.assertEqual(self.episodes[(RUN, "u4")]["outcome"], "wrong")
        self.assertEqual([self.episodes[(RUN, u)]["lite"] for u in ("u2", "u3")], ["1", "0"])
        self.assertEqual(self.episodes[(RUN, "u1")]["size"], "7x7")

    def test_a_partial_run_counts_only_its_planned_puzzles(self):
        row = self.runs[(PARTIAL_RUN, "v2test-vision-fluent")]
        self.assertEqual((row["set_size"], row["planned"], row["solved"], row["no_result"]), ("6", "2", "1", "1"))
        episode = self.episodes[(PARTIAL_RUN, "u1-vision")]
        self.assertEqual((episode["puzzle"], episode["view"], episode["track"]), ("u1", "fluent", "screenshot"))

    def test_job_hours_and_the_jobs_file(self):
        row = self.runs[(RUN, "v2test")]
        self.assertEqual((row["shards"], row["job_hours"], row["shards_without_end"]), ("3", "3.0", "1"))
        self.assertEqual(row["gpu"], "Example GPU 80GB")
        self.assertEqual(len(self.jobs), 4)

    def test_gpu_models_skip_a_failed_query(self):
        self.assertEqual(build.gpu_models("Example GPU, 97871 MiB, 1.0\nunknown"), ["Example GPU"])
        self.assertEqual(build.gpu_models(["A, 1 MiB, 1.0", "A, 1 MiB, 1.0"]), ["A", "A"])
        self.assertEqual(build.gpu_models("unknown"), [])
        self.assertEqual(build.gpu_models(None), [])

    def test_build_info(self):
        info = json.loads((self.out / "build_info.json").read_text())
        self.assertEqual(info["counting_rule"], study.RULE)
        self.assertEqual(info["consistency"]["several_valid_attempts"], 0)
        self.assertEqual((info["runs"], info["episodes"]), (2, 8))

    def test_render_writes_the_tables_between_the_markers(self):
        readme = Path(self.tmp.name) / "README.md"
        readme.write_text(f"before\n{render.START}\nold\n{render.END}\nafter\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            render.main(["--results-dir", str(self.out), "--readme", str(readme)])
        text = readme.read_text(encoding="utf-8")
        self.assertTrue(text.startswith(f"before\n{render.START}\nText:\n"))
        self.assertTrue(text.endswith(f"\n{render.END}\nafter\n"))
        self.assertIn("| Qwen3.5-4B | 4.7B | 2/6 (33.3% [9.7, 70.0]) |", text)
        self.assertIn("| Muse-Glimmer-30B | 1/2 (50.0% [9.5, 90.5])† |", text)
        self.assertIn("† 2 of the 6 puzzles: the first 5 of 24 stratified shards", text)
        self.assertNotIn("old", text)
        self.assertIn("## Main test: solved by board size", (self.out / "RESULTS.md").read_text(encoding="utf-8"))


class RenderTest(unittest.TestCase):
    def test_cell_comes_from_counts(self):
        self.assertEqual(render.cell({"solved": "987", "planned": "1000"}), "987/1000 (98.7% [97.8, 99.2])")
        self.assertEqual(render.cell({"solved": "0", "planned": "60"}), "0/60 (0.0% [0.0, 6.0])")
        self.assertEqual(render.cell(None), "—")

    def test_rows_follow_the_main_test(self):
        by = {("qwen3.5-4b-think", "v2test"): {"solved": "41"}, ("qwen3.8-27b-think", "v2test"): {"solved": "987"},
              ("muse-glimmer-30b-think", "v2test"): {"solved": "987"},
              ("s4b-qwen-sft-think", "v2test"): {"solved": "753"}}
        self.assertEqual(render.models_in(by, ("open",), ["v2test"]),
                         ["qwen3.8-27b-think", "muse-glimmer-30b-think", "qwen3.5-4b-think"])

    def test_the_readme_needs_its_markers(self):
        with self.assertRaises(SystemExit):
            render.replace_block("no markers here", "block")


if __name__ == "__main__":
    unittest.main()
