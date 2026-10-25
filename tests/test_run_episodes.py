import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import run_episodes  # noqa: E402
import summarize  # noqa: E402

FAKE_BENCH = textwrap.dedent(
    """
    import argparse, asyncio, json
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--input")
    p.add_argument("--out")
    p.add_argument("--parallel", type=int)
    p.add_argument("--endpoint")
    p.add_argument("--request-timeout", type=int, default=600)

    async def main(args):
        row = json.loads(Path(args.input).read_text().splitlines()[0])
        query = row.get("query", row)
        uid, out = query["prompt_uid"], Path(args.out)
        partial = {"events": [{"turn": 0}, {"turn": 1}], "generated_tokens": 1234}
        (out / f"{uid}.partial.json").write_text(json.dumps(partial))
        if query.get("crash"):
            raise RuntimeError("model server unreachable")
        if query.get("harness_error"):  # the harness caught a request error and wrote its own record
            result = {"case_id": uid, "reward": None, "training_reward": None, "turns": 2,
                      "termination": "request_or_environment_failure", "generated_tokens": 500,
                      "seconds": 0.0, "submit_turn": None, "score": None}
            events = [{"turn": 0}, {"error": query["harness_error"], "phase": "rollout"}]
            (out / f"{uid}.json").write_text(json.dumps({"result": result, "events": events}))
            return
        await asyncio.sleep(query.get("delay", 0))
        result = {"case_id": uid, "reward": 1.0, "termination": "terminal", "turns": 3,
                  "generated_tokens": 999, "seconds": 0.0, "submit_turn": 3,
                  "score": {"solved": True, "placement_accuracy": 1.0},
                  "request_timeout_seen": args.request_timeout}
        (out / f"{uid}.json").write_text(json.dumps({"result": result, "events": []}))
    """
)


def row(uid, **extra):
    query = {"prompt_uid": uid, "murdoku_case": {"scene": {"W": 6, "H": 6}, "target_band": "medium"}}
    query.update(extra)
    return {"query": query, "rollout": None}


class RunEpisodesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "fakebench.py").write_text(FAKE_BENCH)
        sys.path.insert(0, str(self.root))
        sys.modules.pop("fakebench", None)
        self.input = self.root / "shard.jsonl"
        rows = [row("fast"), row("slow", delay=5), row("crash", crash=True)]
        self.input.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.out = self.root / "run" / "attempts"

    def tearDown(self):
        sys.path.remove(str(self.root))
        self.tmp.cleanup()

    def run_wrapper(self, *extra):
        run_episodes.main(["--input", str(self.input), "--out", str(self.out), "--parallel", "2",
                           "--episode-timeout", "0.5", "--bench-module", "fakebench", *extra,
                           "--", "--endpoint", "unused", "--request-timeout", "600"])

    def result(self, uid):
        return json.loads((self.out / uid / f"{uid}.json").read_text())["result"]

    def test_timeouts_failures_and_finished_episodes(self):
        self.run_wrapper()
        fast, slow, crash = self.result("fast"), self.result("slow"), self.result("crash")
        self.assertEqual(fast["termination"], "terminal")
        self.assertEqual(fast["request_timeout_seen"], 1)  # never longer than the episode limit
        self.assertEqual(slow["termination"], "episode_timeout")
        self.assertEqual((slow["reward"], slow["turns"], slow["generated_tokens"]), (0.0, 2, 1234))
        self.assertEqual(crash["termination"], "request_or_environment_failure")
        self.assertIsNone(crash["reward"])
        episodes = json.loads((self.out / "episodes.json").read_text())
        self.assertEqual((episodes["finished"], episodes["episode_timeout"], episodes["error"]), (1, 1, 1))

    def test_summarizer_reads_the_per_puzzle_layout(self):
        self.run_wrapper()
        (self.out.parent / "manifest.json").write_text(json.dumps({"run_name": "fake", "input": str(self.input)}))
        shard = summarize.load_shard(self.out.parent)
        self.assertEqual(sorted(shard["results"]), ["crash", "fast", "slow"])
        overall = summarize.metrics(list(shard["results"].values()))
        self.assertEqual((overall["solved"], overall["valid"]), (1, 2))  # the timeout counts, the crash does not
        self.assertEqual(overall["terminations"], {"terminal": 1, "episode_timeout": 1})

    def test_request_errors_recorded_by_the_harness_stay_infrastructure_failures(self):
        self.input.write_text(json.dumps(row("broken", harness_error="HTTP Error 500: Internal Server Error")) + "\n")
        self.run_wrapper()
        broken = self.result("broken")
        self.assertEqual(broken["termination"], "request_or_environment_failure")
        self.assertTrue(summarize.is_infra(broken))
        episodes = json.loads((self.out / "episodes.json").read_text())
        self.assertEqual(episodes["finished"], 1)  # the harness returned normally

    def test_rejects_reserved_flags_and_reused_output(self):
        with self.assertRaises(SystemExit):
            run_episodes.main(["--input", str(self.input), "--out", str(self.out), "--bench-module", "fakebench",
                               "--", "--parallel", "4"])
        self.run_wrapper()
        with self.assertRaises(SystemExit):
            self.run_wrapper()


if __name__ == "__main__":
    unittest.main()
