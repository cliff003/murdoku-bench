import json
import os
import sys
import tempfile
import textwrap
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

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

    def test_refusals_become_model_failures_other_request_errors_stay(self):
        self.assertEqual(run_episodes.anthropic_filter.REFUSAL_PREFIX, "Claude declined the request")
        rows = [row("declined", harness_error="Claude declined the request: {\"category\": \"cyber\"}"),
                row("broken", harness_error="HTTP Error 500: Internal Server Error")]
        self.input.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.run_wrapper()
        declined, broken = self.result("declined"), self.result("broken")
        self.assertEqual((declined["termination"], declined["reward"], declined["score"]), ("refusal", 0.0, None))
        self.assertEqual((declined["turns"], declined["generated_tokens"]), (2, 500))  # the harness's fields stay
        self.assertEqual(broken["termination"], "request_or_environment_failure")
        self.assertFalse(summarize.is_infra(declined))
        self.assertTrue(summarize.is_infra(broken))
        episodes = json.loads((self.out / "episodes.json").read_text())
        self.assertEqual((episodes["refusal"], episodes["finished"]), (1, 1))

    def test_rejects_reserved_flags_and_reused_output(self):
        with self.assertRaises(SystemExit):
            run_episodes.main(["--input", str(self.input), "--out", str(self.out), "--bench-module", "fakebench",
                               "--", "--parallel", "4"])
        self.run_wrapper()
        with self.assertRaises(SystemExit):
            self.run_wrapper()


# A stand-in for murdoku_lab.environment.tools: run_python as Agent Horizon's tool behaves when the model's code
# makes the isolated process exit, and a bench whose episode makes one such call.
FAKE_TOOLS = textwrap.dedent(
    """
    async def run_python(code=None, timeout=30, workspace=None, path=None):
        if code == "exit":
            raise RuntimeError("isolated Python tool exited: Killed")
        if code == "other":
            raise RuntimeError("something else")
        return {"output": "ok", "done": False}
    """
)
TOOL_BENCH = textwrap.dedent(
    """
    import argparse, json
    from pathlib import Path
    import murdoku_lab.environment.tools as tools

    p = argparse.ArgumentParser()
    p.add_argument("--input")
    p.add_argument("--out")
    p.add_argument("--parallel", type=int)
    p.add_argument("--request-timeout", type=int, default=600)

    async def main(args):
        query = json.loads(Path(args.input).read_text().splitlines()[0])["query"]
        uid, out = query["prompt_uid"], Path(args.out)
        observation = await tools.run_python(code=query["code"])
        result = {"case_id": uid, "reward": 0.0, "termination": "turn_limit", "turns": 1, "generated_tokens": 1,
                  "seconds": 0.0, "submit_turn": None, "score": None}
        (out / f"{uid}.json").write_text(json.dumps({"result": result, "events": [{"observation": observation}]}))
    """
)


class ToolExitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        package = self.root / "murdoku_lab" / "environment"
        package.mkdir(parents=True)
        (self.root / "murdoku_lab" / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "tools.py").write_text(FAKE_TOOLS)
        (self.root / "toolbench.py").write_text(TOOL_BENCH)
        self.saved = {name: module for name, module in sys.modules.items() if name.startswith("murdoku_lab")}
        for name in list(self.saved) + ["toolbench"]:
            sys.modules.pop(name, None)
        sys.path.insert(0, str(self.root))
        run_episodes.TOOL_EXITS.clear()

    def tearDown(self):
        sys.path.remove(str(self.root))
        for name in [n for n in sys.modules if n.startswith("murdoku_lab") or n == "toolbench"]:
            sys.modules.pop(name)
        sys.modules.update(self.saved)
        self.tmp.cleanup()

    def episodes(self, *extra):
        rows = [{"query": {"prompt_uid": "a", "code": "exit"}}, {"query": {"prompt_uid": "b", "code": "fine"}}]
        shard = self.root / "shard.jsonl"
        shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out = self.root / "run" / "attempts"
        run_episodes.main(["--input", str(shard), "--out", str(out), "--parallel", "2", "--bench-module", "toolbench",
                           *extra, "--"])
        return out

    def test_an_exit_becomes_the_tools_result(self):
        import murdoku_lab.environment.tools as tools

        run_episodes.tool_exit_as_observation()
        run_episodes.tool_exit_as_observation()  # idempotent: the original stays the one wrapped
        self.assertEqual(asyncio_run(tools.run_python(code="exit")),
                         {"error": "isolated Python tool exited: Killed", "output": "", "done": False})
        self.assertEqual(asyncio_run(tools.run_python(code="fine"))["output"], "ok")
        with self.assertRaises(RuntimeError):
            asyncio_run(tools.run_python(code="other"))

    def test_with_the_option_the_episode_goes_on_and_exits_are_counted(self):
        out = self.episodes("--tool-exit", "observation")
        record = json.loads((out / "a" / "a.json").read_text())
        self.assertEqual(record["result"]["termination"], "turn_limit")
        self.assertTrue(record["events"][0]["observation"]["error"].startswith("isolated Python tool exited"))
        episodes = json.loads((out / "episodes.json").read_text())
        self.assertEqual((episodes["tool_exit"], episodes["tool_exits"], episodes["error"]), ("observation", {"a": 1}, 0))

    def test_without_it_an_exit_is_an_infrastructure_failure(self):
        out = self.episodes()
        record = json.loads((out / "a" / "a.json").read_text())
        self.assertEqual(record["result"]["termination"], "request_or_environment_failure")
        episodes = json.loads((out / "episodes.json").read_text())
        self.assertNotIn("tool_exit", episodes)
        self.assertEqual(episodes["error"], 1)


# A bench module that wraps urlopen when imported and sends one model request, as vision_bench's request log does.
WRAPPING_BENCH = textwrap.dedent(
    """
    import argparse, json, urllib.request
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--input")
    p.add_argument("--out")
    p.add_argument("--parallel", type=int)
    p.add_argument("--endpoint")
    p.add_argument("--request-timeout", type=int, default=600)

    inner = urllib.request.urlopen
    seen = []

    def wrapper(request, *args, **kwargs):
        reply = inner(request, *args, **kwargs)
        seen.append({"status": reply.getcode(), "sent": json.loads(request.data)})
        return reply

    urllib.request.urlopen = wrapper

    async def main(args):
        uid = json.loads(Path(args.input).read_text().splitlines()[0])["query"]["prompt_uid"]
        request = urllib.request.Request("http://model-api.invalid/v1/chat/completions", data=b'{"model": "m"}')
        with urllib.request.urlopen(request) as reply:
            answer = json.load(reply)
        result = {"case_id": uid, "reward": 1.0, "termination": "terminal", "turns": 1, "generated_tokens": 1,
                  "seconds": 0.0, "submit_turn": 1, "score": {"solved": True}, "seen": seen, "answer": answer}
        (Path(args.out) / f"{uid}.json").write_text(json.dumps({"result": result, "events": []}))
    """
)


class FilterOrderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "wrappingbench.py").write_text(WRAPPING_BENCH)
        sys.path.insert(0, str(self.root))
        sys.modules.pop("wrappingbench", None)
        self.original = urllib.request.urlopen

    def tearDown(self):
        urllib.request.urlopen = self.original
        sys.path.remove(str(self.root))
        sys.modules.pop("wrappingbench", None)
        self.tmp.cleanup()

    def result(self, **answering):
        def rewrite(path, body):
            """A scripted filter."""
            return dict(body, rewritten=True)

        shard = self.root / "shard.jsonl"
        shard.write_text(json.dumps(row("a")) + "\n")
        out = self.root / "run" / "attempts"
        filters = run_episodes.request_filters
        with mock.patch.dict(filters.FILTERS, {"scripted": rewrite}), mock.patch.dict(filters.ANSWERING, answering), \
                mock.patch.dict(os.environ, {"REQUEST_FILTER": "scripted"}):
            run_episodes.main(["--input", str(shard), "--out", str(out), "--parallel", "1",
                               "--bench-module", "wrappingbench", "--", "--endpoint", "unused"])
        return json.loads((out / "a" / "a.json").read_text())["result"]

    def test_the_bench_modules_wrapper_sees_an_answering_filters_replies(self):
        urllib.request.urlopen = mock.Mock(side_effect=AssertionError("the server must not be contacted"))
        result = self.result(scripted=lambda path, body, timeout=None: {"answered": path})
        self.assertEqual(result["seen"], [{"status": 200, "sent": {"model": "m"}}])
        self.assertEqual(result["answer"], {"answered": "/v1/chat/completions"})

    def test_a_rewriting_filter_stays_outside_the_bench_modules_wrapper(self):
        urllib.request.urlopen = lambda request, *args, **kwargs: run_episodes.request_filters.AnsweredReply(b'{"from": "server"}')
        result = self.result()
        self.assertEqual(result["seen"], [{"status": 200, "sent": {"model": "m", "rewritten": True}}])
        self.assertEqual(result["answer"], {"from": "server"})


def asyncio_run(coroutine):
    import asyncio

    return asyncio.run(coroutine)


if __name__ == "__main__":
    unittest.main()
