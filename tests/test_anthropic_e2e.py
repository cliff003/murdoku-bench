"""End-to-end test of the Claude path with a scripted model instead of the Anthropic API (no cost).

Runs run_episodes.py with the real harness (murdoku_lab.evaluation.tools), environment, tools and
grader on three text puzzles, under the native profile's flags, with REQUEST_FILTER=anthropic.
anthropic_filter.py is given a fake client whose model answers by script:

  turn 0   a signed thinking block and two calls: murdoku board, memory list
  turn 1   the correct submission (built from the case's solution), or, for the third puzzle,
           a refusal (stop_reason "refusal", category cyber)

and checks these claims: the two answered puzzles are graded solved; the
declined one becomes a model failure (termination "refusal", reward 0), not a request failure;
turn 1 replays turn 0's blocks exactly, with both tool results in one user message; every request
in requests.jsonl is conserved and only appends; cost.jsonl has one line per request.

Opt-in, like test_vision_e2e.py: it runs only with KIT_TEST_E2E=1 under a Python that imports
murdoku_lab and anthropic (the lab venv), and otherwise skips. Environment:

  KIT_TEST_E2E=1        required
  MURDOKU_LAB           the Murdoku Lab checkout (default: the current directory)
  KIT_TEST_TEXT_ROWS    text query rows with "murderer" answers (required); the first three are used
  KIT_TEST_VISION_ROWS, KIT_TEST_ASSET_ROOT
                        screenshot rows with "murderer" answers and their asset root: the first two also run
                        through vision_bench (they need KIT_NODE and KIT_RASTER_ROOT too); no paid request
                        may leave the preflight, and both request logs and the frames must be written
  ANTHROPIC_SDK_PATH    a site-packages directory with the SDK, if the harness environment lacks it
Run from anywhere with the lab environment's Python: python -m unittest discover -s tests -p test_anthropic_e2e.py
"""

import base64
import copy
import importlib.util
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT.parent / "vision"))
if os.environ.get("ANTHROPIC_SDK_PATH"):  # the SDK may live outside the harness environment
    sys.path.append(os.environ["ANTHROPIC_SDK_PATH"])

REASON = None
if os.environ.get("KIT_TEST_E2E") != "1":
    REASON = "set KIT_TEST_E2E=1 to run the Claude end-to-end test"
elif not (importlib.util.find_spec("murdoku_lab") and importlib.util.find_spec("anthropic")):
    REASON = "needs a Python that imports murdoku_lab and anthropic (the lab venv)"


VISION_REASON = REASON
if not REASON and not (os.environ.get("KIT_TEST_VISION_ROWS") and os.environ.get("KIT_TEST_ASSET_ROOT")):
    VISION_REASON = "set KIT_TEST_VISION_ROWS and KIT_TEST_ASSET_ROOT to run the screenshot end-to-end test"


def cell_label(index, width):
    return f"{chr(ord('a') + index % width)}{index // width + 1}"


def submission(case):
    width = case["scene"]["W"]
    return {"action": "submit", "murderer": case["answer_key"],
            "placements": {person: cell_label(index, width) for person, index in case["solution"].items()}}


class FakeStream:
    def __init__(self, message):
        self.message, self.request_id = message, "req_scripted"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeMessage:
    def __init__(self, data):
        self.data = data

    def to_dict(self, mode="python"):
        return json.loads(json.dumps(self.data))


class ScriptedModel:
    """Answers stream() by script, keyed by the puzzle text, and keeps every request it saw."""

    def __init__(self, plans):
        self.plans, self.requests, self.replies = plans, [], {}

    def count_tokens(self, **params):
        return types.SimpleNamespace(input_tokens=len(json.dumps(params)) // 4)

    def stream(self, **params):
        puzzle = params["messages"][0]["content"][0]["text"]
        submit, refuse = self.plans[puzzle]
        turn = sum(message["role"] == "assistant" for message in params["messages"])
        self.requests.append((puzzle, turn, copy.deepcopy(params)))
        n = len(self.requests)
        if turn == 0:
            content = [{"type": "thinking", "thinking": "Look at the board first.", "signature": f"sig-{n}"},
                       {"type": "tool_use", "id": f"toolu_{n}a", "name": "murdoku", "input": {"action": "board"}},
                       {"type": "tool_use", "id": f"toolu_{n}b", "name": "memory", "input": {"action": "list"}}]
            stop, details = "tool_use", None
        elif refuse:
            content, stop, details = [], "refusal", {"type": "refusal", "category": "cyber", "explanation": None}
        else:
            content = [{"type": "thinking", "thinking": "Submit the solution.", "signature": f"sig-{n}"},
                       {"type": "tool_use", "id": f"toolu_{n}c", "name": "murdoku", "input": submit}]
            stop, details = "tool_use", None
        self.replies[(puzzle, turn)] = content
        return FakeStream(FakeMessage({
            "id": f"msg_{n}", "type": "message", "role": "assistant", "model": params["model"], "content": content,
            "stop_reason": stop, "stop_details": details,
            "usage": {"input_tokens": 3, "cache_creation_input_tokens": 100 * n, "cache_read_input_tokens": 0,
                      "output_tokens": 50}}))


class ScreenshotModel(ScriptedModel):
    """Counts text by characters and images by Claude's rule: additive, as the API's count is."""

    def count_tokens(self, **params):
        import image_tokens

        total = len(json.dumps(params.get("system", ""))) + len(json.dumps(params.get("tools", [])))
        for message in params["messages"]:
            for block in message["content"]:
                if block["type"] == "text":
                    total += len(block["text"])
                elif block["type"] == "image":
                    total += image_tokens.claude_tokens(*struct.unpack(">II", base64.b64decode(block["source"]["data"])[16:24]))
                else:
                    total += len(json.dumps(block))
        return types.SimpleNamespace(input_tokens=total)


@unittest.skipIf(VISION_REASON, VISION_REASON or "")
class ClaudeScreenshotEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import anthropic
        import anthropic_filter
        import run_episodes

        cls.filter = anthropic_filter
        cls.lab = Path(os.environ.get("MURDOKU_LAB", os.getcwd())).resolve()
        source = Path(os.environ["KIT_TEST_VISION_ROWS"])
        lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()][:2]
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "rows.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        plans, cls.uids = {}, []
        for line in lines:
            query = json.loads(line)["query"]
            text = next(part["text"] for part in query["messages"][1]["content"] if part["type"] == "text")
            plans[text] = (submission(query["murdoku_case"]), False)
            cls.uids.append(query["prompt_uid"])
        cls.model = ScreenshotModel(plans)
        (root / "endpoint.json").write_text(json.dumps({"base_url": "http://model-api.invalid/v1",
                                                         "model": "claude-opus-5-5"}))
        anthropic_filter._state.clear()
        anthropic_filter._state.update(sdk=anthropic, client=types.SimpleNamespace(messages=cls.model),
                                       ledger=anthropic_filter.Ledger(root / "cost.jsonl", None),
                                       audit=anthropic_filter.JsonlLog(root / "requests.jsonl"))
        saved_env, saved_cwd = dict(os.environ), os.getcwd()
        saved_urlopen = __import__("urllib.request").request.urlopen
        os.environ.update(REQUEST_FILTER="anthropic", SERVE_MODE="api", OUT=str(root), INPUT=str(root / "rows.jsonl"),
                          MODEL="claude-opus-5-5", KIT_IMAGE_TOKENS_SOURCE="claude",
                          MURDOKU_TOOL_RUNTIME=str(cls.lab / ".tool-env"))
        os.chdir(cls.lab)
        try:
            run_episodes.main([
                "--input", str(root / "rows.jsonl"), "--out", str(root / "attempts"), "--parallel", "2",
                "--episode-timeout", "600", "--bench-module", "vision_bench", "--tool-exit", "observation", "--",
                "--endpoint", str(root / "endpoint.json"), "--seed", "42", "--temperature", "1.0", "--top-p", "0.95",
                "--top-k", "20", "--min-p", "0", "--presence-penalty", "0", "--repetition-penalty", "1",
                "--tokens", "81920", "--turns", "50", "--context", "131072", "--context-clear",
                "--clear-trigger", "49152", "--clear-target", "32768", "--generation-limit", "300000",
                "--request-timeout", "3600", "--workspace", "--python-timeout", "120",
                "--thinking", "--preserve-thinking", "--context-feedback",
                "--asset-root", os.environ["KIT_TEST_ASSET_ROOT"]])
        finally:
            os.chdir(saved_cwd)
            os.environ.clear()
            os.environ.update(saved_env)
            if "vision_bench" in sys.modules:
                sys.modules["vision_bench"].uninstall()
            __import__("urllib.request").request.urlopen = saved_urlopen
            anthropic_filter._state.clear()
        cls.root = root
        cls.attempts = root / "attempts"
        cls.results = {uid: json.loads((cls.attempts / uid / f"{uid}.json").read_text())["result"] for uid in cls.uids}
        cls.audit = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def jsonl(self, uid, suffix):
        return [json.loads(line) for line in (self.attempts / uid / f"{uid}{suffix}").read_text().splitlines()]

    def test_the_preflight_only_counts_tokens(self):
        report = json.loads((self.attempts / "vision_preflight.json").read_text())
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual((report["chat_requests"], report["expected_source"]), (False, "claude"))
        self.assertEqual([row["images"] for row in report["rows"]], [0, 1, 2, 4])
        self.assertTrue(all(row["prompt_tokens"] is None for row in report["rows"]))
        self.assertEqual(len(self.model.requests), 2 * len(self.uids))  # two turns per puzzle, nothing else was paid for

    def test_answered_puzzles_are_graded_solved(self):
        for uid in self.uids:
            self.assertEqual(self.results[uid]["termination"], "terminal")
            self.assertTrue(self.results[uid]["score"]["solved"])

    def test_the_request_log_and_the_frames_are_written(self):
        for uid in self.uids:
            kinds = [entry["kind"] for entry in self.jsonl(uid, ".tokenize.jsonl")]
            self.assertEqual(kinds.count("chat"), 2)
            self.assertGreaterEqual(kinds.count("tokenize"), 2)
            audits = [entry for entry in self.jsonl(uid, ".tokenize.jsonl") if entry["kind"] == "tokenize_audit"]
            self.assertTrue(audits)
            for entry in audits:
                self.assertEqual(entry["image_tokens_measured"], entry["image_tokens_predicted"], entry)
            chats = [entry for entry in self.jsonl(uid, ".tokenize.jsonl") if entry["kind"] == "chat"]
            self.assertTrue(all(entry["status"] == 200 and entry["finish_reason"] for entry in chats), chats)
            self.assertTrue(self.jsonl(uid, ".frames.jsonl"))

    def test_the_frame_reaches_the_model_after_the_tool_results(self):
        for puzzle, turn, params in self.model.requests:
            if turn == 1:
                kinds = [block["type"] for block in params["messages"][2]["content"]]
                self.assertEqual(kinds[:2], ["tool_result", "tool_result"])
                self.assertIn("image", kinds[2:])

    def test_audit_log_is_conserved_with_the_images(self):
        report = self.filter.check_audit(self.audit)
        self.assertEqual((report["not_conserved"], report["other_edits"], report["cleared"]), (0, 0, 0))


@unittest.skipIf(REASON, REASON or "")
class ClaudeEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import anthropic
        import anthropic_filter
        import run_episodes

        cls.filter = anthropic_filter
        cls.lab = Path(os.environ.get("MURDOKU_LAB", os.getcwd())).resolve()
        source = Path(os.environ["KIT_TEST_TEXT_ROWS"])
        lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()][:3]
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "rows.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        plans, cls.uids = {}, []
        for index, line in enumerate(lines):
            query = json.loads(line)["query"]
            first_user = next(m for m in query["messages"] if m["role"] == "user")["content"]
            plans[first_user] = (submission(query["murdoku_case"]), index == 2)
            cls.uids.append(query["prompt_uid"])
        cls.model = ScriptedModel(plans)
        (root / "endpoint.json").write_text(json.dumps({"base_url": "http://model-api.invalid/v1",
                                                         "model": "claude-opus-5-5"}))
        anthropic_filter._state.clear()
        anthropic_filter._state.update(sdk=anthropic, client=types.SimpleNamespace(messages=cls.model),
                                       ledger=anthropic_filter.Ledger(root / "cost.jsonl", None),
                                       audit=anthropic_filter.JsonlLog(root / "requests.jsonl"))
        saved_env, saved_cwd = dict(os.environ), os.getcwd()
        saved_urlopen = __import__("urllib.request").request.urlopen
        os.environ.update(REQUEST_FILTER="anthropic", OUT=str(root),
                          MURDOKU_TOOL_RUNTIME=str(cls.lab / ".tool-env"))
        os.chdir(cls.lab)
        try:
            run_episodes.main([
                "--input", str(root / "rows.jsonl"), "--out", str(root / "attempts"), "--parallel", "3",
                "--episode-timeout", "600", "--tool-exit", "observation", "--",
                "--endpoint", str(root / "endpoint.json"), "--seed", "42", "--temperature", "1.0", "--top-p", "0.95",
                "--top-k", "20", "--min-p", "0", "--presence-penalty", "1.5", "--repetition-penalty", "1",
                "--tokens", "81920", "--turns", "50", "--context", "131072", "--context-clear",
                "--clear-trigger", "49152", "--clear-target", "32768", "--generation-limit", "300000",
                "--request-timeout", "3600", "--workspace", "--python-timeout", "120",
                "--thinking", "--preserve-thinking", "--context-feedback"])
        finally:
            os.chdir(saved_cwd)
            os.environ.clear()
            os.environ.update(saved_env)
            __import__("urllib.request").request.urlopen = saved_urlopen
            anthropic_filter._state.clear()
        cls.root = root
        cls.results = {uid: json.loads((root / "attempts" / uid / f"{uid}.json").read_text())["result"]
                       for uid in cls.uids}
        cls.audit = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
        cls.ledger = [json.loads(line) for line in (root / "cost.jsonl").read_text().splitlines()]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_answered_puzzles_are_graded_solved(self):
        for uid in self.uids[:2]:
            result = self.results[uid]
            self.assertEqual((result["termination"], result["turns"], result["reward"]), ("terminal", 2, 1.0))
            self.assertTrue(result["score"]["solved"])
            self.assertEqual(result["generated_tokens"], 100)  # 50 output tokens per turn, from usage
            self.assertEqual((result["errors"], result["valid_calls"]), (0, 3))

    def test_declined_puzzle_is_a_model_failure(self):
        import summarize

        result = self.results[self.uids[2]]
        self.assertEqual((result["termination"], result["reward"], result["score"]), ("refusal", 0.0, None))
        self.assertFalse(summarize.is_infra(result))
        episodes = json.loads((self.root / "attempts" / "episodes.json").read_text())
        self.assertEqual((episodes["refusal"], episodes["finished"], episodes["error"]), (1, 2, 0))
        declined = [line for line in self.ledger if line["stop_reason"] == "refusal"]
        self.assertEqual(declined[0]["stop_details"]["category"], "cyber")

    def test_second_turn_replays_the_first_exactly(self):
        for puzzle, turn, params in self.model.requests:
            if turn != 1:
                continue
            self.assertEqual(params["messages"][1], {"role": "assistant", "content": self.model.replies[(puzzle, 0)]})
            results = params["messages"][2]["content"]
            self.assertEqual([block["type"] for block in results], ["tool_result", "tool_result"])
            self.assertEqual([block["tool_use_id"] for block in results],
                             [block["id"] for block in self.model.replies[(puzzle, 0)][1:]])
            self.assertNotIn("temperature", params)
            self.assertEqual(params["output_config"], {"effort": "high"})

    def test_audit_log_is_conserved_and_append_only(self):
        self.assertEqual(len(self.audit), len(self.model.requests))
        self.assertEqual(len(self.ledger), len(self.model.requests))
        report = self.filter.check_audit(self.audit)
        self.assertEqual((report["not_conserved"], report["other_edits"], report["cleared"]), (0, 0, 0))
        self.assertEqual((report["conversations"], report["appended"]), (3, 3))
        self.assertTrue(all(record["tools"] == ["memory", "murdoku", "run_python", "workspace"]
                            for record in self.audit))


if __name__ == "__main__":
    unittest.main()
