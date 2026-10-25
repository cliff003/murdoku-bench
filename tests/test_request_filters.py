import io
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import request_filters  # noqa: E402

MODELS = Path(__file__).resolve().parents[1] / "bench" / "models.json"
MINISTRAL = "mistralai/Ministral-3-3B-Reasoning-2512"


def harness_body():
    """A chat request as murdoku_lab.evaluation.tools builds it, second turn included."""
    return {
        "model": MINISTRAL,
        "messages": [
            {"role": "system", "content": "Solve the puzzle.\nOperational memory: {}"},
            {"role": "user", "content": "Board: ..."},
            {"role": "assistant", "content": "", "reasoning": "I should look at the board.",
             "tool_calls": [{"id": "abcDEF123", "type": "function",
                             "function": {"name": "murdoku", "arguments": "{\"action\": \"board\"}"}}]},
            {"role": "tool", "tool_call_id": "abcDEF123", "content": "{\"board\": \"...\"}"},
        ],
        "temperature": 0.7, "top_p": 0.9, "max_tokens": 10240, "top_k": -1, "seed": 43,
        "tools": [{"type": "function", "function": {"name": "murdoku", "parameters": {"type": "object"}}}],
        "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False},
    }


class MistralThinkTest(unittest.TestCase):
    def test_drops_kwargs_and_appends_the_model_system_prompt(self):
        body = harness_body()
        out = request_filters.mistral_think("/v1/chat/completions", body)
        self.assertNotIn("chat_template_kwargs", out)
        self.assertIn("chat_template_kwargs", body)  # the harness's own body is not changed
        for key in ("temperature", "top_p", "max_tokens", "top_k", "seed", "tools", "tool_choice"):
            self.assertEqual(out[key], body[key])
        system = out["messages"][0]
        self.assertEqual(system["role"], "system")
        text, thinking, tail = system["content"]
        self.assertTrue(text["text"].startswith("Solve the puzzle.\nOperational memory: {}\n\n# HOW YOU SHOULD THINK"))
        self.assertTrue(text["text"].endswith("follow the template below:"))
        self.assertEqual(thinking["type"], "thinking")
        self.assertTrue(thinking["closed"])
        self.assertTrue(thinking["thinking"].startswith("Your thoughts or/and draft"))
        self.assertEqual(tail, {"type": "text", "text": "Here, provide a self-contained response."})
        self.assertEqual(out["messages"][1:], body["messages"][1:])  # history, reasoning included, unchanged

    def test_tokenize_payload_and_no_system_message(self):
        body = {"model": MINISTRAL, "messages": [{"role": "user", "content": "hi"}], "tools": [],
                "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": True}}
        out = request_filters.mistral_think("/tokenize", body)
        self.assertNotIn("chat_template_kwargs", out)
        self.assertTrue(out["add_generation_prompt"])
        self.assertEqual([m["role"] for m in out["messages"]], ["system", "user"])
        self.assertTrue(out["messages"][0]["content"][0]["text"].startswith("# HOW YOU SHOULD THINK"))


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class SanitizeHistoryTest(unittest.TestCase):
    def test_valid_history_is_unchanged(self):
        history = harness_body()["messages"][1:]
        self.assertEqual(request_filters.sanitize_history(history), history)

    def test_garbled_call_becomes_text_and_its_result_a_user_message(self):
        # seen in the first full native run: the parser took "```python murdoku(..." for a function name
        history = [
            {"role": "user", "content": "Board: ..."},
            {"role": "assistant", "content": "", "reasoning": "submit now",
             "tool_calls": [call("aB3dE5gH7", '```python murdoku(action="submit", placements=', '{"A": "c4"}')]},
            {"role": "tool", "tool_call_id": "aB3dE5gH7", "content": '{"error": "unknown tool"}'},
            {"role": "assistant", "content": "next", "reasoning": "r"},
        ]
        out = request_filters.sanitize_history(history)
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user", "assistant"])
        self.assertNotIn("tool_calls", out[1])
        self.assertEqual(out[1]["content"], '```python murdoku(action="submit", placements={"A": "c4"}')
        self.assertEqual(out[1]["reasoning"], "submit now")
        self.assertEqual(out[2]["content"], 'Tool result: {"error": "unknown tool"}')
        self.assertEqual(out[3], history[3])

    def test_mixed_calls_keep_the_valid_ones_in_order(self):
        history = [
            {"role": "assistant", "content": "two calls", "tool_calls": [
                call("good00001", "run_python", '{"code": "print(1)"}'),
                call("bad000001", "murdoku", "{not json"),
                call("good00002", "workspace", {"action": "list"})]},
            {"role": "tool", "tool_call_id": "good00001", "content": "1"},
            {"role": "tool", "tool_call_id": "bad000001", "content": "error: bad arguments"},
            {"role": "tool", "tool_call_id": "good00002", "content": "[]"},
        ]
        out = request_filters.sanitize_history(history)
        self.assertEqual([m["role"] for m in out], ["assistant", "tool", "tool", "user"])
        self.assertEqual([c["id"] for c in out[0]["tool_calls"]], ["good00001", "good00002"])
        self.assertEqual(out[0]["content"], "two calls\nmurdoku{not json")
        self.assertEqual([m["tool_call_id"] for m in out[1:3]], ["good00001", "good00002"])
        self.assertEqual(out[3]["content"], "Tool result: error: bad arguments")

    def test_filter_sanitizes_both_endpoints(self):
        body = harness_body()
        body["messages"][2]["tool_calls"][0]["function"]["name"] = "```python"
        out = request_filters.mistral_think("/tokenize", body)
        self.assertEqual([m["role"] for m in out["messages"]], ["system", "user", "assistant", "user"])
        self.assertFalse(request_filters.has_tool_calls(out))


class SelectionTest(unittest.TestCase):
    def test_runs_pick_their_entry_filter(self):
        pick = lambda **env: request_filters.selected(env, MODELS, log=lambda text: None)
        self.assertEqual(pick(RUN_NAME="ministral-3-3b-think.lab-smoke", MODEL=MINISTRAL), "mistral_think")
        self.assertEqual(pick(RUN_NAME="ministral-3-3b-think.native-r2", MODEL=MINISTRAL), "mistral_think")
        self.assertEqual(pick(RUN_NAME="qwen3.5-4b-think.lab", MODEL="Qwen/Qwen3.5-4B"), "")
        self.assertEqual(pick(RUN_NAME="qwen3.5-4b.lab", MODEL="Qwen/Qwen3.5-4B"), "")
        self.assertEqual(pick(), "")  # unit tests and hand runs set no RUN_NAME
        self.assertEqual(pick(RUN_NAME="ministral-3-3b-think.lab", MODEL="/local/copy"), "")
        self.assertEqual(pick(RUN_NAME="ministral-3-3b-think.lab", MODEL=MINISTRAL, REQUEST_FILTER="none"), "")
        self.assertEqual(pick(RUN_NAME="qwen3.5-4b-think.lab", REQUEST_FILTER="mistral_think"), "mistral_think")
        with self.assertRaises(SystemExit):
            pick(REQUEST_FILTER="no_such_filter")

    def test_unreadable_models_json_means_no_filter(self):
        logged = []
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "models.json"
            broken.write_text('{"runs": [{"name": "ministral-3-3b-think", ')  # caught mid-write
            env = {"RUN_NAME": "ministral-3-3b-think.lab", "MODEL": MINISTRAL}
            self.assertEqual(request_filters.selected(env, broken, log=logged.append, wait=0), "")
            self.assertEqual(request_filters.selected(env, Path(tmp) / "missing.json", log=logged.append, wait=0), "")
        self.assertEqual(len(logged), 2)
        self.assertIn("running without a request filter", logged[0])

    def test_every_named_filter_exists(self):
        runs = json.loads(MODELS.read_text())["runs"]
        for run in runs:
            if run.get("request_filter"):
                self.assertIn(run["request_filter"], request_filters.FILTERS, run["name"])


class InstallTest(unittest.TestCase):
    def setUp(self):
        self.saved = urllib.request.urlopen
        self.sent = []

        self.chat_reply = {"usage": {"prompt_tokens": 4321, "completion_tokens": 1}}
        self.chat_error = None

        def fake(request, *args, **kwargs):
            if isinstance(request, str):
                request = urllib.request.Request(request)
            self.sent.append((request.full_url, json.loads(request.data) if request.data else None,
                              dict(request.header_items()), kwargs))
            if "fail" in request.full_url:
                raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {},
                                             io.BytesIO(b'{"error": "reason from the server"}'))
            if request.full_url.endswith("/chat/completions"):
                if self.chat_error:
                    raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {},
                                                 io.BytesIO(self.chat_error.encode()))
                return io.BytesIO(json.dumps(self.chat_reply).encode())
            return io.BytesIO(b'{"count": 99}')

        urllib.request.urlopen = fake
        self.logged = []
        request_filters.install("mistral_think", log=self.logged.append)

    def tearDown(self):
        urllib.request.urlopen = self.saved

    def post(self, url, body):
        request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=30)

    def test_rewrites_model_requests_only(self):
        self.post("http://127.0.0.1:20001/v1/chat/completions", harness_body())
        self.post("http://127.0.0.1:20001/tokenize", harness_body())
        self.post("http://127.0.0.1:20001/v1/other", harness_body())
        urllib.request.urlopen("http://127.0.0.1:20001/health")
        (chat_url, chat, headers, kwargs), (_, tokenize, _, _), (_, other, _, _) = self.sent[:3]
        self.assertNotIn("chat_template_kwargs", chat)
        self.assertNotIn("chat_template_kwargs", tokenize)
        self.assertIn("chat_template_kwargs", other)
        self.assertEqual(headers.get("Content-type"), "application/json")
        self.assertEqual(kwargs, {"timeout": 30})
        self.assertEqual(self.sent[3][0], "http://127.0.0.1:20001/health")

    def tokenize(self, body):
        request = urllib.request.Request("http://127.0.0.1:20001/tokenize", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as reply:
            return json.load(reply)["count"]

    def test_tokenize_with_tool_calls_is_counted_by_a_one_token_chat(self):
        self.sent.clear()
        self.assertEqual(self.tokenize(harness_body()), 4321)
        url, chat, _, kwargs = self.sent[-1]
        self.assertEqual(url, "http://127.0.0.1:20001/v1/chat/completions")
        self.assertEqual((chat["max_tokens"], chat["tool_choice"]), (1, "auto"))
        self.assertEqual(chat["tools"], harness_body()["tools"])
        self.assertNotIn("chat_template_kwargs", chat)
        self.assertEqual(chat["messages"][0]["role"], "system")
        self.assertEqual(chat["messages"][2]["tool_calls"][0]["id"], "abcDEF123")
        self.assertEqual(kwargs, {"timeout": 300})

    def test_tokenize_over_the_context_reads_the_count_from_the_error(self):
        self.chat_error = json.dumps({"error": {"message": (
            "This model's maximum context length is 131072 tokens. However, you requested 1 output tokens and "
            "your prompt contains 140012 input tokens, for a total of 140013 tokens.")}})
        self.assertEqual(self.tokenize(harness_body()), 140012)
        self.chat_error = '{"error": {"message": "something else"}}'
        with self.assertRaises(urllib.error.HTTPError):
            self.tokenize(harness_body())
        self.assertIn("something else", self.logged[-1])

    def test_tokenize_without_tool_calls_stays_on_tokenize(self):
        body = harness_body()
        body["messages"] = body["messages"][:2]
        self.sent.clear()
        self.assertEqual(self.tokenize(body), 99)
        self.assertEqual(self.sent[-1][0], "http://127.0.0.1:20001/tokenize")
        self.assertNotIn("chat_template_kwargs", self.sent[-1][1])

    def test_logs_the_server_reason_and_reraises(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.post("http://fail:1/v1/chat/completions", {"messages": []})
        self.assertEqual(len(self.logged), 1)
        self.assertIn("HTTP 400", self.logged[0])
        self.assertIn("reason from the server", self.logged[0])


class RunEpisodesRecordsTheFilterTest(unittest.TestCase):
    def test_episodes_json_names_the_filter(self):
        import os
        import run_episodes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nullbench.py").write_text(
                "import argparse\np = argparse.ArgumentParser()\n"
                "for flag in ('--input', '--out', '--parallel', '--request-timeout'):\n    p.add_argument(flag)\n"
                "async def main(args):\n    pass\n")
            (root / "shard.jsonl").write_text(json.dumps({"query": {"prompt_uid": "one"}}) + "\n")
            sys.path.insert(0, str(root))
            saved_env, saved_open = dict(os.environ), urllib.request.urlopen
            os.environ.update(RUN_NAME="ministral-3-3b-think.lab-smoke", MODEL=MINISTRAL)
            try:
                run_episodes.main(["--input", str(root / "shard.jsonl"), "--out", str(root / "attempts"),
                                   "--bench-module", "nullbench", "--", "--request-timeout", "60"])
                self.assertEqual(getattr(urllib.request.urlopen, "request_filter", None), "mistral_think")
            finally:
                os.environ.clear()
                os.environ.update(saved_env)
                urllib.request.urlopen = saved_open
                sys.path.remove(str(root))
            episodes = json.loads((root / "attempts" / "episodes.json").read_text())
            self.assertEqual(episodes["request_filter"], "mistral_think")


if __name__ == "__main__":
    unittest.main()
