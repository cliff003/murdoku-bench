import copy
import json
import os
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
import anthropic_filter  # noqa: E402
import image_tokens  # noqa: E402
import request_filters  # noqa: E402

SIGNED = {"type": "thinking", "thinking": "Look at the board first.", "signature": "sig-1"}


def harness_body():
    """A second-turn chat request as murdoku_lab.evaluation.tools builds it after a Claude reply."""
    return {
        "model": "claude-opus-5-5",
        "messages": [
            {"role": "system", "content": "Solve the puzzle.\nContext budget reminder: ..."},
            {"role": "user", "content": "Board: ..."},
            {"role": "assistant", "content": "", "reasoning": "Look at the board first.",
             "tool_calls": [{"id": "toolu_1", "type": "function",
                             "function": {"name": "murdoku", "arguments": "{\"action\": \"board\"}"}},
                            {"id": "toolu_2", "type": "function",
                             "function": {"name": "memory", "arguments": "{\"action\": \"list\"}"}}],
             "anthropic_content": [SIGNED,
                                   {"type": "tool_use", "id": "toolu_1", "name": "murdoku", "input": {"action": "board"}},
                                   {"type": "tool_use", "id": "toolu_2", "name": "memory", "input": {"action": "list"}}]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "{\"board\": \"...\"}"},
            {"role": "tool", "tool_call_id": "toolu_2", "content": "{\"titles\": []}"},
            {"role": "user", "content": [{"type": "text", "text": "Current board, revision 1."},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}}]},
        ],
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
        "repetition_penalty": 1.0, "seed": 43, "max_tokens": 81920,
        "tools": [{"type": "function", "function": {"name": "murdoku", "parameters": {"type": "object"}}},
                  {"type": "function", "function": {"name": "memory", "description": "Notes.",
                                                    "parameters": {"type": "object"}}}],
        "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
    }


def api_reply(stop_reason="tool_use"):
    """A Messages API reply as message.to_dict(mode="json") returns it."""
    return {
        "id": "msg_1", "model": "claude-opus-5-5", "role": "assistant", "stop_reason": stop_reason,
        "content": [
            {"type": "thinking", "thinking": "Place A first.", "signature": "sig-2"},
            {"type": "thinking", "thinking": "", "signature": "sig-3"},
            {"type": "text", "text": "", "citations": None},
            {"type": "text", "text": "Placing A.", "citations": None},
            {"type": "tool_use", "id": "toolu_3", "name": "murdoku", "input": {"action": "place", "person": "A"},
             "caller": None, "toolset_name": None},
            {"type": "thinking", "thinking": "cut off", "signature": ""},
        ],
        "usage": {"input_tokens": 10, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 3000,
                  "output_tokens": 500, "service_tier": "standard"},
    }


class ConvertRequestTest(unittest.TestCase):
    def test_system_tools_and_dropped_sampling(self):
        params = anthropic_filter.request_params(harness_body())
        self.assertEqual(params["system"], "Solve the puzzle.\nContext budget reminder: ...")
        self.assertEqual(params["thinking"], {"type": "adaptive", "display": "summarized"})
        self.assertEqual(params["tool_choice"], {"type": "auto"})
        self.assertEqual(params["tools"][0], {"name": "murdoku", "input_schema": {"type": "object"}})
        self.assertEqual(params["tools"][1]["description"], "Notes.")
        for key in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty",
                    "seed", "chat_template_kwargs", "max_tokens"):
            self.assertNotIn(key, params)

    def test_replays_blocks_and_merges_one_user_turn(self):
        messages = anthropic_filter.request_params(harness_body())["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[1]["content"], harness_body()["messages"][2]["anthropic_content"])
        last = messages[2]["content"]
        self.assertEqual([b["type"] for b in last], ["tool_result", "tool_result", "text", "image"])
        self.assertEqual(last[0], {"type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"board\": \"...\"}"})
        self.assertEqual(last[3]["source"], {"type": "base64", "media_type": "image/png", "data": "iVBORw0K"})

    def test_assistant_without_replay_blocks_uses_text_and_calls(self):
        body = harness_body()
        del body["messages"][2]["anthropic_content"]
        assistant = anthropic_filter.request_params(body)["messages"][1]["content"]
        self.assertEqual([b["type"] for b in assistant], ["tool_use", "tool_use"])
        self.assertEqual(assistant[0]["input"], {"action": "board"})

    def test_empty_assistant_turn_is_skipped(self):
        body = harness_body()
        body["messages"] = body["messages"][:2] + [
            {"role": "assistant", "content": "", "anthropic_content": []},
            {"role": "user", "content": "Tool result: {\"error\": \"No native tool call provided\"}"}]
        messages = anthropic_filter.request_params(body)["messages"]
        self.assertEqual(len(messages), 1)
        self.assertEqual([b["text"][:5] for b in messages[0]["content"]], ["Board", "Tool "])

    def test_forced_tool_choice_is_rejected(self):
        body = harness_body()
        body["tool_choice"] = "required"
        with self.assertRaises(ValueError):
            anthropic_filter.request_params(body)


class ConvertReplyTest(unittest.TestCase):
    def test_openai_shape_and_replay_blocks(self):
        reply = anthropic_filter.chat_reply(api_reply())
        choice = reply["choices"][0]
        message = choice["message"]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(message["content"], "Placing A.")
        self.assertEqual(message["reasoning"], "Place A first.\n\ncut off")
        self.assertEqual(message["tool_calls"][0]["function"],
                         {"name": "murdoku", "arguments": "{\"action\": \"place\", \"person\": \"A\"}"})
        self.assertEqual(message["anthropic_content"], [
            {"type": "thinking", "thinking": "Place A first.", "signature": "sig-2"},
            {"type": "thinking", "thinking": "", "signature": "sig-3"},
            {"type": "text", "text": "Placing A."},
            {"type": "tool_use", "id": "toolu_3", "name": "murdoku", "input": {"action": "place", "person": "A"}},
        ])
        self.assertEqual(reply["usage"]["prompt_tokens"], 3210)
        self.assertEqual(reply["usage"]["completion_tokens"], 500)

    def test_max_tokens_is_length(self):
        self.assertEqual(anthropic_filter.chat_reply(api_reply("max_tokens"))["choices"][0]["finish_reason"], "length")

    def test_cost_uses_the_models_prices(self):
        usage = {"input_tokens": 1000, "cache_creation_input_tokens": 2000, "cache_read_input_tokens": 3000,
                 "output_tokens": 4000}
        self.assertAlmostEqual(anthropic_filter.cost(usage, "claude-fable-5-2"),
                               1000 * 8e-6 + 2000 * 10e-6 + 3000 * 0.2e-6 + 4000 * 40e-6)
        self.assertAlmostEqual(anthropic_filter.cost(usage), anthropic_filter.cost(usage, "claude-opus-5-5"))
        with self.assertRaises(ValueError):
            anthropic_filter.cost(usage, "claude-unknown")

    def test_cost(self):
        self.assertAlmostEqual(anthropic_filter.cost(api_reply()["usage"]),
                               10 * 4e-6 + 200 * 5e-6 + 3000 * 0.2e-6 + 500 * 20e-6)


class AuditTest(unittest.TestCase):
    def test_conserved_when_nothing_is_lost(self):
        body = harness_body()
        record = anthropic_filter.audit_record(body, anthropic_filter.request_params(body))
        self.assertTrue(record["conserved"])
        self.assertEqual((record["sent"]["tool_results"]["count"], record["sent"]["images"]["count"]), (2, 1))
        self.assertEqual(record["tools"], ["murdoku", "memory"])
        self.assertEqual((len(record["messages"]), record["turn"]), (3, 1))

    def test_lost_or_changed_content_is_caught(self):
        body = harness_body()
        params = anthropic_filter.request_params(body)
        dropped = copy.deepcopy(params)
        del dropped["messages"][2]["content"][1]  # a tool result goes missing
        edited = copy.deepcopy(params)
        edited["system"] += " "
        image = copy.deepcopy(params)
        image["messages"][2]["content"][3]["source"]["data"] = "AAAA"
        text = copy.deepcopy(params)
        text["messages"][0]["content"][0]["text"] = "Board: .."
        for changed in (dropped, edited, image, text):
            self.assertFalse(anthropic_filter.audit_record(body, changed)["conserved"])

    def test_replayed_calls_must_be_the_executed_ones(self):
        body = harness_body()
        body["messages"][2]["tool_calls"][1]["id"] = "toolu_other"
        record = anthropic_filter.audit_record(body, anthropic_filter.request_params(body))
        self.assertEqual(record["replay_mismatches"], 1)
        self.assertFalse(record["conserved"])

    def test_skipped_empty_turn_is_counted_not_lost(self):
        body = harness_body()
        body["messages"] = body["messages"][:2] + [
            {"role": "assistant", "content": "", "anthropic_content": []},
            {"role": "user", "content": "Tool result: {\"error\": \"No native tool call provided\"}"}]
        record = anthropic_filter.audit_record(body, anthropic_filter.request_params(body))
        self.assertTrue(record["conserved"])
        self.assertEqual(record["skipped_empty_assistant_turns"], 1)

    def test_check_audit_tells_appends_and_clears_from_edits(self):
        def request(seq, messages, system="s1"):
            return {"conversation": "c", "seq": seq, "messages": messages, "system_sha": system, "conserved": True}

        records = [request(1, ["u0"]), request(2, ["u0", "a1", "u1"]), request(3, ["u0", "a1", "u1", "a2", "u2"]),
                   request(4, ["u0", "a2", "u2", "a3", "u3"], "s2"),        # cleared: a1 and u1 dropped
                   request(5, ["u0", "a4", "u4"], "s3"),                     # cleared: every old turn dropped
                   request(6, ["u0", "X", "u4", "a5", "u5"], "s3")]          # an earlier turn edited
        report = anthropic_filter.check_audit(records)
        self.assertEqual((report["appended"], report["cleared"], report["other_edits"]), (2, 2, 1))
        self.assertEqual((report["system_changed"], report["not_conserved"]), (2, 0))
        self.assertEqual(anthropic_filter.history_change(["u0", "a1", "u1"], ["u0", "a1", "X", "a2", "u2"]), "edited")


class LedgerTest(unittest.TestCase):
    def test_budget_counts_existing_lines_and_new_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cost.jsonl"
            path.write_text(json.dumps({"cost_usd": 1.5}) + "\n")
            ledger = anthropic_filter.Ledger(path, budget=2.0)
            ledger.check()
            ledger.add({"cost_usd": 0.6})
            with self.assertRaises(RuntimeError):
                ledger.check()
            self.assertEqual(len(path.read_text().splitlines()), 2)


class InstallTest(unittest.TestCase):
    def test_answering_filter_replies_without_the_server(self):
        calls = []

        def fake_answer(path, body, timeout=None):
            calls.append((path, body["model"], timeout))
            return {"count": 7} if path == "/tokenize" else {"choices": []}

        original = urllib.request.urlopen
        server = mock.Mock(side_effect=AssertionError("the server must not be contacted"))
        urllib.request.urlopen = server
        try:
            with mock.patch.dict(request_filters.ANSWERING, {"anthropic": fake_answer}):
                request_filters.install("anthropic", log=lambda text: None)
                request = urllib.request.Request("http://model-api.invalid/tokenize",
                                                 data=json.dumps({"model": "claude-opus-5-5"}).encode())
                with urllib.request.urlopen(request, timeout=30) as reply:
                    self.assertEqual(json.load(reply), {"count": 7})
        finally:
            urllib.request.urlopen = original
        self.assertEqual(calls, [("/tokenize", "claude-opus-5-5", 30)])
        server.assert_not_called()

    def test_answered_reply_reads_like_urlopens(self):
        reply = request_filters.AnsweredReply(b'{"count": 3}')
        self.assertEqual((reply.getcode(), reply.status, reply.headers), (200, 200, None))
        with reply as handle:
            self.assertEqual(json.load(handle), {"count": 3})


class BlockBindingTest(unittest.TestCase):
    """ANTHROPIC_BLOCK_BINDING=drop_block, for organizations that enforce the preserved-thinking history check."""

    def answer(self, path, binding):
        dropped = [{"type": "thinking_dropped", "path": "messages.1.content.0", "reason": "prefix_binding_mismatch"}]
        message = mock.Mock()
        message.to_dict.return_value = {"model": "claude-opus-5-5", "content": [{"type": "text", "text": "ok"}],
                                        "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1},
                                        "input_transformations": dropped}
        stream = mock.MagicMock()
        stream.__enter__.return_value = mock.Mock(get_final_message=lambda: message, request_id="req_1")
        client, ledger = mock.Mock(), mock.Mock()
        client.messages.stream.return_value = stream
        client.messages.count_tokens.return_value = mock.Mock(input_tokens=7)
        connection = (mock.Mock(), client, ledger, mock.Mock())
        with mock.patch.dict(os.environ), mock.patch.object(anthropic_filter, "connection", return_value=connection):
            os.environ.pop("ANTHROPIC_BLOCK_BINDING", None)
            if binding:
                os.environ["ANTHROPIC_BLOCK_BINDING"] = binding
            anthropic_filter.answer(path, harness_body())
        return client, ledger

    def test_drop_block_goes_on_both_the_count_and_the_request(self):
        header = {"anthropic-beta": anthropic_filter.BLOCK_BINDING_BETA}
        binding = {"prefix_mismatch_behavior": "drop_block"}
        counted = self.answer("/tokenize", "drop_block")[0].messages.count_tokens.call_args.kwargs
        self.assertEqual((counted["thinking"]["block_binding"], counted["extra_headers"]), (binding, header))
        client, ledger = self.answer("/v1/chat/completions", "drop_block")
        sent = client.messages.stream.call_args.kwargs
        self.assertEqual((sent["thinking"]["block_binding"], sent["extra_headers"]), (binding, header))
        record = ledger.add.call_args.args[0]
        self.assertEqual(record["block_binding"], "drop_block")
        self.assertEqual(record["input_transformations"][0]["type"], "thinking_dropped")

    def test_unset_sends_nothing_new(self):
        counted = self.answer("/tokenize", "")[0].messages.count_tokens.call_args.kwargs
        self.assertNotIn("block_binding", counted["thinking"])
        self.assertNotIn("extra_headers", counted)
        client, ledger = self.answer("/v1/chat/completions", "")
        sent = client.messages.stream.call_args.kwargs
        self.assertNotIn("block_binding", sent["thinking"])
        self.assertNotIn("extra_headers", sent)
        self.assertNotIn("block_binding", ledger.add.call_args.args[0])


class ScreenshotPathTest(unittest.TestCase):
    def test_tokenize_in_completion_form_counts_a_user_message(self):
        client = mock.Mock()
        client.messages.count_tokens.return_value = mock.Mock(input_tokens=7)
        with mock.patch.object(anthropic_filter, "connection", return_value=(None, client, None, None)):
            reply = anthropic_filter.answer("/tokenize", {"model": "claude-opus-5-5", "prompt": "the text\n",
                                                          "add_special_tokens": False})
        self.assertEqual(reply, {"count": 7})
        sent = client.messages.count_tokens.call_args.kwargs
        self.assertEqual(sent["model"], "claude-opus-5-5")
        self.assertEqual([(m["role"], m["content"][0]["text"]) for m in sent["messages"]], [("user", "the text\n")])

    def test_image_tokens_follow_claudes_rule(self):
        with mock.patch.dict(os.environ, {"KIT_IMAGE_TOKENS_SOURCE": "claude"}):
            self.assertEqual(image_tokens.source(), "claude")
            table, source = image_tokens.expected_tokens([(680, 1235), (980, 1379), (880, 1480)])
        # What count_tokens reported for these screenshots.
        self.assertEqual((table[(680, 1235)], table[(980, 1379)], table[(880, 1480)]), (1128, 1753, 1699))
        self.assertEqual(source, "claude")

    def test_an_image_the_api_would_shrink_is_an_error(self):
        for size in ((2600, 100), (2000, 2000)):
            with self.assertRaises(image_tokens.ImageTokenError):
                image_tokens.claude_tokens(*size)
        self.assertEqual(image_tokens.claude_tokens(2576, 28), 92 + 3)


class KeyTest(unittest.TestCase):
    """The key comes from ANTHROPIC_API_KEY or from the file ANTHROPIC_KEY_FILE names; there is no default file."""

    UNSET = ("ANTHROPIC_API_KEY", "ANTHROPIC_KEY_FILE", "ANTHROPIC_SDK_PATH", "ANTHROPIC_LEDGER", "ANTHROPIC_AUDIT",
             "ANTHROPIC_BUDGET_USD", "OUT")

    def setUp(self):
        anthropic_filter._state.clear()

    def tearDown(self):
        anthropic_filter._state.clear()

    def test_no_key_is_an_error_that_names_both_variables(self):
        with mock.patch.dict(os.environ):
            for name in self.UNSET:
                os.environ.pop(name, None)
            with self.assertRaises(RuntimeError) as caught:
                anthropic_filter.connection()
        self.assertIn("ANTHROPIC_API_KEY", str(caught.exception))
        self.assertIn("ANTHROPIC_KEY_FILE", str(caught.exception))

    def test_the_key_file_is_read_when_no_key_is_set(self):
        sdk = mock.Mock()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ), \
                mock.patch.dict(sys.modules, {"anthropic": sdk}):
            for name in self.UNSET:
                os.environ.pop(name, None)
            key_file = Path(tmp) / "key"
            key_file.write_text("test-key\n", encoding="utf-8")
            os.environ["ANTHROPIC_KEY_FILE"] = str(key_file)
            anthropic_filter.connection()
        self.assertEqual(sdk.Anthropic.call_args.kwargs["api_key"], "test-key")


if __name__ == "__main__":
    unittest.main()
