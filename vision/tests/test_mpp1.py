"""Tests for mpp1.py (the MPP-1 request/response layer) and tests/mock_vllm_mpp1.py.

The stdlib part needs no lab: it uses a small in-test stand-in for text_calls (the contract of
SPEC_IMPL section 2.3) and fake downstream servers. The lab part runs the real lab harness
(murdoku_lab.evaluation.tools.main) on one text and one screenshot row of KIT_TEST_DATA against
mock_vllm_mpp1 for every MOCK_STYLE; it skips unless KIT_TEST_LAB_PATH and KIT_TEST_DATA are set
(scripts/self_test.py --track vision exports both) and murdoku_lab imports from KIT_TEST_LAB_PATH. The lab part
uses the kit's own text_calls when it is importable, else the stand-in.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import copy
import hashlib
import importlib
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from unittest import mock

KIT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (str(KIT), str(TESTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import mpp1  # noqa: E402

CONFIG_PATH = KIT / "protocols" / "mpp1.json"
QWEN = "Qwen/Qwen3.5-4B"
QWEN_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SMOKE_FILE = "validation.smoke9.both.jsonl"
TEXT_UID = "3ab77f3db998dc35"
VISION_UID = "3ab77f3db998dc35-vision"
CJK_RANGES = ((0x3000, 0x303F), (0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF),
              (0xFF00, 0xFFEF))
CJK = re.compile("[" + "".join(chr(a) + "-" + chr(b) for a, b in CJK_RANGES) + "]")

SCHEMAS = [
    {"name": "memory", "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["write", "read", "list", "delete"]},
        "title": {"type": "string"}, "content": {"type": "string"}}, "required": ["action"]}},
    {"name": "murdoku", "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["board", "place", "unplace", "mark", "unmark", "check", "submit"]},
        "person": {"type": "string"}, "cell": {"type": "string"},
        "placements": {"type": "object", "additionalProperties": {"type": "string"}},
        "murderer": {"type": "string"}, "answer": {"type": "string"}}, "required": ["action"]}},
    {"name": "run_python", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}},
]
TOOLS = [{"type": "function", "function": s} for s in SCHEMAS]


# ----------------------------------------------------------------------------- text_calls stand-in

class StubTextCalls:
    """A minimal text_calls with the contract of SPEC_IMPL 2.3 (one call per physical line, ast literals,
    enum and required checks). Only for these tests; the kit's text_calls.py is B-text's."""

    GRAMMAR = "schema-call-literal/1"
    _HEAD = re.compile(r"^[ \t]*([A-Za-z_]\w*)[ \t]*\(")

    @staticmethod
    def tool_names(schemas):
        return [s["name"] for s in schemas]

    def validate_arguments(self, name, arguments, schemas):
        schema = next((s for s in schemas if s["name"] == name), None)
        if schema is None:
            return "unknown tool"
        params = schema.get("parameters") or {}
        for key in params.get("required") or []:
            if key not in arguments:
                return f"missing {key}"
        for key, value in arguments.items():
            prop = (params.get("properties") or {}).get(key)
            if prop and "enum" in prop and value not in prop["enum"]:
                return f"{key}: {value!r} not in enum"
        return None

    def extract_calls(self, text, schemas, *, max_calls=64):
        calls, rejected, near = [], [], {}
        offset = 0
        for line in (text or "").splitlines(True):
            start = offset
            offset += len(line)
            stripped = line.strip()
            if stripped.startswith("```"):
                continue
            match = self._HEAD.match(line)
            if not match:
                continue
            name = match.group(1)
            if name not in self.tool_names(schemas):
                near["unknown_name"] = near.get("unknown_name", 0) + 1
                continue
            literal = stripped.rstrip(";").strip()
            span = [start, start + len(line)]
            try:
                node = ast.parse(literal, mode="eval").body
            except SyntaxError:
                rejected.append({"name": name, "span": span, "literal": literal, "reason": "syntax"})
                continue
            if not isinstance(node, ast.Call) or node.args:
                rejected.append({"name": name, "span": span, "literal": literal, "reason": "positional_args"})
                continue
            try:
                arguments = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
            except ValueError:
                rejected.append({"name": name, "span": span, "literal": literal, "reason": "non_literal"})
                continue
            reason = self.validate_arguments(name, arguments, schemas)
            if reason:
                rejected.append({"name": name, "span": span, "literal": literal, "reason": "schema: " + reason})
                continue
            calls.append({"name": name, "arguments": arguments, "span": span, "literal": literal})
            if len(calls) >= max_calls:
                break
        return {"calls": calls, "rejected": rejected, "near_misses": near}

    @staticmethod
    def split_think_text(content, reasoning, tags=(("<think>", "</think>"), ("[THINK]", "[/THINK]"))):
        content, reasoning = content or "", reasoning or ""
        for opening, closing in tags:
            if closing in content:
                cut = content.rindex(closing)
                before = content[:cut].replace(opening, "")
                joined = (reasoning + "\n" + before) if reasoning else before
                return {"content": content[cut + len(closing):].strip(), "reasoning": joined, "kind": "closed"}
        for opening, _ in tags:
            if opening in content:
                joined = (reasoning + "\n" + content) if reasoning else content
                return {"content": "", "reasoning": joined, "kind": "unclosed"}
        return {"content": content, "reasoning": reasoning, "kind": "none"}


STUB = StubTextCalls()


def use_stub():
    mpp1._TC = STUB


def real_or_stub():
    try:
        module = importlib.import_module("text_calls")
        if getattr(module, "GRAMMAR", None) == StubTextCalls.GRAMMAR:
            return module, "text_calls"
    except Exception:
        pass
    return STUB, "stand-in"


# ----------------------------------------------------------------------------- helpers

def frozen_config(bytes_per_unit=4.0, **changes):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["reference_unit"]["bytes_per_unit"] = bytes_per_unit
    for key, value in changes.items():
        config[key] = value
    config["_sha256"] = "0" * 64
    return config


def write_config(directory, config):
    clean = {k: v for k, v in config.items() if k != "_sha256"}
    path = Path(directory) / "mpp1.json"
    path.write_text(json.dumps(clean, indent=1), encoding="utf-8")
    return path


def png_bytes(width, height):
    """A valid 1-bit grey PNG of the given size (real image data; only the size matters here)."""
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))
    row = b"\x00" + b"\xff" * ((width + 7) // 8)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 1, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b""))


def data_url(data):
    import base64
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def good_args(**changes):
    values = dict(turns=50, tokens=81920, context=131072, clear_trigger=49152, clear_target=32768,
                  generation_limit=300000, request_timeout=3600, python_timeout=120.0, context_clear=True,
                  thinking=True, preserve_thinking=False, context_feedback=True, workspace=True,
                  keep_input_protocol=True, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                  presence_penalty=1.5, repetition_penalty=1.0, seed=42, input=None)
    values.update(changes)
    return argparse.Namespace(**values)


def good_env(rows_path=None, **changes):
    env = {"KIT_PROTOCOL": "mpp1", "MODEL": QWEN, "REVISION": QWEN_REV, "EPISODE_TIMEOUT": "14400",
           "PARALLEL": "8", "REQUEST_FILTER": "none", "KIT_RENDER_SCALE": "1.3", "KIT_VISION_IMAGE_AUDIT": "0"}
    if rows_path:
        env["INPUT"] = str(rows_path)
    env.update(changes)
    return {k: v for k, v in env.items() if v is not None}


def state(**changes):
    values = dict(turns_limit=50, action_budget=100, system_prompt="SYSTEM TEXT.\n", schemas=SCHEMAS)
    values.update(changes)
    return mpp1.EpisodeState("u1", "vision", **values)


class FakeDownstream:
    """A urlopen replacement: answers /tokenize with self.count and chat with self.message."""

    def __init__(self, count=1000, message=None, finish="stop"):
        self.count = count
        self.message = message or {"role": "assistant", "content": "", "reasoning": "r",
                                   "tool_calls": [{"id": "c0", "type": "function",
                                                   "function": {"name": "murdoku",
                                                                "arguments": "{\"action\": \"board\"}"}}]}
        self.finish = finish
        self.requests = []
        self.error = None

    def __call__(self, request, *args, **kwargs):
        self.requests.append(request)
        if self.error:
            raise self.error
        body = json.loads(request.data) if getattr(request, "data", None) else {}
        if request.full_url.endswith("/tokenize"):
            reply = {"count": self.count}
        else:
            reply = {"choices": [{"index": 0, "message": copy.deepcopy(self.message), "finish_reason": self.finish}],
                     "usage": {"prompt_tokens": self.count, "completion_tokens": 5}, "echo": body.get("max_tokens")}
        return io.BytesIO(json.dumps(reply).encode())


def post(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)


def chat_payload(messages, **changes):
    payload = {"model": QWEN, "messages": messages, "temperature": 1.0, "top_p": 0.95, "max_tokens": 81920,
               "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0, "tools": TOOLS,
               "tool_choice": "auto", "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False},
               "seed": 42}
    payload.update(changes)
    return payload


def tokenize_payload(messages):
    return {"model": QWEN, "messages": messages, "tools": TOOLS, "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False}}


BASE_MESSAGES = [{"role": "system", "content": "SYSTEM TEXT.\n"}, {"role": "user", "content": "Solve it."}]


# ----------------------------------------------------------------------------- config

class ConfigTests(unittest.TestCase):
    def test_shipped_config_is_frozen(self):
        # Frozen on 2026-10-25 from turn 0 of the Qwen3.5-4B native text and vision106 runs.
        config = mpp1.load_config(CONFIG_PATH)
        self.assertEqual(config["_sha256"], hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest())
        self.assertEqual(config["reference_unit"]["bytes_per_unit"], 3.35)
        self.assertEqual(mpp1.ref_unit_sha(config), "4beb92e29341f89e84969f360477b96e8040dd17a0529e669b0264fde5cad3bc")
        unfrozen = json.loads(CONFIG_PATH.read_text())
        unfrozen["reference_unit"]["bytes_per_unit"] = None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mpp1.json"
            path.write_text(json.dumps(unfrozen))
            with self.assertRaisesRegex(mpp1.ProtocolError, "bytes_per_unit"):
                mpp1.load_config(path)
            self.assertIsNone(mpp1.load_config(path, allow_unfrozen=True)["reference_unit"]["bytes_per_unit"])

    def test_frozen_config_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = mpp1.load_config(write_config(tmp, frozen_config()))
            self.assertEqual(config["reference_unit"]["bytes_per_unit"], 4.0)

    def test_schema_errors(self):
        cases = {
            "schema": lambda c: c.update(schema="kit.protocol/0"),
            "protocol": lambda c: c.update(protocol="mpp0"),
            "frames": lambda c: c.update(frames="frames"),
            "budgets.context missing": lambda c: c["budgets"].pop("context"),
            "turns_allowed": lambda c: c["budgets"].update(turns_allowed=[]),
            "clear_target < clear_trigger": lambda c: c["budgets"].update(clear_target=60000),
            "bytes_per_unit must be a positive": lambda c: c["reference_unit"].update(bytes_per_unit=-1),
            "reference_unit.image": lambda c: c["reference_unit"]["image"].pop("merge_size"),
            "history": lambda c: c["history"].update(exceptions=["claude"]),
            "fallback.grammar": lambda c: c["fallback"].update(grammar="action-line/1"),
            "top_k must be an integer": lambda c: c["sampling"]["default"].update(top_k=1.5),
            "source": lambda c: c["sampling"]["default"].pop("source"),
            "model@<40-hex": lambda c: c["sampling"]["models"].update({"Qwen/X@main": dict(c["sampling"]["default"])}),
            "system_addendum": lambda c: c["prompt_v2"].update(system_addendum="no placeholders"),
            "{reason}": lambda c: c["prompt_v2"]["feedback"]["fallback_rejected"].update(error="rejected"),
            "seeds": lambda c: c.update(seeds=[]),
        }
        for needle, change in cases.items():
            with self.subTest(needle):
                config = frozen_config()
                config.pop("_sha256")
                change(config)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "c.json"
                    path.write_text(json.dumps(config))
                    with self.assertRaises(mpp1.ProtocolError) as caught:
                        mpp1.load_config(path)
                    self.assertIn(needle, str(caught.exception))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json")
            with self.assertRaisesRegex(mpp1.ProtocolError, "not JSON"):
                mpp1.load_config(path)

    def test_sampling_for_and_env(self):
        config = frozen_config()
        qwen = mpp1.sampling_for(config, QWEN, QWEN_REV)
        self.assertEqual((qwen["top_k"], qwen["presence_penalty"]), (20, 1.5))
        self.assertIn("model card", qwen["source"])
        other = mpp1.sampling_for(config, QWEN, "0" * 40)  # another revision: the neutral default
        self.assertEqual(other["source"], "neutral default")
        self.assertEqual((other["top_k"], other["presence_penalty"]), (-1, 0))
        self.assertEqual(set(qwen), set(mpp1.SAMPLING_KEYS) | {"source"})
        self.assertEqual(mpp1.sampling_env(config, QWEN, QWEN_REV),
                         {"TEMPERATURE": "1.0", "TOP_P": "0.95", "TOP_K": "20", "MIN_P": "0.0",
                          "PRESENCE_PENALTY": "1.5", "REPETITION_PENALTY": "1.0"})
        self.assertEqual(mpp1.sampling_env(config, "google/x", "1" * 40)["TOP_K"], "-1")

    def test_published_files_have_no_cjk(self):
        for path in (KIT / "mpp1.py", CONFIG_PATH, TESTS / "mock_vllm_mpp1.py", Path(__file__)):
            with self.subTest(path.name):
                self.assertIsNone(CJK.search(path.read_text(encoding="utf-8")))

    def test_addendum_is_the_spec_text(self):
        addendum = json.loads(CONFIG_PATH.read_text())["prompt_v2"]["system_addendum"]
        self.assertTrue(addendum.startswith("Benchmark protocol (prompt_v2):\n- Use the provided function tools."))
        self.assertIn('murdoku(action="submit", placements={"A": "c4", "B": "a2", "V": "b3"}, murderer="A")', addendum)
        self.assertTrue(addendum.endswith("You have at most {turns} assistant turns and {actions} tool calls in total."))


# ----------------------------------------------------------------------------- check_args

class CheckArgsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = Path(self.tmp.name) / "rows.jsonl"
        self.rows.write_text("\n".join(json.dumps({"prompt_uid": f"u{i}", "msb": {"scale_s": 1.3,
                                                                                "receipt_content_sha256": "c" * 64}})
                                       for i in range(3)))
        self.config = frozen_config()

    def tearDown(self):
        self.tmp.cleanup()

    def problems(self, args=None, env=None, view="vision"):
        return mpp1.check_args(self.config, args or good_args(), env if env is not None else good_env(self.rows),
                               view=view)

    def test_good_job_has_no_problems(self):
        self.assertEqual(self.problems(), [])
        self.assertEqual(self.problems(view="text", env=good_env(None, KIT_RENDER_SCALE=None,
                                                                 KIT_VISION_IMAGE_AUDIT=None)), [])
        self.assertEqual(self.problems(args=good_args(turns=100, seed=1042)), [])

    def test_each_problem_alone(self):
        arg_cases = {
            "--turns": dict(turns=60), "--tokens": dict(tokens=16384), "--context ": dict(context=65536),
            "--clear-trigger": dict(clear_trigger=40000), "--clear-target": dict(clear_target=30000),
            "--generation-limit": dict(generation_limit=32768), "--request-timeout": dict(request_timeout=1800),
            "--python-timeout": dict(python_timeout=30.0), "--context-clear": dict(context_clear=False),
            "--thinking": dict(thinking=False), "--preserve-thinking": dict(preserve_thinking=True),
            "--context-feedback": dict(context_feedback=False), "--workspace": dict(workspace=False),
            "--keep-input-protocol": dict(keep_input_protocol=False), "--temperature": dict(temperature=0.7),
            "--top-p": dict(top_p=0.9), "--top-k": dict(top_k=-1), "--min-p": dict(min_p=0.05),
            "--presence-penalty": dict(presence_penalty=0.0), "--repetition-penalty": dict(repetition_penalty=1.1),
            "--seed": dict(seed=7),
        }
        for needle, change in arg_cases.items():
            with self.subTest(needle):
                found = self.problems(args=good_args(**change))
                self.assertEqual(len(found), 1, found)
                self.assertIn(needle.strip(), found[0])
        env_cases = {
            "KIT_PROTOCOL": dict(KIT_PROTOCOL="v1"), "EPISODE_TIMEOUT": dict(EPISODE_TIMEOUT="7200"),
            "PARALLEL": dict(PARALLEL="9"), "REQUEST_FILTER": dict(REQUEST_FILTER=None),
            "REVISION": dict(REVISION="main"), "KIT_RENDER_SCALE": dict(KIT_RENDER_SCALE="1.0"),
            "KIT_VISION_IMAGE_AUDIT": dict(KIT_VISION_IMAGE_AUDIT="1"),
        }
        for needle, change in env_cases.items():
            with self.subTest(needle):
                found = self.problems(env=good_env(self.rows, **change))
                self.assertIn(needle, found[0] if found else "", found)
                if needle != "REVISION":  # a wrong revision also selects other sampling values
                    self.assertEqual(len(found), 1, found)
        found = self.problems(env=good_env(self.rows, MODEL=""))
        self.assertTrue(any("MODEL is empty" in p for p in found), found)
        config = copy.deepcopy(self.config)
        config["protocol"] = "other"
        found = mpp1.check_args(config, good_args(), good_env(self.rows), view="vision")
        self.assertEqual(len(found), 1)
        self.assertIn("config protocol", found[0])

    def test_rows_must_carry_the_scale(self):
        self.rows.write_text(json.dumps({"query": {"prompt_uid": "a", "msb": {"scale_s": 1.0,
                                                                             "receipt_content_sha256": "c" * 64}}})
                             + "\n" + json.dumps({"prompt_uid": "b", "msb": {"receipt_content_sha256": "c" * 64}}) + "\n")
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("2 rows do not carry msb.scale_s", found[0])
        found = self.problems(env=good_env(None), args=good_args(input=str(self.rows)))
        self.assertIn("2 rows", found[0])

    def test_rows_must_carry_one_receipt_content_sha(self):
        for second in ({"scale_s": 1.3}, {"scale_s": 1.3, "receipt_content_sha256": "d" * 64}):
            self.rows.write_text(json.dumps({"prompt_uid": "a", "msb": {"scale_s": 1.3, "receipt_content_sha256": "c" * 64}})
                                 + "\n" + json.dumps({"prompt_uid": "b", "msb": second}) + "\n")
            found = self.problems()
            self.assertEqual(len(found), 1, found)
            self.assertIn("one msb.receipt_content_sha256", found[0])


# ----------------------------------------------------------------------------- reference unit

class ReferenceUnitTests(unittest.TestCase):
    def setUp(self):
        self.config = frozen_config(4.0)

    def test_hand_computed(self):
        messages = [{"role": "user", "content": "hi"}]
        text = mpp1.canonical_ref_text(messages, None)
        self.assertEqual(text, '{"messages":[{"content":"hi","role":"user"}],"tools":[]}')
        self.assertEqual(mpp1.ref_units(messages, None, self.config), math.ceil(len(text) / 4.0))
        self.assertEqual(mpp1.ref_units(messages, None, frozen_config(1.0)), len(text))
        self.assertEqual(mpp1.canonical_ref_text([{"role": "user", "content": "\u00e9"}], None).encode("utf-8").count(b"\xc3"), 1)

    def test_determinism_and_dropped_fields(self):
        call = {"id": "call_1", "type": "function", "function": {"name": "murdoku", "arguments": "{\"action\": \"board\"}"}}
        plain = BASE_MESSAGES + [{"role": "assistant", "content": "ok", "tool_calls": [call]},
                                 {"role": "tool", "tool_call_id": "call_1", "content": "{}"}]
        noisy = copy.deepcopy(plain)
        noisy[2].update(reasoning="long thoughts", reasoning_content="more", _mpp1={"turn": 0})
        noisy[2]["tool_calls"][0]["id"] = "other"
        noisy[2]["tool_calls"][0]["function"]["arguments"] = "{\"action\":   \"board\"}"
        noisy[3]["tool_call_id"] = "other"
        a = mpp1.ref_units(plain, TOOLS, self.config)
        self.assertEqual(a, mpp1.ref_units(copy.deepcopy(plain), TOOLS, self.config))
        self.assertEqual(a, mpp1.ref_units(noisy, TOOLS, self.config))
        self.assertGreater(mpp1.ref_units(plain + [{"role": "user", "content": "x" * 400}], TOOLS, self.config), a + 99)
        unparsable = copy.deepcopy(plain)
        unparsable[2]["tool_calls"][0]["function"]["arguments"] = "not json"
        self.assertIn('"arguments":"not json"', mpp1.canonical_ref_text(unparsable, None))

    def test_images_by_formula(self):
        import image_tokens
        for size in ((884, 1606), (680, 1157), (1274, 1894), (100, 100), (5000, 5000)):
            with self.subTest(size=size):
                self.assertEqual(mpp1.ref_image_tokens(*size, self.config), image_tokens.formula_tokens(*size))
        self.assertEqual(mpp1.ref_image_tokens(884, 1606, self.config), 28 * 50 + 2)
        image = data_url(png_bytes(884, 1606))
        with_image = [BASE_MESSAGES[0], {"role": "user", "content": [{"type": "text", "text": "Solve it."},
                                                                     {"type": "image_url", "image_url": {"url": image}}]}]
        self.assertEqual(mpp1.ref_units(with_image, TOOLS, self.config),
                         mpp1.ref_units(BASE_MESSAGES, TOOLS, self.config) + 1402)
        with self.assertRaises(mpp1.ProtocolError):
            mpp1.ref_units([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "images/x.png"}}]}],
                           None, self.config)

    def test_unfrozen_refused_and_sha(self):
        with self.assertRaises(mpp1.ProtocolError):
            mpp1.ref_units(BASE_MESSAGES, None, frozen_config(None))
        sha = mpp1.ref_unit_sha(self.config)
        expected = hashlib.sha256(json.dumps({"name": "msb-ref/1", "bytes_per_unit": 4.0,
                                              "image": self.config["reference_unit"]["image"]},
                                             sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(sha, expected)
        self.assertNotEqual(sha, mpp1.ref_unit_sha(frozen_config(4.05)))


# ----------------------------------------------------------------------------- responses

class ResponseTests(unittest.TestCase):
    def setUp(self):
        use_stub()
        self.config = frozen_config()

    def run_one(self, message, st=None):
        st = st or state()
        return mpp1.process_response(message, st, self.config) + (st,)

    def test_native_passthrough(self):
        calls = [{"id": "x", "type": "function", "function": {"name": "murdoku", "arguments": "{\"action\": \"board\"}"}}]
        out, log, st = self.run_one({"role": "assistant", "content": "", "reasoning_content": "thought",
                                     "tool_calls": calls})
        self.assertEqual(out["tool_calls"], calls)
        self.assertEqual(out["reasoning"], "thought")
        self.assertNotIn("reasoning_content", out)
        self.assertEqual((log["native_calls"], log["fallback_calls"], log["think_kind"]), (1, 0, "none"))
        self.assertEqual(out["_mpp1"], {"turn": 0, "fallback_ids": [], "feedback": None})
        self.assertEqual((st.turn, st.actions_used, st.counters["turns_native"]), (1, 1, 1))
        self.assertFalse(log["empty_content_with_reasoning"])

    def test_think_split_kinds(self):
        out, log, _ = self.run_one({"role": "assistant", "content": "<think>plan</think>\nAnswer text."})
        self.assertEqual((out["content"], log["think_kind"]), ("Answer text.", "closed"))
        self.assertIn("plan", out["reasoning"])
        out, log, _ = self.run_one({"role": "assistant", "content": "<think>never closed"})
        self.assertEqual((out["content"], log["think_kind"]), ("", "unclosed"))
        self.assertTrue(log["empty_content_with_reasoning"])
        out, log, _ = self.run_one({"role": "assistant", "content": "[THINK]x[/THINK]done", "reasoning": None})
        self.assertEqual((out["content"], log["think_kind"]), ("done", "closed"))
        self.assertEqual(log["content_chars_raw"], len("[THINK]x[/THINK]done"))

    def test_fallback_synthesis(self):
        content = 'Plan:\nmurdoku(action="board")\n```python\nmurdoku(action="place", person="A", cell="c4")\n```'
        out, log, st = self.run_one({"role": "assistant", "content": content, "tool_calls": []})
        self.assertEqual([c["id"] for c in out["tool_calls"]], ["mpp1fb_0_0", "mpp1fb_0_1"])
        self.assertEqual(json.loads(out["tool_calls"][1]["function"]["arguments"]),
                         {"action": "place", "person": "A", "cell": "c4"})
        self.assertEqual(out["tool_calls"][0]["type"], "function")
        self.assertEqual(out["_mpp1"]["fallback_ids"], ["mpp1fb_0_0", "mpp1fb_0_1"])
        self.assertEqual(out["content"], content)
        self.assertEqual((log["fallback_calls"], st.counters["turns_fallback"], st.actions_used), (2, 1, 2))

    def test_native_wins_over_literals(self):
        calls = [{"id": "n", "type": "function", "function": {"name": "murdoku", "arguments": "{\"action\": \"check\"}"}}]
        out, log, st = self.run_one({"role": "assistant", "content": 'murdoku(action="board")', "tool_calls": calls})
        self.assertEqual(out["tool_calls"], calls)
        self.assertEqual(log["fallback_ignored_native_present"], 1)
        self.assertEqual(st.counters["fallback_calls"], 0)

    def test_invalid_literal_feedback(self):
        out, log, st = self.run_one({"role": "assistant", "content": 'murdoku(action="teleport")'})
        self.assertNotIn("tool_calls", out)
        self.assertEqual(log["feedback"], "fallback_rejected")
        self.assertIn("Text tool call not accepted: schema:", out["_mpp1"]["feedback"]["error"])
        self.assertTrue(out["_mpp1"]["feedback"]["hint"].startswith("Write one call per line"))
        self.assertEqual(log["fallback_rejected"][0]["literal"], 'murdoku(action="teleport")')
        self.assertEqual((st.actions_used, st.counters["turns_no_call"]), (0, 1))

    def test_call_in_reasoning(self):
        out, log, st = self.run_one({"role": "assistant", "content": "", "reasoning": 'Then:\nmurdoku(action="board")'})
        self.assertNotIn("tool_calls", out)
        self.assertEqual((log["call_in_reasoning"], log["feedback"]), (1, "call_in_reasoning"))
        self.assertEqual(out["_mpp1"]["feedback"]["error"],
                         "A tool call appeared only in your reasoning and was not executed.")
        self.assertEqual((st.actions_used, st.counters["call_in_reasoning"]), (0, 1))
        self.assertTrue(log["empty_content_with_reasoning"])

    def test_action_budget(self):
        st = state(action_budget=3)
        st.actions_used = 1
        calls = [{"id": f"c{i}", "type": "function", "function": {"name": "murdoku", "arguments": "{\"action\": \"board\"}"}}
                 for i in range(5)]
        out, log, st = self.run_one({"role": "assistant", "content": "", "tool_calls": calls}, st)
        self.assertEqual([c["id"] for c in out["tool_calls"]], ["c0", "c1"])
        self.assertEqual((log["dropped_action_budget"], st.actions_used, st.stop_reason), (3, 3, "action_limit"))
        st2 = state(action_budget=2)
        out, log, st2 = self.run_one({"role": "assistant",
                                      "content": "\n".join(['murdoku(action="board")'] * 3)}, st2)
        self.assertEqual(out["_mpp1"]["fallback_ids"], ["mpp1fb_0_0", "mpp1fb_0_1"])
        self.assertEqual((log["fallback_calls"], log["dropped_action_budget"], st2.stop_reason), (2, 1, "action_limit"))


# ----------------------------------------------------------------------------- history rewrite

class RewriteTests(unittest.TestCase):
    def setUp(self):
        use_stub()
        self.config = frozen_config()
        self.state = state(turns_limit=50, action_budget=100)
        self.block = "\n" + self.config["prompt_v2"]["system_addendum"].replace("{turns}", "50").replace(
            "{actions}", "100") + "\n"

    def history(self):
        return [
            {"role": "system", "content": "SYSTEM TEXT.\n\nOperational memory: {\"a\": 1}\nCONTEXT NOTICE"},
            {"role": "user", "content": "Solve it."},
            {"role": "assistant", "content": "", "reasoning": "r0", "tool_calls": [
                {"id": "n0", "type": "function", "function": {"name": "murdoku", "arguments": "{\"action\": \"board\"}"}}],
             "_mpp1": {"turn": 0, "fallback_ids": [], "feedback": None}},
            {"role": "tool", "tool_call_id": "n0", "content": "{\"done\": false}"},
            {"role": "assistant", "content": 'murdoku(action="check")\nmurdoku(action="board")', "reasoning_content": "r1",
             "tool_calls": [{"id": "mpp1fb_1_0", "type": "function", "function": {"name": "murdoku", "arguments": "{}"}},
                            {"id": "mpp1fb_1_1", "type": "function", "function": {"name": "murdoku", "arguments": "{}"}}],
             "_mpp1": {"turn": 1, "fallback_ids": ["mpp1fb_1_0", "mpp1fb_1_1"], "feedback": None}},
            {"role": "tool", "tool_call_id": "mpp1fb_1_0", "content": "R0"},
            {"role": "tool", "tool_call_id": "mpp1fb_1_1", "content": "R1"},
            {"role": "assistant", "content": "", "reasoning": "r2",
             "_mpp1": {"turn": 2, "fallback_ids": [], "feedback": {"error": "E", "hint": "H"}}},
            {"role": "user", "content": "Tool result: {\"error\": \"No native tool call provided\", \"hint\": \"x\"}"},
        ]

    def test_rewrite(self):
        original = self.history()
        before = copy.deepcopy(original)
        out = mpp1.rewrite_messages(original, self.state, self.config)
        self.assertEqual(original, before)  # pure
        self.assertEqual(out[0]["content"],
                         "SYSTEM TEXT.\n" + self.block + "\nOperational memory: {\"a\": 1}\nCONTEXT NOTICE")
        for message in out:
            for key in ("reasoning", "reasoning_content", "_mpp1"):
                self.assertNotIn(key, message)
        self.assertEqual(out[2]["tool_calls"][0]["id"], "n0")
        self.assertEqual(out[3]["role"], "tool")
        self.assertNotIn("tool_calls", out[4])
        self.assertEqual(out[4]["content"], 'murdoku(action="check")\nmurdoku(action="board")')
        self.assertEqual(out[5], {"role": "user", "content": "Tool result: R0\nR1"})
        self.assertEqual(out[7], {"role": "user", "content": "Tool result: " + json.dumps({"error": "E", "hint": "H"})})
        self.assertEqual(len(out), 8)
        self.assertEqual(mpp1.rewrite_messages(out, self.state, self.config), out)  # idempotent
        self.assertEqual(mpp1._rewrite(out, self.state, self.config)[1]["addendum_position"], "present")

    def test_addendum_fallback_and_once(self):
        messages = [{"role": "system", "content": "something else"}, {"role": "user", "content": "x"}]
        out, info = mpp1._rewrite(messages, self.state, self.config)
        self.assertEqual(info["addendum_position"], "appended")
        self.assertEqual(out[0]["content"], "something else" + self.block)
        self.assertEqual(out[0]["content"].count("Benchmark protocol (prompt_v2)"), 1)
        out2, info2 = mpp1._rewrite(out, self.state, self.config)
        self.assertEqual((out2, info2["addendum_position"]), (out, "present"))
        self.assertIn("at most 50 assistant turns and 100 tool calls", out[0]["content"])

    def test_mixed_native_and_fallback_ids(self):
        messages = [{"role": "assistant", "content": "x", "tool_calls": [{"id": "keep"}, {"id": "fb"}],
                     "_mpp1": {"fallback_ids": ["fb"]}},
                    {"role": "tool", "tool_call_id": "fb", "content": "F"},
                    {"role": "tool", "tool_call_id": "keep", "content": "K"}]
        out = mpp1.rewrite_messages(messages, self.state, self.config)
        self.assertEqual(out, [{"role": "assistant", "content": "x", "tool_calls": [{"id": "keep"}]},
                               {"role": "tool", "tool_call_id": "keep", "content": "K"},
                               {"role": "user", "content": "Tool result: F"}])


# ----------------------------------------------------------------------------- urlopen layer

class UrlopenLayerTests(unittest.TestCase):
    URL = "http://127.0.0.1:9/v1/chat/completions"
    TOK = "http://127.0.0.1:9/tokenize"

    def setUp(self):
        use_stub()
        self.config = frozen_config(4.0)
        self.saved = urllib.request.urlopen
        self.fake = FakeDownstream()
        urllib.request.urlopen = self.fake
        mpp1._configure(self.config, "vision", {"MODEL": QWEN, "REVISION": QWEN_REV})
        mpp1._install_urlopen()
        self.tmp = tempfile.TemporaryDirectory()
        self.state = state(log_path=Path(self.tmp.name) / "u1.mpp1.jsonl")

    def tearDown(self):
        mpp1.uninstall()
        urllib.request.urlopen = self.saved
        self.tmp.cleanup()

    def events(self):
        return [json.loads(line) for line in self.state.log_path.read_text().splitlines()]

    def test_passthrough_without_episode(self):
        self.assertIs(urllib.request.urlopen, mpp1._mpp1_urlopen)
        request = urllib.request.Request(self.TOK, data=b'{"x": 1}')
        urllib.request.urlopen(request, timeout=3)
        self.assertIs(self.fake.requests[-1], request)
        mpp1._install_urlopen()  # idempotent
        self.assertIs(mpp1._INSTALLED["inner"], self.fake)

    def test_tokenize_returns_ref(self):
        with mpp1.episode(self.state):
            reply = post(self.TOK, tokenize_payload(BASE_MESSAGES))
        rewritten = mpp1.rewrite_messages(BASE_MESSAGES, self.state, self.config)
        self.assertEqual(reply, {"count": mpp1.ref_units(rewritten, TOOLS, self.config)})
        sent = json.loads(self.fake.requests[-1].data)
        self.assertEqual(sent["messages"], rewritten)
        event = self.events()[-1]
        self.assertEqual((event["kind"], event["model"], event["forced"], event["schema"]),
                         ("tokenize", 1000, "none", "kit.mpp1-event/1"))

    def test_physical_forcing(self):
        self.fake.count = 60000
        with mpp1.episode(self.state):
            reply = post(self.TOK, tokenize_payload(BASE_MESSAGES))
        self.assertEqual(reply["count"], 60000)
        self.assertEqual(self.events()[-1]["forced"], "physical")
        self.fake.count = 49152  # exactly the limit: not forced
        with mpp1.episode(self.state):
            reply = post(self.TOK, tokenize_payload(BASE_MESSAGES))
        self.assertLess(reply["count"], 49152)
        self.assertEqual(self.events()[-1]["forced"], "none")

    def test_stop_answers_locally(self):
        self.state.stop_reason = "action_limit"
        before = len(self.fake.requests)
        with mpp1.episode(self.state):
            reply = post(self.TOK, tokenize_payload(BASE_MESSAGES))
        self.assertEqual(reply, {"count": mpp1.STOP_COUNT})
        self.assertEqual(len(self.fake.requests), before)
        self.assertEqual(self.events()[-1]["forced"], "stop")

    def test_chat_clamps_and_processes(self):
        self.fake.count = 100000
        self.fake.message = {"role": "assistant", "content": 'murdoku(action="board")', "reasoning": "r"}
        image = data_url(png_bytes(884, 1606))
        messages = [BASE_MESSAGES[0], {"role": "user", "content": [{"type": "text", "text": "Solve."},
                                                                   {"type": "image_url", "image_url": {"url": image}}]}]
        with mpp1.episode(self.state):
            post(self.TOK, tokenize_payload(messages))
            reply = post(self.URL, chat_payload(messages))
        sent = json.loads(self.fake.requests[-1].data)
        self.assertEqual(sent["max_tokens"], 131072 - 100000 - 512)
        self.assertEqual(len(self.fake.requests), 2)  # the count came from the cache
        message = reply["choices"][0]["message"]
        self.assertEqual(message["tool_calls"][0]["id"], "mpp1fb_0_0")
        self.assertEqual(message["_mpp1"]["fallback_ids"], ["mpp1fb_0_0"])
        chat = self.events()[-1]
        self.assertEqual((chat["kind"], chat["clamped"], chat["max_tokens_harness"], chat["fallback_calls"]),
                         ("chat", True, 81920, 1))
        self.assertEqual(chat["first_image_sha256"], hashlib.sha256(png_bytes(884, 1606)).hexdigest())
        self.assertEqual(self.state.first_image_sha256, chat["first_image_sha256"])
        self.assertEqual(chat["addendum_position"], "after_system_prompt")
        for key in ("status", "max_tokens_sent", "model_count", "ref_count", "finish_reason", "think_kind",
                    "content_chars_raw", "content_chars", "empty_content_with_reasoning", "native_calls",
                    "fallback_rejected", "fallback_ignored_native_present", "call_in_reasoning", "near_misses",
                    "dropped_action_budget", "actions_used", "action_budget", "feedback"):
            self.assertIn(key, chat)
        self.assertEqual(self.state.counters["max_tokens_clamped"], 1)

    def test_chat_cache_miss_counts_once(self):
        with mpp1.episode(self.state):
            post(self.URL, chat_payload(BASE_MESSAGES))
        paths = [r.full_url for r in self.fake.requests]
        self.assertEqual(paths, [self.TOK, self.URL])
        self.assertEqual(json.loads(self.fake.requests[-1].data)["max_tokens"], 81920)
        self.assertFalse(self.events()[-1]["clamped"])

    def test_sampling_mismatch_raises(self):
        for change in (dict(temperature=0.7), dict(top_k=-1), dict(presence_penalty=0.0),
                       dict(chat_template_kwargs={"enable_thinking": True, "preserve_thinking": True}),
                       dict(chat_template_kwargs={"enable_thinking": False, "preserve_thinking": False})):
            with self.subTest(change=change), mpp1.episode(self.state):
                with self.assertRaises(mpp1.ProtocolError):
                    post(self.URL, chat_payload(BASE_MESSAGES, **change))

    def test_http_error_logged_and_raised(self):
        self.fake.error = urllib.error.HTTPError(self.TOK, 400, "Bad Request", {}, io.BytesIO(b"no"))
        with mpp1.episode(self.state), self.assertRaises(urllib.error.HTTPError):
            post(self.TOK, tokenize_payload(BASE_MESSAGES))
        self.assertEqual(self.events()[-1]["status"], 400)
        self.assertEqual(self.state.counters["http_errors"], 1)


# ----------------------------------------------------------------------------- finalize and card

class FinalizeAndCardTests(unittest.TestCase):
    def setUp(self):
        use_stub()
        self.config = frozen_config()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def harness_record(self, termination, events=()):
        record = {"result": {"case_id": "u1", "termination": termination, "context_clears": 2, "score": {"solved": False},
                             "reward": 0.0},
                  "events": list(events),
                  "context_events": [{"turn": 1, "before_tokens": 50000, "after_tokens": 30000, "removed_groups": 1},
                                     {"turn": 3, "before_tokens": mpp1.STOP_COUNT, "after_tokens": mpp1.STOP_COUNT,
                                      "removed_groups": 3}],
                  "feedback_events": [{"turn": 1, "type": "clear", "removed_groups": 1, "removed_tokens": 20000},
                                      {"turn": 2, "type": "warning", "input_tokens": 45000},
                                      {"turn": 3, "type": "clear", "removed_groups": 3, "removed_tokens": 0}]}
        (self.dir / "u1.json").write_text(json.dumps(record, indent=2) + "\n")
        return record

    def test_action_limit_relabel(self):
        python_events = [{"tool_calls": [{"function": {"name": "run_python"}}, {"function": {"name": "run_python"}},
                                         {"function": {"name": "murdoku"}}],
                          "observations": [{"error": "TimeoutError: Python execution exceeded 120 seconds"},
                                           {"error": "MemoryError: isolated"}, {}]}]
        self.harness_record("immutable_context_overflow", python_events)
        st = state(action_budget=4)
        st.actions_used, st.stop_reason = 4, "action_limit"
        st.first_tokenize[1] = {"forced": "physical", "ref": 40000}
        summary = mpp1.finalize_record(self.dir, "u1", st, self.config)
        record = json.loads((self.dir / "u1.json").read_text())
        self.assertEqual(record["result"]["termination"], "action_limit")
        self.assertEqual(record["result"]["context_clears"], 1)
        self.assertEqual(len(record["context_events"]), 1)
        # the forced clear's notice goes too, so clear counts from feedback_events agree with context_clears
        self.assertEqual([(e["turn"], e["type"]) for e in record["feedback_events"]], [(1, "clear"), (2, "warning")])
        self.assertEqual(record["result"]["mpp1"], {"termination_raw": "immutable_context_overflow", "action_limit": True,
                                                    "actions_used": 4, "fallback_calls": 0, "call_in_reasoning": 0,
                                                    "physical_clears": 1})
        self.assertEqual(record["result"]["score"], {"solved": False})
        written = json.loads((self.dir / "u1.mpp1.json").read_text())
        self.assertEqual(written, summary)
        self.assertEqual((written["schema"], written["termination"], written["physical_clears"], written["ref_clears"]),
                         ("kit.mpp1-episode/1", "action_limit", 1, 0))
        self.assertEqual(written["python"], {"calls": 2, "timeouts": 1, "memory_errors": 1})
        for key in ("turns_limit", "action_budget", "stop_reason", "max_tokens_clamped", "cpu", "first_image_sha256",
                    "termination_raw", "config_sha256"):
            self.assertIn(key, written)
        self.assertFalse(list(self.dir.glob("*.tmp")))

    def test_no_relabel_without_stop(self):
        self.harness_record("turn_limit")
        summary = mpp1.finalize_record(self.dir, "u1", state(), self.config)
        record = json.loads((self.dir / "u1.json").read_text())
        self.assertEqual((record["result"]["termination"], record["result"]["context_clears"]), ("turn_limit", 2))
        self.assertEqual(len(record["feedback_events"]), 3)
        self.assertEqual((summary["termination"], summary["ref_clears"]), ("turn_limit", 2))
        self.assertFalse(record["result"]["mpp1"]["action_limit"])

    def test_missing_record(self):
        summary = mpp1.finalize_record(self.dir, "u1", state(), self.config)
        self.assertEqual((summary["termination_raw"], summary["harness_record"]), (None, False))
        self.assertFalse((self.dir / "u1.json").exists())

    CARD_FIELDS = ("model", "revision", "served_by", "vllm_version", "served_args_sha256", "chat_template_sha256",
                   "reasoning_parser", "tool_parser", "adapter", "dropped_fields", "length_oracle", "ref_tokenizer_sha",
                   "thinking_mode_declared", "thinking_mode_observed", "history_reasoning_exception", "processor_class",
                   "pixel_limits", "mm_processor_kwargs", "sampling", "effort", "gpu_class", "tp", "max_concurrency",
                   "server_shared", "cpu_pinning", "protocol", "bench_version", "prompt_version", "config_sha256",
                   "budgets", "frames", "render_scale", "dataset_sha256", "receipt_sha256", "seed",
                   "comparability_key", "card_sha256")

    def card_env(self, **changes):
        env = {"MODEL": QWEN, "REVISION": QWEN_REV, "MANIFEST_VLLM_VERSION": "0.31.0",
               "MANIFEST_SERVE": "serve Qwen/Qwen3.5-4B --port 8000", "REASONING_PARSER": "qwen3",
               "TOOL_PARSER": "qwen3_xml", "REQUEST_FILTER": "none", "PARALLEL": "8", "SEED": "42", "TURNS": "50",
               "MANIFEST_GPU": "NVIDIA H100 80GB HBM3, 81559 MiB, 570.86",
               "VLLM_ARGS": "--mm-processor-kwargs {\"max_pixels\":2500000} --tensor-parallel-size 2"}
        env.update(changes)
        return env

    def test_card_fields(self):
        row = {"query": {"prompt_uid": "x"}, "msb": {"set_sha256": "d" * 64, "render_receipt_sha256": "r" * 64,
                                                     "receipt_content_sha256": "k" * 64}}
        snapshot = {"chat_template_sha256": "c" * 64, "processor_class": "Qwen2VLImageProcessorFast",
                    "pixel_limits": {"min_pixels": 65536, "max_pixels": 16777216}}
        card = mpp1.build_protocol_card(self.config, self.card_env(), view="vision", snapshot=snapshot, first_row=row)
        for key in self.CARD_FIELDS:
            self.assertIn(key, card)
        self.assertEqual(card["schema"], mpp1.CARD_SCHEMA)
        self.assertEqual((card["gpu_class"], card["tp"], card["mm_processor_kwargs"]), ("H100", 2, {"max_pixels": 2500000}))
        self.assertEqual((card["budgets"]["turns"], card["budgets"]["actions"], card["render_scale"]), (50, 100, 1.3))
        self.assertEqual(card["served_args_sha256"], hashlib.sha256(b"serve Qwen/Qwen3.5-4B --port 8000").hexdigest())
        self.assertEqual((card["dropped_fields"], card["length_oracle"], card["server_shared"]), ([], "/tokenize", False))
        self.assertEqual(card["ref_tokenizer_sha"], mpp1.ref_unit_sha(self.config))
        # the key uses the receipt's content digest; the file sha is provenance only
        self.assertEqual((card["receipt_sha256"], card["render_receipt_file_sha256"]), ("k" * 64, "r" * 64))
        self.assertEqual(card["comparability_key"], mpp1.comparability_key(
            self.config, turns=50, dataset_sha256="d" * 64, receipt_sha256="k" * 64))
        other_file = copy.deepcopy(row)
        other_file["msb"]["render_receipt_sha256"] = "s" * 64  # a re-render of identical images
        again = mpp1.build_protocol_card(self.config, self.card_env(), view="vision", snapshot=snapshot,
                                         first_row=other_file)
        self.assertEqual(again["comparability_key"], card["comparability_key"])
        body = {k: v for k, v in card.items() if k != "card_sha256"}
        self.assertEqual(card["card_sha256"], hashlib.sha256(mpp1.canonical_json(body).encode()).hexdigest())
        mistral = mpp1.build_protocol_card(self.config, self.card_env(REQUEST_FILTER="mistral_think", SERVE_MODE="external"),
                                           view="text", first_row=row)
        self.assertEqual(mistral["dropped_fields"], ["chat_template_kwargs"])
        self.assertIn("chat usage", mistral["length_oracle"])
        self.assertTrue(mistral["server_shared"])
        self.assertIsNone(mistral["render_scale"])
        self.assertIsNone(mistral["chat_template_sha256"])

    def test_comparability_key(self):
        key = lambda config=self.config, **kw: mpp1.comparability_key(config, **dict(
            dict(turns=50, dataset_sha256="d", receipt_sha256="r"), **kw))
        base = key()
        other_model = copy.deepcopy(self.config)
        other_model["sampling"]["models"]["google/gemma@" + "1" * 40] = dict(self.config["sampling"]["default"])
        self.assertEqual(base, key(other_model))
        card_a = mpp1.build_protocol_card(self.config, self.card_env(), view="vision",
                                          first_row={"msb": {"set_sha256": "d", "receipt_content_sha256": "r"}})
        card_b = mpp1.build_protocol_card(other_model, self.card_env(MODEL="google/gemma", REVISION="1" * 40),
                                          view="vision", first_row={"msb": {"set_sha256": "d", "receipt_content_sha256": "r"}})
        self.assertEqual(card_a["comparability_key"], card_b["comparability_key"])
        self.assertNotEqual(card_a["sampling"], card_b["sampling"])
        self.assertNotEqual(base, key(turns=100))
        self.assertNotEqual(base, key(dataset_sha256="e"))
        self.assertNotEqual(base, key(receipt_sha256="s"))
        prompt = copy.deepcopy(self.config)
        prompt["prompt_version"] = "prompt_v3"
        self.assertNotEqual(base, key(prompt))
        rule = copy.deepcopy(self.config)
        rule["budgets"]["action_factor"] = 3
        self.assertNotEqual(base, key(rule))
        with self.assertRaises(mpp1.ProtocolError):
            key(turns=60)


# ----------------------------------------------------------------------------- CPU pinning

class CpuPinningTests(unittest.TestCase):
    def setUp(self):
        self.config = frozen_config()

    def tearDown(self):
        mpp1.uninstall()

    def fake_tool(self):
        captured = {}

        async def create_subprocess_exec(*args, **kwargs):
            captured.update(args=args, kwargs=kwargs)
            return "process"

        fake_asyncio = types.SimpleNamespace(create_subprocess_exec=create_subprocess_exec, subprocess=asyncio.subprocess,
                                             wait_for=asyncio.wait_for)
        return types.SimpleNamespace(asyncio=fake_asyncio), captured

    def test_taskset_prefix(self):
        module, captured = self.fake_tool()
        calls = []
        with mock.patch.object(os, "sched_getaffinity", lambda pid: set(range(12)), create=True), \
                mock.patch.object(os, "sched_setaffinity", lambda pid, cpus: calls.append((pid, cpus)), create=True):
            info = mpp1._install_cpu_pinning(self.config, {"PARALLEL": "8"}, python_tool=module,
                                             taskset="/usr/bin/taskset")
            self.assertEqual((info["method"], info["slots"], info["taskset"]),
                             ("taskset", [4, 5, 6, 7, 8, 9, 10, 11], "/usr/bin/taskset"))
            self.assertIs(module.asyncio.subprocess, asyncio.subprocess)  # everything else is forwarded
            st, st2 = state(), state()
            with mpp1.episode(st), mpp1.episode(st2):
                self.assertEqual(asyncio.run(module.asyncio.create_subprocess_exec("bwrap", "x", stdin=-1)), "process")
            # the inner episode holds the second slot; no preexec_fn (unsafe with threads), no affinity call here
            self.assertEqual(captured["args"], ("/usr/bin/taskset", "-c", "5", "bwrap", "x"))
            self.assertEqual(captured["kwargs"], {"stdin": -1})
            self.assertEqual(calls, [])
            self.assertEqual((st.cpu["slot"], st.cpu["cpu"], st2.cpu["cpu"], st.cpu["method"]), (0, 4, 5, "taskset"))
            self.assertEqual(mpp1._CPU_POOL["free"], [4, 5, 6, 7, 8, 9, 10, 11])
            captured.clear()
            asyncio.run(module.asyncio.create_subprocess_exec("bwrap"))  # no episode: no pinning
            self.assertEqual(captured["args"], ("bwrap",))
            mpp1._install_cpu_pinning(self.config, {"PARALLEL": "8"}, python_tool=module, taskset="/usr/bin/taskset")
            self.assertIsInstance(module.asyncio, mpp1._AsyncioProxy)
            self.assertNotIsInstance(module.asyncio._target, mpp1._AsyncioProxy)  # not wrapped twice

    def test_affinity_after_spawn_without_taskset(self):
        module, captured = self.fake_tool()
        calls = []

        async def create_subprocess_exec(*args, **kwargs):
            captured.update(args=args, kwargs=kwargs)
            return types.SimpleNamespace(pid=4242)

        module.asyncio.create_subprocess_exec = create_subprocess_exec
        with mock.patch.object(os, "sched_getaffinity", lambda pid: set(range(12)), create=True), \
                mock.patch.object(os, "sched_setaffinity", lambda pid, cpus: calls.append((pid, cpus)), create=True), \
                mock.patch.object(mpp1, "_find_taskset", lambda: None):
            info = mpp1._install_cpu_pinning(self.config, {"PARALLEL": "8"}, python_tool=module)
            self.assertEqual(info["method"], "sched_setaffinity_after_spawn")
            self.assertIn("taskset not found", info["reason"])
            st = state()
            with mpp1.episode(st):
                process = asyncio.run(module.asyncio.create_subprocess_exec("bwrap", "x"))
            self.assertEqual(process.pid, 4242)
            self.assertEqual(captured["args"], ("bwrap", "x"))
            self.assertNotIn("preexec_fn", captured["kwargs"])
            self.assertEqual(calls, [(4242, {4})])

    def test_too_few_cpus_and_unavailable(self):
        module, _ = self.fake_tool()
        with mock.patch.object(os, "sched_getaffinity", lambda pid: set(range(9)), create=True), \
                mock.patch.object(os, "sched_setaffinity", lambda pid, cpus: None, create=True):
            info = mpp1._install_cpu_pinning(self.config, {"PARALLEL": "8"}, python_tool=module)
        self.assertEqual(info["method"], "off")
        self.assertIn("9 CPUs", info["reason"])
        self.assertNotIsInstance(module.asyncio, mpp1._AsyncioProxy)
        with mock.patch.object(mpp1, "os", types.SimpleNamespace()):
            info = mpp1._install_cpu_pinning(self.config, {"PARALLEL": "8"}, python_tool=module)
        self.assertEqual(info["method"], "unavailable")
        st = state()
        with mpp1.episode(st):
            pass
        self.assertEqual((st.cpu["method"], st.cpu["cpu"]), ("unavailable", None))
        disabled = frozen_config()
        disabled["cpu_pinning"]["enabled"] = False
        self.assertEqual(mpp1._install_cpu_pinning(disabled, {}, python_tool=module)["method"], "off")


# ----------------------------------------------------------------------------- import and mock

class ImportAndMockTests(unittest.TestCase):
    def test_import_has_no_side_effect(self):
        code = ("import sys, urllib.request; before = urllib.request.urlopen; sys.path.insert(0, sys.argv[1]); "
                "import mpp1; assert urllib.request.urlopen is before; "
                "bad = [m for m in sys.modules if m.split('.')[0] in ('murdoku_lab', 'long_horizon_rl', 'text_calls', "
                "'vision_bench', 'onboard')]; assert not bad, bad; print('ok')")
        import subprocess
        out = subprocess.run([sys.executable, "-B", "-c", code, str(KIT)], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "ok")

    def test_literal_renderer(self):
        import mock_vllm_mpp1 as M
        text = M.render_call("murdoku", {"action": "submit", "placements": {"A": "c4", "B": "a2"}, "murderer": "A"})
        self.assertEqual(text, 'murdoku(action="submit", placements={"A": "c4", "B": "a2"}, murderer="A")')
        found = STUB.extract_calls(text, SCHEMAS)["calls"]
        self.assertEqual(found[0]["arguments"]["placements"], {"A": "c4", "B": "a2"})
        self.assertEqual(M.literal([True, None, 1.5]), "[True, None, 1.5]")
        self.assertEqual(M.parse_image_tokens("fixed:280"), 280)
        self.assertIsNone(M.parse_image_tokens("formula"))
        with self.assertRaises(ValueError):
            M.parse_image_tokens("bogus")

    def test_mock_styles_without_lab(self):
        """Every style against a stand-in puzzle set: the answer shapes MPP-1 relies on."""
        import mock_vllm
        import mock_vllm_mpp1 as M
        case = {"scene": {"W": 6}, "solution": {"A": "c4", "B": "a2", "V": "b3"}, "answer_key": "A"}

        class Puzzles:
            cases = {"k": {"murdoku_case": case}}

            def episode_case(self, messages):
                return "k"

        payload = chat_payload(BASE_MESSAGES)
        shapes = {}
        for style in M.STYLES:
            mock_ = M.MockMPP1(QWEN, Puzzles(), style=style)
            replies = [mock_.chat(copy.deepcopy(payload))["choices"][0] for _ in range(3)]
            shapes[style] = replies
        native = shapes["native"][2]["message"]["tool_calls"]
        self.assertEqual(json.loads(native[0]["function"]["arguments"])["action"], "submit")
        fallback = [r["message"]["content"] for r in shapes["fallback"]]
        self.assertIn('murdoku(action="board")', fallback[0])
        self.assertIn("```python", fallback[1])
        self.assertEqual(len(STUB.extract_calls(fallback[1], SCHEMAS)["calls"]), 5)
        self.assertEqual(shapes["fallback"][0]["message"]["tool_calls"], [])
        self.assertEqual(shapes["call_in_reasoning"][0]["message"]["content"], "")
        self.assertIn('murdoku(action="board")', shapes["call_in_reasoning"][0]["message"]["reasoning"])
        self.assertTrue(shapes["think_in_content"][0]["message"]["content"].startswith("<think>"))
        self.assertNotIn("</think>", shapes["unclosed_think"][0]["message"]["content"])
        self.assertEqual(len(shapes["flood"][0]["message"]["tool_calls"]), 60)
        self.assertEqual(shapes["invalid_literal"][0]["message"]["content"], 'murdoku(action="teleport")')
        with self.assertRaises(SystemExit):
            M.MockMPP1(QWEN, Puzzles(), style="nope")
        fixed = M.MockMPP1(QWEN, Puzzles(), image_tokens_mode="fixed:280")
        image = data_url(png_bytes(884, 1606))
        with_image = [{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": image}}]}]
        plain = mock_vllm.count_tokens({"messages": with_image})
        self.assertEqual(fixed.count({"messages": with_image}), plain - 1402 + 280)
        self.assertEqual(fixed.tokenize({"model": QWEN, "messages": with_image})["count"], plain - 1402 + 280)


# ----------------------------------------------------------------------------- bench wrapper

class MakeBenchTests(unittest.TestCase):
    """make_bench with a fake inner bench (no lab): setup once, preflight, card, finalize."""

    def setUp(self):
        use_stub()
        mpp1.reset_setup()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config_path = write_config(self.root, frozen_config(4.0))
        self.out = self.root / "shard"
        self.patches = [mock.patch.object(mpp1, "_install_environment", lambda config: None),
                        mock.patch.object(mpp1, "_install_cpu_pinning", lambda config, environ: {}),
                        mock.patch.object(mpp1, "_snapshot", lambda environ: {"chat_template_sha256": "c" * 64})]
        for patch in self.patches:
            patch.start()
        self.seen = []

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        mpp1.uninstall()
        mpp1.reset_setup()
        self.tmp.cleanup()

    def row(self, uid):
        return {"query": {"prompt_uid": uid, "murdoku_observation": "vision",
                          "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "U"}],
                          "tool_schemas": SCHEMAS},
                "msb": {"scale_s": 1.3, "set_sha256": "d" * 64, "render_receipt_sha256": "r" * 64,
                        "receipt_content_sha256": "c" * 64}}

    def args_for(self, uid):
        directory = self.out / "attempts" / uid
        directory.mkdir(parents=True)
        query = directory / "query.jsonl"
        query.write_text(json.dumps(self.row(uid)) + "\n")
        return good_args(input=str(query), out=str(directory))

    def inner(self):
        seen = self.seen

        async def main(args):
            state_ = mpp1._STATE.get()
            seen.append(state_)
            uid = state_.uid
            Path(args.out, f"{uid}.json").write_text(json.dumps({"result": {"termination": "terminal"}, "events": [],
                                                                  "context_events": []}))
        return types.SimpleNamespace(p="parser", main=main)

    def env(self, **changes):
        rows = self.root / "all.jsonl"
        rows.write_text(json.dumps(self.row("a")) + "\n" + json.dumps(self.row("b")) + "\n")
        values = dict(KIT_PROTOCOL_CONFIG=str(self.config_path), TURNS="50", SEED="42")
        values.update(changes)
        return good_env(rows, **values)

    def test_setup_once_card_and_finalize(self):
        calls = []

        async def preflight(args, record, config, *, transform):
            calls.append(transform([{"role": "system", "content": "SYS"}, {"role": "user", "content": "U"}]))
            return {"schema": "kit.onboard-live/1", "ok": True}, {(884, 1606): 1402}

        p, main = mpp1.make_bench(self.inner(), view="vision", preflight=preflight, environ=self.env())
        self.assertEqual(p, "parser")

        async def both():
            await main(self.args_for("a"))
            await main(self.args_for("b"))

        asyncio.run(both())
        self.assertEqual(len(calls), 1)  # once per process
        self.assertIn("Benchmark protocol (prompt_v2)", calls[0][0]["content"])
        self.assertEqual([s.uid for s in self.seen], ["a", "b"])
        self.assertEqual((self.seen[0].turns_limit, self.seen[0].action_budget, self.seen[0].system_prompt),
                         (50, 100, "SYS"))
        card = json.loads((self.out / "protocol_card.json").read_text())
        self.assertEqual((card["schema"], card["dataset_sha256"], card["chat_template_sha256"]),
                         ("kit.protocol-card/1", "d" * 64, "c" * 64))
        self.assertTrue(json.loads((self.out / "attempts" / "mpp1_preflight.json").read_text())["ok"])
        for uid in ("a", "b"):
            record = json.loads((self.out / "attempts" / uid / f"{uid}.json").read_text())
            self.assertEqual(record["result"]["mpp1"]["termination_raw"], "terminal")
            self.assertTrue((self.out / "attempts" / uid / f"{uid}.mpp1.json").is_file())
        self.assertIs(urllib.request.urlopen, mpp1._mpp1_urlopen)

    def test_refusals_stop_every_episode(self):
        for env, preflight, needle in (
                (self.env(PARALLEL="16"), None, "PARALLEL"),
                (self.env(KIT_PROTOCOL_CONFIG=None), None, "KIT_PROTOCOL_CONFIG"),
                (self.env(), lambda args, record, config, transform: ({"ok": False}, {}), "preflight failed")):
            with self.subTest(needle=needle):
                mpp1.reset_setup()
                mpp1.uninstall()
                _, main = mpp1.make_bench(self.inner(), view="vision", preflight=preflight, environ=env)
                uid = f"u{len(needle)}{len(self.seen)}"
                with self.assertRaises(SystemExit) as caught:
                    asyncio.run(main(self.args_for(uid)))
                self.assertIn(needle, str(caught.exception))
                with self.assertRaises(SystemExit):  # later episodes of the process stop too
                    asyncio.run(main(self.args_for(uid + "x")))
        self.assertEqual(self.seen, [])

    def test_wrong_view_row(self):
        _, main = mpp1.make_bench(self.inner(), view="text", environ=self.env(KIT_RENDER_SCALE=None))
        with self.assertRaisesRegex(ValueError, "runs text rows"):
            asyncio.run(main(self.args_for("v")))


# ----------------------------------------------------------------------------- lab suite

def lab_problem():
    lab, data = os.environ.get("KIT_TEST_LAB_PATH"), os.environ.get("KIT_TEST_DATA")
    if not lab or not data or not (Path(data) / SMOKE_FILE).is_file():
        return "KIT_TEST_LAB_PATH / KIT_TEST_DATA not set (scripts/self_test.py --track vision sets them)"
    try:
        import murdoku_lab
    except ImportError as exc:
        return f"murdoku_lab not importable: {exc}"
    if Path(lab).resolve() not in Path(murdoku_lab.__file__).resolve().parents:
        return f"murdoku_lab resolves to {murdoku_lab.__file__}, not under KIT_TEST_LAB_PATH {lab}"
    return None


@unittest.skipIf(lab_problem(), lab_problem() or "")
class LabHarnessTests(unittest.TestCase):
    """The real lab harness with MPP-1 installed against mock_vllm_mpp1."""

    @classmethod
    def setUpClass(cls):
        import mock_vllm
        import mock_vllm_mpp1 as M
        from murdoku_lab.evaluation import tools as base
        from murdoku_lab.environment import vision as lab_vision

        import murdoku_lab
        lab = Path(os.environ["KIT_TEST_LAB_PATH"]).resolve()
        assert lab in Path(murdoku_lab.__file__).resolve().parents, murdoku_lab.__file__
        cls.base, cls.lab_vision, cls.M = base, lab_vision, M
        cls.data = Path(os.environ["KIT_TEST_DATA"])
        cls.rows = {}
        for line in (cls.data / SMOKE_FILE).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["query"]["prompt_uid"] in (TEXT_UID, VISION_UID):
                    cls.rows[row["query"]["prompt_uid"]] = row
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.mock_log = cls.root / "mock.jsonl"
        cls.mock = M.MockMPP1(QWEN, mock_vllm.Puzzles([str(cls.data / SMOKE_FILE)], str(cls.data)), log=str(cls.mock_log))
        cls.server = mock_vllm.Server(("127.0.0.1", 0), mock_vllm.make_handler(cls.mock))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = cls.root / "endpoint.json"
        cls.endpoint.write_text(json.dumps({"base_url": f"http://127.0.0.1:{cls.server.server_address[1]}/v1",
                                            "model": QWEN}))
        cls.config = mpp1.load_config(write_config(cls.root, frozen_config(4.0)))
        cls.text_calls, cls.text_calls_source = real_or_stub()
        cls.saved_tc = mpp1._TC
        mpp1._TC = cls.text_calls
        cls.env = {"MODEL": QWEN, "REVISION": QWEN_REV, "PARALLEL": "1"}
        cls.count = 0

    @classmethod
    def tearDownClass(cls):
        mpp1.uninstall()
        mpp1._TC = cls.saved_tc
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def run_episode(self, uid, style, turns=4):
        mpp1.uninstall()
        view = "vision" if uid == VISION_UID else "text"
        mpp1.install(self.config, view=view, environ=self.env)
        self.mock.style = style
        with self.mock.lock:
            self.mock.turns.clear()
        type(self).count += 1
        out = self.root / f"run{self.count}-{style}-{view}"
        out.mkdir()
        query = out / "query.jsonl"
        query.write_text(json.dumps(self.rows[uid]) + "\n")
        args = self.base.p.parse_args([
            "--endpoint", str(self.endpoint), "--input", str(query), "--out", str(out), "--parallel", "1",
            "--turns", str(turns), "--tokens", "81920", "--context", "131072", "--context-clear",
            "--clear-trigger", "49152", "--clear-target", "32768", "--generation-limit", "300000",
            "--request-timeout", "60", "--thinking", "--context-feedback", "--workspace", "--seed", "42",
            "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0", "--presence-penalty", "1.5",
            "--repetition-penalty", "1.0", "--asset-root", str(self.data)])
        record = self.rows[uid]["query"]
        st = mpp1.EpisodeState(uid, view, turns_limit=turns, action_budget=2 * turns,
                               system_prompt=record["messages"][0]["content"], schemas=record["tool_schemas"],
                               log_path=out / f"{uid}.mpp1.jsonl", config_sha256=self.config["_sha256"])
        renders = []
        original_render = self.lab_vision.IllustratedMurdokuEnvironment.render_png

        def no_render(env, **kwargs):
            renders.append(kwargs)
            return original_render(env, **kwargs)

        async def go():
            with mpp1.episode(st):
                await self.base.main(args)

        with mock.patch.object(self.lab_vision.IllustratedMurdokuEnvironment, "render_png", no_render), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                asyncio.run(go())
            finally:
                summary = mpp1.finalize_record(out, uid, st, self.config)
        result = json.loads((out / f"{uid}.json").read_text())
        events = [json.loads(line) for line in (out / f"{uid}.mpp1.jsonl").read_text().splitlines()]
        self.assertEqual(renders, [], "a static-frame episode rendered a frame")
        self.assertFalse([e for e in events if e.get("status") not in (200, None)], "HTTP errors in mpp1.jsonl")
        return result, summary, events, st

    def solved(self, result):
        return bool((result["result"].get("score") or {}).get("solved"))

    def test_styles_on_text_and_vision_rows(self):
        for uid in (TEXT_UID, VISION_UID):
            for style in ("native", "fallback", "think_in_content", "unclosed_think"):
                with self.subTest(uid=uid, style=style):
                    result, summary, events, st = self.run_episode(uid, style, turns=50)
                    self.assertEqual(result["result"]["termination"], "terminal", result["result"])
                    self.assertTrue(self.solved(result), result["result"])
                    self.assertEqual(summary["termination"], "terminal")
                    self.assertEqual(result["result"]["mpp1"]["termination_raw"], "terminal")
                    totals = summary["totals"]
                    if style == "fallback":
                        self.assertGreaterEqual(totals["turns_fallback"], 3)
                        self.assertEqual(totals["native_calls"], 0)
                        self.assertTrue(all(c["id"].startswith("mpp1fb_") for e in result["events"]
                                            for c in e["tool_calls"]))
                    else:
                        self.assertEqual(totals["fallback_calls"], 0)
                        self.assertGreater(totals["native_calls"], 0)
                    if style == "think_in_content":
                        self.assertGreaterEqual(totals["think_kinds"]["closed"], 3)
                        self.assertEqual(result["events"][0]["text"], "Calling the tools now.")
                    if style == "unclosed_think":
                        self.assertGreaterEqual(totals["think_kinds"]["unclosed"], 3)
                    chats = [e for e in events if e["kind"] == "chat"]
                    self.assertTrue(all(e["addendum_position"] == "after_system_prompt" for e in chats))
                    if uid == VISION_UID:
                        board = result["events"][0]["observations"][0]
                        self.assertTrue(board["observations"][0].startswith("Board image unchanged"), board)
                        self.assertNotIn("image_request", board)
                        self.assertIsNotNone(summary["first_image_sha256"])
                        later = result["events"][1]["observations"][-1]["observations"][0]
                        self.assertIn("Placed: ", later)
                        self.assertNotIn("nobody yet", later)
                    else:
                        self.assertIsNone(summary["first_image_sha256"])

    def test_never_solving_styles(self):
        for uid in (TEXT_UID, VISION_UID):
            for style, counter in (("call_in_reasoning", "call_in_reasoning"), ("invalid_literal", "fallback_rejected")):
                with self.subTest(uid=uid, style=style):
                    result, summary, events, st = self.run_episode(uid, style)
                    self.assertFalse(self.solved(result))
                    self.assertEqual(result["result"]["termination"], "turn_limit")
                    self.assertGreaterEqual(summary["totals"][counter], 4)
                    self.assertEqual(summary["actions_used"], 0)
                    self.assertEqual(summary["totals"]["feedback"], {style if style == "call_in_reasoning"
                                                                     else "fallback_rejected": 4})
                    self.assertIsNotNone(result["result"]["score"])

    def test_flood_ends_as_action_limit(self):
        for uid in (TEXT_UID, VISION_UID):
            with self.subTest(uid=uid):
                result, summary, events, st = self.run_episode(uid, "flood", turns=4)
                self.assertEqual(result["result"]["termination"], "action_limit")
                self.assertEqual(result["result"]["mpp1"]["termination_raw"], "immutable_context_overflow")
                self.assertIsNotNone(result["result"]["score"])
                self.assertEqual((summary["actions_used"], summary["stop_reason"]), (8, "action_limit"))
                self.assertEqual(summary["totals"]["dropped_action_budget"], 52)
                self.assertEqual(result["result"]["context_clears"], 0)
                self.assertFalse([e for e in result["context_events"] if e["before_tokens"] == mpp1.STOP_COUNT])
                clears = [e for e in result.get("feedback_events") or [] if e.get("type") == "clear"]
                self.assertEqual(len(clears), result["result"]["context_clears"])
                self.assertTrue(any(e.get("forced") == "stop" for e in events))
                self.assertEqual(result["result"]["turns"], 1)

    def test_text_precheck_and_static_board_text(self):
        from murdoku_lab.environment.vision import environment_for
        mpp1.uninstall()
        mpp1.install(self.config, view="text", environ=self.env)
        record = self.rows[TEXT_UID]["query"]
        bad = {"tool": "murdoku", "arguments": {"action": "submit", "placements": {"A": "4c"}, "murderer": "A"}}

        async def go(active):
            env = environment_for(record)
            await env.start()
            try:
                if active:
                    with mpp1.episode(state()):
                        with self.assertRaises(ValueError):
                            await env.step(copy.deepcopy(bad))
                    return env.done
                await env.step(copy.deepcopy(bad))
                return env.done
            finally:
                await env.close()

        self.assertFalse(asyncio.run(go(True)))  # rejected before mutation, episode goes on
        self.assertTrue(asyncio.run(go(False)))  # without an episode: the lab's own behaviour (it submits)
        vision = self.rows[VISION_UID]["query"]

        async def board():
            env = environment_for(vision)
            await env.start()
            try:
                with mpp1.episode(state()):
                    first = await env.step({"tool": "murdoku", "arguments": {"action": "board"}})
                    person = env.pad.case.characters[0]
                    await env.step({"tool": "murdoku", "arguments": {"action": "place", "person": person, "cell": "a1"}})
                    await env.step({"tool": "murdoku", "arguments": {"action": "mark", "person": person, "cell": "b2 a3"}})
                    second = await env.step({"tool": "murdoku", "arguments": {"action": "board"}})
                    with self.assertRaises(ValueError):
                        await env.step({"tool": "murdoku", "arguments": {"action": "board", "cell": "a1"}})
                outside = await env.step({"tool": "murdoku", "arguments": {"action": "board"}})
                return first, second, outside, env.pad.theme.name(person)
            finally:
                await env.close()

        first, second, outside, name = asyncio.run(board())
        self.assertEqual(first["observations"][0], "Board image unchanged; it does not show placements or marks.\n"
                                                   "Placed: nobody yet\nMarks: none")
        self.assertEqual(second["observations"][0].splitlines()[1:], [f"Placed: {name}=a1", f"Marks: {name}: b2 a3"])
        self.assertIn("image_request", outside)  # without an episode the lab returns an image request


if __name__ == "__main__":
    unittest.main()
