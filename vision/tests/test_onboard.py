"""Tests of onboard.py: the live G2/G3 preflight, snapshot_info and the offline G1-G6 check.

Standard library only. run_live runs against an in-test fake server and against tests/mock_vllm.py
in-process; the edge-whitespace trim is vision_bench._trim_image_messages, taken from the source of
vision_bench.py (which imports the lab at import time, so the module itself is not imported). One
test also uses the lab's model_inputs on a published smoke9 row; it skips without murdoku_lab and
KIT_TEST_DATA.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from unittest import mock

KIT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(TESTS))
import image_tokens  # noqa: E402
import mock_vllm  # noqa: E402
import png_util  # noqa: E402
import onboard  # noqa: E402

try:
    import murdoku_lab  # noqa: F401
    HAVE_LAB = True
except ImportError:
    HAVE_LAB = False
DATA = Path(os.environ.get("KIT_TEST_DATA", "/nonexistent"))
SMOKE9 = DATA / "validation.smoke9.both.jsonl"
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
KEY = f"{MODEL}@{REVISION}"
COMMIT = "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd"
CARD_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0, "presence_penalty": 1.5,
                 "repetition_penalty": 1, "source": "model card"}
FONTS = {"DejaVuSans.ttf": "a" * 64, "DejaVuSans-Bold.ttf": "b" * 64}


def vision_trim():
    """vision_bench._trim_image_messages (and its helper) compiled from vision_bench.py's source."""
    tree = ast.parse((KIT / "vision_bench.py").read_text(encoding="utf-8"))
    wanted = [node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name in ("_strip_text_edges", "_trim_image_messages")]
    namespace = {"copy": copy}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "vision_bench.py", "exec"), namespace)
    return namespace["_trim_image_messages"]


TRIM = vision_trim()


def config(**overrides):
    out = {"schema": "kit.protocol/1", "protocol": "mpp1", "bench_version": "msb-2.0", "prompt_version": "prompt_v2",
           "frames": "static", "render": {"style": "fluent", "scale_s": 1.3},
           "sampling": {"default": dict(onboard.NEUTRAL_SAMPLING),
                        "models": {KEY: dict(CARD_SAMPLING, image_expect={"kind": "qwen_formula"})}},
           "pause_audit": {"call_in_reasoning": 0.05, "empty_content_with_reasoning": 0.20, "unknown_tool": 0.05,
                           "wall_cap": 0}}
    out.update(overrides)
    return out


def local_inputs(record, asset_root):
    """The lab's model_inputs for these synthetic rows: relative image paths become data URLs."""
    messages = copy.deepcopy(record["messages"])
    for message in messages:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == "image_url" and not part["image_url"]["url"].startswith("data:"):
                    data = (Path(asset_root) / part["image_url"]["url"]).read_bytes()
                    part["image_url"]["url"] = "data:image/png;base64," + base64.b64encode(data).decode()
    return {"messages": messages, "tools": [{"type": "function", "function": s} for s in record["tool_schemas"]]}


def vision_record(uid="c1-vision", image="images/c1.png"):
    return {"prompt_uid": uid, "murdoku_observation": "vision",
            "messages": [{"role": "system", "content": "Solve the puzzle. The board is an image."},
                         {"role": "user", "content": [{"type": "text", "text": "Title\nCLUES\n1: Ann is north.\n"},
                                                      {"type": "image_url", "image_url": {"url": image}}]}],
            "tool_schemas": [{"name": "murdoku", "parameters": {"type": "object"}},
                             {"name": "case_note", "parameters": {"type": "object"}}]}


def text_record(uid="c1"):
    return {"prompt_uid": uid, "murdoku_observation": "text",
            "messages": [{"role": "system", "content": "Solve the puzzle."},
                         {"role": "user", "content": "Title\nCLUES\n1: Ann is north.\n"}],
            "tool_schemas": [{"name": "murdoku", "parameters": {"type": "object"}}]}


# ----------------------------------------------------------------------------- fake server

class Fake:
    """A vLLM stand-in counting like tests/mock_vllm.py, with knobs for the failure cases."""

    def __init__(self, model="served", image="formula", drift=0, prompt_offset=0, fail_tool_chat=False,
                 fixed=280, cap=250):
        self.model, self.image, self.drift, self.prompt_offset = model, image, drift, prompt_offset
        self.fail_tool_chat, self.fixed, self.cap = fail_tool_chat, fixed, cap
        self.log, self.lock, self.calls = [], threading.Lock(), 0

    def image_tokens(self, w, h):
        formula = image_tokens.formula_tokens(w, h)
        return {"formula": formula, "fixed": self.fixed, "cap": min(formula, self.cap)}[self.image]

    def count(self, payload):
        total = mock_vllm.count_tokens(payload)
        for part in mock_vllm._image_parts(payload.get("messages") or []):
            w, h = image_tokens.png_size(image_tokens.data_url_bytes(part["image_url"]["url"]))
            total += self.image_tokens(w, h) - image_tokens.formula_tokens(w, h)
        return total

    def handle(self, path, payload):
        messages = payload.get("messages") or []
        with self.lock:
            self.calls += 1
            n = self.calls
            self.log.append({"path": path, "n_messages": len(messages), "payload": payload})
        if payload.get("model") != self.model:
            return 404, {"error": "no such model"}
        if path == "/tokenize":
            return 200, {"count": self.count(payload) + (self.drift if n % 2 == 0 else 0)}
        if self.fail_tool_chat and any(m.get("role") == "tool" for m in messages):
            return 400, {"error": "tool messages rejected"}
        prompt = self.count(payload) + self.prompt_offset
        return 200, {"choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "length"}],
                     "usage": {"prompt_tokens": prompt, "completion_tokens": 1}}


class _Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(fake):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            path = "/tokenize" if self.path == "/tokenize" else "/chat"
            status, body = fake.handle(path, payload)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = _Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class LiveBase(unittest.TestCase):
    """A temp shard with one screenshot row (520 x 780, the 1.3x render of a 400 x 600 board)."""

    size = (520, 780)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "images").mkdir()
        (self.tmp / "images" / "c1.png").write_bytes(onboard.white_png(*self.size))
        self.record = vision_record()
        self.input = self.tmp / "shard.jsonl"
        self.input.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
        self.attempt = self.tmp / "shard" / "attempts" / "c1-vision"
        self.attempt.mkdir(parents=True)
        self.export = self.tmp / "export"
        self.environ = {"MODEL": MODEL, "REVISION": REVISION, "INPUT": str(self.input),
                        "KIT_ONBOARD_EXTRA_SIZES": "[[400, 600]]", "KIT_ONBOARD_EXPORT": str(self.export)}
        self.servers = []

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def start(self, fake=None, server=None):
        if server is None:
            fake = fake or Fake()
            server = serve(fake)
        self.servers.append(server)
        endpoint = self.tmp / "endpoint.json"
        endpoint.write_text(json.dumps({"base_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
                                        "model": fake.model if fake else MODEL}))
        return types.SimpleNamespace(endpoint=str(endpoint), input=str(self.input), asset_root=str(self.tmp),
                                     out=str(self.attempt), seed=42, request_timeout=30)

    def live(self, args, record=None, cfg=None, transform=lambda m: m, **kw):
        kw.setdefault("inputs", local_inputs)
        kw.setdefault("trim", TRIM)
        kw.setdefault("environ", self.environ)
        return asyncio.run(onboard.run_live(args, record or self.record, cfg or config(), transform=transform, **kw))


# ----------------------------------------------------------------------------- run_live

class RunLiveTest(LiveBase):
    def test_structures_counts_and_image_table(self):
        fake = Fake()
        report, expected = self.live(self.start(fake))
        self.assertTrue(report["ok"], report["g2"]["problems"] + report["g3"]["problems"] + report["errors"])
        self.assertEqual(report["schema"], "kit.onboard-live/1")
        self.assertEqual([s["name"] for s in report["structures"]], ["S1", "S2", "S3", "S4"])
        self.assertEqual([s["n_messages"] for s in report["structures"]], [2, 4, 6, 8])
        self.assertEqual(report["structures"][1]["roles"], ["system", "user", "assistant", "tool"])
        self.assertEqual(report["structures"][2]["roles"][-1], "user")
        for entry in report["structures"]:
            self.assertTrue(entry["repeat_equal"] and entry["tokenize_equals_prompt"])
            self.assertEqual(entry["n_images"], 1)
        # 4 structures x (2 /tokenize + 1 chat), then 2 sizes x 2 rounds x 2 /tokenize
        paths = [e["path"] for e in fake.log]
        self.assertEqual(paths[:12], ["/tokenize", "/tokenize", "/chat"] * 4)
        self.assertEqual(paths[12:], ["/tokenize"] * 8)
        chat = fake.log[2]["payload"]
        self.assertEqual(chat["max_tokens"], 1)
        self.assertEqual(chat["seed"], 42)
        self.assertEqual(chat["chat_template_kwargs"], {"enable_thinking": True, "preserve_thinking": False})
        for key in onboard.SAMPLING_KEYS:
            self.assertEqual(chat[key], CARD_SAMPLING[key])
        self.assertEqual(expected, {(520, 780): image_tokens.formula_tokens(520, 780),
                                    (400, 600): image_tokens.formula_tokens(400, 600)})
        table = json.loads((self.attempt.parent / "image_tokens_by_size.json").read_text())
        self.assertEqual(table["schema"], "kit.image-tokens-by-size/1")
        self.assertEqual(table["source"], "measured")
        self.assertEqual(sorted(map(tuple, table["tokens"])), sorted((w, h, n) for (w, h), n in expected.items()))
        self.assertEqual((self.export / "image_tokens_by_size.json").read_text(),
                         (self.attempt.parent / "image_tokens_by_size.json").read_text())
        rows = {row["size"]: row for row in table["sizes"]}
        self.assertEqual(rows["520x780"]["origin"], "shard")
        self.assertEqual(rows["400x600"]["origin"], "extra")
        self.assertEqual(rows["520x780"]["reference_1x"], "400x600")
        self.assertFalse(rows["520x780"]["saturated"])
        self.assertTrue(table["expectation"]["settings_effective"])
        self.assertEqual(rows["520x780"]["text_trimmed"], [{"message": 1, "chars": 1}])

    def test_transform_applied_to_every_request(self):
        fake = Fake()
        seen = []

        def strip(messages):
            seen.append(len(messages))
            out = copy.deepcopy(messages)
            for message in out:
                message.pop("_mpp1", None)
                message.pop("reasoning", None)
            return out

        report, _ = self.live(self.start(fake), transform=strip)
        self.assertTrue(report["ok"])
        self.assertEqual(seen[:4], [2, 4, 6, 8])
        self.assertEqual(len(seen), 4 + 2 * 2 * 2)
        for entry in fake.log:
            for message in entry["payload"].get("messages") or []:
                self.assertNotIn("_mpp1", message)
                self.assertNotIn("reasoning", message)

    def test_identity_transform_sends_the_raw_structures(self):
        fake = Fake()
        self.live(self.start(fake))
        s4 = [e for e in fake.log if e["path"] == "/chat"][3]["payload"]["messages"]
        self.assertEqual(s4[-2]["_mpp1"]["fallback_ids"], ["mpp1fb_3_0"])
        self.assertEqual(s4[-2]["content"], 'murdoku(action="board")')
        self.assertTrue(s4[5]["content"].startswith("Tool result: "))

    def test_without_trim_the_whitespace_counts_as_image(self):
        report, _ = self.live(self.start(Fake()), trim=lambda m: (copy.deepcopy(m), []))
        self.assertFalse(report["ok"])
        self.assertTrue(any("Qwen formula" in p for p in report["g3"]["problems"]), report["g3"])

    def test_repeat_inequality_fails_g3(self):
        report, _ = self.live(self.start(Fake(drift=1)))
        self.assertFalse(report["ok"])
        self.assertTrue(report["g2"]["ok"])
        self.assertTrue(any("repeated" in p for p in report["g3"]["problems"]))

    def test_tokenize_differs_from_prompt_tokens(self):
        report, _ = self.live(self.start(Fake(prompt_offset=3)))
        self.assertFalse(report["g3"]["ok"])
        self.assertTrue(any("!= chat prompt_tokens" in p for p in report["g3"]["problems"]))

    def test_http_error_fails_g2(self):
        report, _ = self.live(self.start(Fake(fail_tool_chat=True)))
        self.assertFalse(report["g2"]["ok"])
        self.assertFalse(report["ok"])
        self.assertTrue(any(p.startswith("S2 chat: status 400") for p in report["g2"]["problems"]))

    def test_unreachable_endpoint_is_reported(self):
        args = self.start(Fake())
        Path(args.endpoint).write_text(json.dumps({"base_url": "http://127.0.0.1:9/v1", "model": "served"}))
        report, expected = self.live(args)
        self.assertFalse(report["g2"]["ok"])
        self.assertEqual(expected, {})

    def test_fixed_expectation_fails_when_the_server_ignores_the_setting(self):
        cfg = config()
        cfg["sampling"]["models"][KEY]["image_expect"] = {"kind": "fixed", "tokens": 1120}
        report, _ = self.live(self.start(Fake()), cfg=cfg, snapshot={"patch_px": 56})
        self.assertFalse(report["g3"]["ok"])
        self.assertTrue(any("fixed count is 1120" in p for p in report["g3"]["problems"]))
        self.assertFalse(report["image_tokens"]["expectation"]["settings_effective"])

    def test_fixed_processor_reports_effective_scale(self):
        cfg = config()
        cfg["sampling"]["models"][KEY]["image_expect"] = {"kind": "fixed", "tokens": 280}
        report, expected = self.live(self.start(Fake(image="fixed", fixed=280)), cfg=cfg, snapshot={"patch_px": 56})
        self.assertTrue(report["ok"], report["g3"])
        self.assertEqual(set(expected.values()), {280})
        rows = {row["size"]: row for row in report["image_tokens"]["sizes"]}
        self.assertIsNone(rows["520x780"]["saturated"])  # never for fixed-token processors
        self.assertAlmostEqual(rows["520x780"]["effective_scale"], (280 * 56 * 56 / (520 * 780)) ** 0.5, places=3)

    def test_min_tokens_expectation(self):
        # Gemma 4: max_soft_tokens 1120 requested; a server stuck at the 280 default fails G3
        cfg = config()
        cfg["sampling"]["models"][KEY]["image_expect"] = {"kind": "min_tokens", "tokens": 281}
        report, _ = self.live(self.start(Fake(image="fixed", fixed=280)), cfg=cfg, snapshot={"patch_px": 48})
        self.assertFalse(report["g3"]["ok"])
        self.assertTrue(any("fewer than the configured minimum 281" in p for p in report["g3"]["problems"]))
        self.assertFalse(report["image_tokens"]["expectation"]["settings_effective"])
        report, expected = self.live(self.start(Fake(image="fixed", fixed=560)), cfg=cfg, snapshot={"patch_px": 48})
        self.assertTrue(report["ok"], report["g3"])
        self.assertEqual(set(expected.values()), {560})
        rows = {row["size"]: row for row in report["image_tokens"]["sizes"]}
        self.assertAlmostEqual(rows["520x780"]["effective_scale"], (560 * 48 * 48 / (520 * 780)) ** 0.5, places=3)
        cfg["sampling"]["models"][KEY]["image_expect"] = {"kind": "min_tokens", "tokens": 281, "max_tokens": 500}
        report, _ = self.live(self.start(Fake(image="fixed", fixed=560)), cfg=cfg, snapshot={"patch_px": 48})
        self.assertTrue(any("more than the configured maximum 500" in p for p in report["g3"]["problems"]))
        problems, _ = onboard.judge_images([], {"kind": "min_tokens"}, 1.3)
        self.assertIn("image_expect min_tokens needs an integer tokens", problems)

    def test_saturation_is_flagged_not_failed(self):
        cfg = config()
        del cfg["sampling"]["models"][KEY]["image_expect"]
        report, _ = self.live(self.start(Fake(image="cap", cap=250)), cfg=cfg)
        self.assertTrue(report["ok"], report["g3"])
        table = report["image_tokens"]
        self.assertEqual(table["expectation"]["kind"], "measured_only")
        self.assertIsNone(table["expectation"]["settings_effective"])
        self.assertEqual(table["expectation"]["saturated_sizes"], ["520x780"])

    def test_explicit_sizes(self):
        report, expected = self.live(self.start(Fake()), sizes=[(300, 450)], extra_sizes=[])
        self.assertTrue(report["ok"])
        self.assertEqual(list(expected), [(300, 450)])

    def test_bad_extra_sizes_are_errors(self):
        env = dict(self.environ, KIT_ONBOARD_EXTRA_SIZES="[[0, 5], [3]]")
        report, _ = self.live(self.start(Fake()), environ=env)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["errors"]), 2)

    def test_text_rows_have_no_images(self):
        fake = Fake()
        record = text_record()
        self.input.write_text(json.dumps(record) + "\n")
        report, expected = self.live(self.start(fake), record=record,
                                     inputs=lambda r, root: {"messages": copy.deepcopy(r["messages"])},
                                     trim=None)
        self.assertTrue(report["ok"], report)
        self.assertEqual(expected, {})
        self.assertIsNone(report["image_tokens"])
        self.assertEqual([s["n_images"] for s in report["structures"]], [0, 0, 0, 0])
        self.assertEqual(len(fake.log), 12)
        self.assertFalse((self.attempt.parent / "image_tokens_by_size.json").exists())

    def test_against_mock_vllm_in_process(self):
        empty = self.tmp / "no_queries.jsonl"
        empty.write_text("")
        server = mock_vllm.build_server(0, MODEL, [str(empty)], None)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        args = self.start(server=server)
        report, expected = self.live(args)
        self.assertTrue(report["ok"], report["g2"]["problems"] + report["g3"]["problems"])
        self.assertEqual(expected[(520, 780)], image_tokens.formula_tokens(520, 780))


@unittest.skipUnless(HAVE_LAB, "murdoku_lab is not importable (run with the lab venv)")
@unittest.skipUnless(SMOKE9.is_file(), "set KIT_TEST_DATA to a directory with validation.smoke9.both.jsonl")
class RunLiveLabTest(LiveBase):
    def test_published_row_with_the_lab_model_inputs(self):
        lab = os.environ.get("KIT_TEST_LAB_PATH")
        if lab:  # the pinned export, never the editable install of the working tree
            self.assertTrue(Path(murdoku_lab.__file__).resolve().is_relative_to(Path(lab).resolve()),
                            murdoku_lab.__file__)
        rows =[json.loads(line) for line in SMOKE9.read_text(encoding="utf-8").splitlines() if line.strip()]
        vision = [r.get("query", r) for r in rows if r.get("query", r).get("murdoku_observation") == "vision"][:2]
        self.input.write_text("".join(json.dumps(r) + "\n" for r in vision))
        empty = self.tmp / "no_queries.jsonl"
        empty.write_text("")
        server = mock_vllm.build_server(0, MODEL, [str(empty)], None)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        args = self.start(server=server)
        args.asset_root = str(DATA)
        report, expected = asyncio.run(onboard.run_live(args, vision[0], config(), transform=lambda m: m,
                                                        trim=TRIM, environ=dict(self.environ, INPUT=str(self.input))))
        self.assertTrue(report["ok"], report["g2"]["problems"] + report["g3"]["problems"] + report["errors"])
        for (w, h), tokens in expected.items():
            self.assertEqual(tokens, image_tokens.formula_tokens(w, h))
        self.assertIn((400, 600), expected)


# ----------------------------------------------------------------------------- snapshot_info

class SnapshotTest(unittest.TestCase):
    def snap(self, root, files):
        snap = Path(root) / "hub" / "models--Qwen--Qwen3.5-4B" / "snapshots" / REVISION
        snap.mkdir(parents=True)
        for name, text in files.items():
            (snap / name).write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")
        return snap

    def test_jinja_template_and_processor(self):
        with tempfile.TemporaryDirectory() as tmp:
            template = "{% for m in messages %}{{ m.content }}{% endfor %}"
            pre = {"image_processor_type": "Qwen2VLImageProcessorFast", "patch_size": 16, "merge_size": 2,
                   "min_pixels": 65536, "max_pixels": 16777216, "unrelated": 1}
            snap = self.snap(tmp, {"chat_template.jinja": template, "preprocessor_config.json": pre,
                                   "tokenizer_config.json": {"chat_template": "other"},
                                   "generation_config.json": {"temperature": 1.0, "top_k": 20}})
            info = onboard.snapshot_info(MODEL, REVISION, hf_home=tmp)
            self.assertEqual(info["snapshot_dir"], str(snap))
            self.assertEqual(info["chat_template_source"], "chat_template.jinja")
            self.assertEqual(info["chat_template_sha256"], hashlib.sha256(template.encode()).hexdigest())
            self.assertEqual(info["processor_class"], "Qwen2VLImageProcessorFast")
            self.assertEqual(info["pixel_limits"], {"min_pixels": 65536, "max_pixels": 16777216, "patch_size": 16,
                                                    "merge_size": 2})
            self.assertEqual(info["patch_px"], 32)
            self.assertEqual(info["preprocessor_config_sha256"],
                             hashlib.sha256((snap / "preprocessor_config.json").read_bytes()).hexdigest())
            self.assertEqual(info["generation_config"], {"temperature": 1.0, "top_k": 20})
            self.assertIsNone(info["error"])

    def test_processor_config_image_processor(self):
        # Gemma 4 and Pixtral repositories have no preprocessor_config.json (checked on 10-25 at the pinned revisions)
        gemma = {"image_processor": {"image_processor_type": "Gemma4ImageProcessor", "max_soft_tokens": 280,
                                     "patch_size": 16, "pooling_kernel_size": 3, "image_seq_length": 280},
                 "processor_class": "Gemma4Processor"}
        pixtral = {"image_processor": {"image_processor_type": "PixtralImageProcessorFast", "patch_size": 14,
                                       "size": {"longest_edge": 1540}},
                   "patch_size": 14, "processor_class": "PixtralProcessor", "spatial_merge_size": 2}
        for body, limits, patch_px, klass in (
                (gemma, {"max_soft_tokens": 280, "patch_size": 16, "pooling_kernel_size": 3, "image_seq_length": 280},
                 48, "Gemma4ImageProcessor"),
                (pixtral, {"size": {"longest_edge": 1540}, "patch_size": 14}, 28, "PixtralImageProcessorFast")):
            with tempfile.TemporaryDirectory() as tmp:
                snap = self.snap(tmp, {"chat_template.jinja": "T", "processor_config.json": body})
                info = onboard.snapshot_info(MODEL, REVISION, hf_home=tmp)
                self.assertEqual(info["pixel_limits"], limits)
                self.assertEqual(info["patch_px"], patch_px)
                self.assertEqual(info["processor_class"], klass)
                self.assertEqual(info["preprocessor_config_source"], "processor_config.json:image_processor")
                self.assertEqual(info["preprocessor_config_sha256"],
                                 hashlib.sha256((snap / "processor_config.json").read_bytes()).hexdigest())

    def test_tokenizer_config_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.snap(tmp, {"tokenizer_config.json": {"chat_template": "T", "processor_class": "Gemma3Processor"}})
            info = onboard.snapshot_info(MODEL, REVISION, hf_home=tmp)
            self.assertEqual(info["chat_template_source"], "tokenizer_config.json")
            self.assertEqual(info["chat_template_sha256"], hashlib.sha256(b"T").hexdigest())
            self.assertEqual(info["processor_class"], "Gemma3Processor")
            self.assertIsNone(info["pixel_limits"])

    def test_named_template_list_and_hf_home_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            templates = [{"name": "default", "template": "A"}, {"name": "tool_use", "template": "B"}]
            self.snap(tmp, {"tokenizer_config.json": {"chat_template": templates}})
            with mock.patch.dict(os.environ, {"HF_HOME": tmp}):
                os.environ.pop("HF_HUB_CACHE", None)
                info = onboard.snapshot_info(MODEL, REVISION)
            self.assertEqual(info["chat_template_source"], "tokenizer_config.json (list)")
            self.assertEqual(info["chat_template_sha256"],
                             hashlib.sha256(onboard.canonical_json(templates).encode()).hexdigest())

    def test_missing_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = onboard.snapshot_info(MODEL, REVISION, hf_home=tmp)
            self.assertIsNone(info["snapshot_dir"])
            self.assertIsNone(info["chat_template_sha256"])
            self.assertIn("no snapshot", info["error"])


# ----------------------------------------------------------------------------- offline check

def call(i, name, **arguments):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


BOARD_OBS = {"done": False, "observations": [onboard.STATIC_BOARD_TEXT]}


def episode(uid, *, solved=True, termination="terminal", tokens=1200, seconds=60.0, prompts=(100, 300, 500),
            calls=None):
    calls = calls or [[call(0, "murdoku", action="board")],
                      [call(1, "murdoku", action="place", person="A", cell="a1")],
                      [call(2, "murdoku", action="submit")]]
    events = []
    for turn, (turn_calls, prompt) in enumerate(zip(calls, prompts)):
        obs = ([{"done": True, "reward": 1.0 if solved else 0.0, "score": {"solved": solved}}]
               if turn == len(calls) - 1 and termination == "terminal" else [BOARD_OBS] * len(turn_calls))
        events.append({"turn": turn, "text": "", "reasoning": "think", "tool_calls": turn_calls,
                       "observation": obs[-1], "observations": obs,
                       "usage": {"prompt_tokens": prompt, "completion_tokens": 40}, "finish_reason": "tool_calls"})
    result = {"case_id": uid, "reward": (1.0 if solved else 0.0), "termination": termination, "turns": len(events),
              "generated_tokens": tokens, "seconds": seconds, "score": {"solved": solved} if termination == "terminal" else None,
              "submit_turn": len(events) if termination == "terminal" else None, "context_clears": 0}
    return {"result": result, "events": events, "context_events": []}


def tokenize_log(prompts=(100, 300, 500)):
    lines, seq = [], 0
    for turn, count in enumerate(prompts):
        for kind, extra in (("tokenize", {"count": count}), ("chat", {"prompt_tokens": count, "finish_reason": "tool_calls"})):
            seq += 1
            lines.append(dict({"schema": "kit.tokenize/1", "seq": seq, "kind": kind, "turn": turn, "status": 200,
                               "latency_s": 0.01}, **extra))
    return lines


def mpp1_log(prompts=(100, 300, 500), call_in_reasoning=(), empty=(), fallback=(), first_image=None):
    lines = []
    for turn, count in enumerate(prompts):
        lines.append({"schema": "kit.mpp1-event/1", "kind": "tokenize", "turn": turn, "ref": count - 5,
                      "model": count, "returned": count - 5, "forced": "none"})
        lines.append({"schema": "kit.mpp1-event/1", "kind": "chat", "turn": turn, "status": 200,
                      "model_count": count, "ref_count": count - 5, "finish_reason": "tool_calls",
                      "think_kind": "none", "native_calls": 0 if turn in fallback else 1,
                      "fallback_calls": 1 if turn in fallback else 0, "fallback_rejected": [],
                      "call_in_reasoning": 1 if turn in call_in_reasoning else 0,
                      "empty_content_with_reasoning": turn in empty, "near_misses": {},
                      "dropped_action_budget": 0, "first_image_sha256": first_image if turn == 0 else None})
    return lines


def live_report(size=(52, 78), tokens=66, **overrides):
    structures = []
    for i, name in enumerate(("S1", "S2", "S3", "S4")):
        count = 1000 + 50 * i
        structures.append({"name": name, "n_messages": 2 + 2 * i,
                           "tokenize": [{"status": 200, "count": count, "error": None}] * 2,
                           "chat": {"status": 200, "prompt_tokens": count, "finish_reason": "length", "error": None},
                           "repeat_equal": True, "tokenize_equals_prompt": True})
    table = {"schema": "kit.image-tokens-by-size/1", "source": "measured",
             "expectation": {"kind": "qwen_formula", "settings_effective": True, "saturated_sizes": []},
             "tokens": [[size[0], size[1], tokens]],
             "sizes": [{"size": f"{size[0]}x{size[1]}", "w": size[0], "h": size[1], "origin": "shard",
                        "measurements": [{"tokens": tokens}, {"tokens": tokens}], "tokens": tokens}]}
    out = {"schema": "kit.onboard-live/1", "ok": True, "view": "vision", "structures": structures,
           "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False},
           "lab": {"commit": COMMIT, "source": "stamp", "dirty": False},
           "g2": {"ok": True, "problems": []}, "g3": {"ok": True, "problems": []}, "image_tokens": table, "errors": []}
    out.update(overrides)
    return out


def card(**overrides):
    out = {field: None for field in onboard.CARD_FIELDS}
    out.update({"model": MODEL, "revision": REVISION, "served_by": "vllm", "vllm_version": "0.31.0",
                "served_args_sha256": "1" * 64, "chat_template_sha256": "2" * 64, "reasoning_parser": "qwen3",
                "tool_parser": "qwen3_xml", "adapter": "none", "dropped_fields": [], "length_oracle": "/tokenize",
                "ref_tokenizer_sha": "3" * 64, "thinking_mode_declared": "on", "history_reasoning_exception": [],
                "processor_class": "Qwen2VLImageProcessorFast", "pixel_limits": {"max_pixels": 16777216},
                "mm_processor_kwargs": None, "sampling": dict(CARD_SAMPLING), "gpu_class": "H100", "tp": 1,
                "max_concurrency": 8, "server_shared": False, "cpu_pinning": {"method": "unavailable"},
                "protocol": "mpp1", "bench_version": "msb-2.0", "prompt_version": "prompt_v2",
                "budgets": {"turns": 50, "actions": 100}, "frames": "static", "render_scale": 1.3,
                "dataset_sha256": "4" * 64, "seed": 42, "comparability_key": "5" * 64})
    out.update(overrides)
    return out


class Tree:
    """A synthetic MPP-1 results tree: config, receipt, rows, shards, gold and parser self-tests."""

    def __init__(self, root, cases=("aa", "bb"), view="vision"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.view = view
        self.cases = list(cases)
        self.config_path = self.root / "mpp1.json"
        self.config_path.write_text(json.dumps(config()), encoding="utf-8")
        self.config_sha = hashlib.sha256(self.config_path.read_bytes()).hexdigest()
        self.assets = self.root / "vision"
        (self.assets / "images").mkdir(parents=True)
        items = []
        self.png = {}
        for case in self.cases:
            pixels = bytearray(b"\xff" * (52 * 78 * 3))
            pixels[:len(case)] = case.encode()  # one distinct pixel run per case
            data = png_util.encode(52, 78, 8, 2, bytes(pixels))
            path = f"images/{case}-fluent-s130.png"
            (self.assets / path).write_bytes(data)
            self.png[case] = hashlib.sha256(data).hexdigest()
            items.append({"item_id": f"e6-{case}", "content_hash": case, "size": "6x6", "tier": "E", "style": "fluent",
                          "scale_s": 1.3, "png_w": 52, "png_h": 78, "png_sha256": self.png[case], "path": path})
        self.receipt_path = self.assets / "render_receipt.json"
        receipt = {"schema": "msb.render-receipt/1", "style": "fluent", "scale_s": 1.3, "resvg_version": "2.6.2",
                   "font_sha256": FONTS, "lab_commit": COMMIT, "created_at": "2026-10-25T16:00:00+00:00",
                   "items": items}
        self.receipt_path.write_text(json.dumps(receipt))
        self.receipt_sha = hashlib.sha256(self.receipt_path.read_bytes()).hexdigest()
        self.receipt_content = onboard.receipt_content_sha256(receipt)
        self.gold = self.root / "gold_selftest.json"
        self.gold.write_text(json.dumps({"schema": "msb.gold-selftest/1", "ok": True, "rows": 2, "view": view}))
        self.parser = self.root / "parser_selftest.json"
        self.parser.write_text(json.dumps({"schema": "msb.p0b-parser-selftest/1", "ok": True}))
        self.results = self.root / "results"

    def query(self, case):
        msb = {"set": "dev-e6", "item_id": f"e6-{case}", "tier": "E", "role": "smoke", "set_sha256": "4" * 64}
        if self.view == "text":
            q = text_record(case)
            q["msb"] = msb
            return q
        q = vision_record(f"{case}-vision", f"images/{case}-fluent-s130.png")
        q["image_assets"] = [{"path": f"images/{case}-fluent-s130.png", "sha256": self.png[case]}]
        q["msb"] = dict(msb, scale_s=1.3, render_receipt_sha256=self.receipt_sha,
                        receipt_content_sha256=self.receipt_content)
        return q

    def uid(self, case):
        return case if self.view == "text" else f"{case}-vision"

    def shard(self, name="shard-0", cases=None, run="qwen3.5-4b-think.mpp1.dev-onboard", card_overrides=None,
              live=None, lab=COMMIT):
        cases = self.cases if cases is None else cases
        directory = self.results / run / name
        attempts = directory / "attempts"
        attempts.mkdir(parents=True)
        input_path = directory.parent / f"{name}.input.jsonl"
        input_path.write_text("".join(json.dumps(self.query(c)) + "\n" for c in cases))
        bench = "mpp1_vision_bench" if self.view == "vision" else "mpp1_text_bench"
        manifest = {"run_name": run, "profile": "mpp1", "input": str(input_path), "asset_root": str(self.assets),
                    "bench_module": bench, "gpu": "NVIDIA H100 80GB HBM3", "started_at": "2026-10-25T16:00:00+00:00",
                    "versions": {"murdoku_lab": lab}}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "done.json").write_text(json.dumps({"exit_status": 0}))
        body = card(config_sha256=self.config_sha,
                    receipt_sha256=self.receipt_content if self.view == "vision" else None,
                    render_receipt_file_sha256=self.receipt_sha if self.view == "vision" else None,
                    **(card_overrides or {}))
        body.pop("card_sha256", None)
        body["card_sha256"] = hashlib.sha256(onboard.canonical_json(body).encode()).hexdigest()
        (directory / "protocol_card.json").write_text(json.dumps(body))
        pre = live if live is not None else live_report(view=self.view)
        if self.view == "text" and live is None:
            pre["image_tokens"] = None
        (attempts / "mpp1_preflight.json").write_text(json.dumps(pre))
        for case in cases:
            self.episode(directory, case)
        return directory

    def episode(self, directory, case, record=None, mpp1=None, tokenize=None, side=None):
        uid = self.uid(case)
        folder = directory / "attempts" / uid
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{uid}.json").write_text(json.dumps(record or episode(uid)))
        first = self.png.get(case) if self.view == "vision" else None
        (folder / f"{uid}.mpp1.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in (mpp1 or mpp1_log(first_image=first))))
        sidecar = {"schema": "kit.mpp1-episode/1", "stop_reason": None,
                   "first_image_sha256": self.png.get(case) if self.view == "vision" else None}
        sidecar.update(side or {})
        (folder / f"{uid}.mpp1.json").write_text(json.dumps(sidecar))
        if self.view == "vision":
            (folder / f"{uid}.tokenize.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (tokenize or tokenize_log())))
            audit = {"schema": "kit.vision-audit/1", "uid": uid, "frames": 0,
                     "lab": {"commit": COMMIT, "source": "stamp", "dirty": False},
                     "raster": {"resvg": "2.6.2", "fonts": [{"file": k, "sha256": v} for k, v in FONTS.items()]}}
            (folder / f"{uid}.vision_audit.json").write_text(json.dumps(audit))
        return folder

    def argv(self, *dirs, out=None, extra=()):
        out = out or (self.root / "out")
        dirs = dirs or sorted(path for path in self.results.iterdir() if path.is_dir())
        argv = ["check", *(str(d) for d in dirs), "--config", str(self.config_path),
                "--gold", str(self.gold), "--parser-selftest", str(self.parser), "--out", str(out)]
        if self.view == "vision":
            argv += ["--render-receipt", str(self.receipt_path)]
        return argv + list(extra)


def run_check(tree, *dirs, extra=()):
    out = Path(tempfile.mkdtemp(dir=tree.root))
    with mock.patch("sys.stdout"):
        code = onboard.main(tree.argv(*dirs, out=out, extra=extra))
    report = json.loads((out / "onboard_report.json").read_text()) if (out / "onboard_report.json").is_file() else None
    return code, report, out


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.tree = Tree(self.tmp)

    def gates(self, report, run=0):
        return {gate: result["status"] for gate, result in report["runs"][run]["gates"].items()}

    def assert_only_fails(self, report, gate, needle=None):
        gates = self.gates(report)
        self.assertEqual(gates[gate], "FAIL", gates)
        self.assertEqual([g for g, s in gates.items() if s != "PASS"], [gate], report["runs"][0]["gates"])
        self.assertFalse(report["harness_valid"])
        if needle:
            problems = report["runs"][0]["gates"][gate]["problems"]
            self.assertTrue(any(needle in p for p in problems), problems)

    def test_all_gates_pass(self):
        self.tree.shard()
        code, report, out = run_check(self.tree)
        self.assertEqual(code, 0, json.dumps(report["runs"][0]["gates"], indent=1)[:3000])
        self.assertTrue(report["harness_valid"])
        self.assertEqual(report["schema"], "kit.onboard/1")
        self.assertEqual(set(self.gates(report).values()), {"PASS"})
        self.assertEqual(report["runs"][0]["gates"]["G6"]["details"]["check_6"]["status"], "N/A")
        stats = report["runs"][0]["recorded"]
        self.assertEqual(stats["episodes"], 2)
        self.assertEqual(stats["turns"], 6)
        self.assertEqual(stats["native_turn_rate"], 1.0)
        self.assertEqual(stats["solved"], 2)
        self.assertEqual(stats["thinking_mode_observed"], "on")
        self.assertEqual(stats["pause_audit_triggered"], [])
        md = (out / "onboard_report.md").read_text()
        self.assertIn("harness_valid: **true**", md)
        throughput = json.loads((out / "throughput_baseline.json").read_text())
        entry = throughput["runs"]["qwen3.5-4b-think.mpp1.dev-onboard"]
        self.assertEqual(entry["median"], 20.0)
        self.assertEqual(entry["gpu_class"], ["H100"])
        self.assertEqual(entry["rerun_below"], 10.0)

    # G1
    def test_g1_missing_field(self):
        directory = self.tree.shard()
        body = json.loads((directory / "protocol_card.json").read_text())
        del body["tool_parser"]
        (directory / "protocol_card.json").write_text(json.dumps(body))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G1", "missing fields ['tool_parser']")

    def test_g1_revision_adapter_and_sampling(self):
        self.tree.shard(card_overrides={"revision": "main", "adapter": "",
                                        "sampling": dict(CARD_SAMPLING, presence_penalty=0)})
        _, report, _ = run_check(self.tree)
        problems = " ".join(report["runs"][0]["gates"]["G1"]["problems"])
        self.assertIn("not 40 hex", problems)
        self.assertIn("adapter", problems)
        self.assertEqual(report["runs"][0]["gates"]["G1"]["status"], "FAIL")

    def test_g1_sampling_differs(self):
        self.tree.shard(card_overrides={"sampling": dict(CARD_SAMPLING, top_k=-1)})
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G1", "sampling differs")

    def test_g1_null_template_sha(self):
        self.tree.shard(card_overrides={"chat_template_sha256": None})
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G1", "chat_template_sha256 is null")

    def test_g1_shards_of_one_run_share_one_card(self):
        self.tree.shard("shard-0", cases=["aa"])
        self.tree.shard("shard-1", cases=["bb"], card_overrides={"server_shared": True})
        code, report, _ = run_check(self.tree)
        self.assertEqual(code, 0, report["runs"][0]["gates"]["G1"])
        self.tree2 = Tree(self.tmp / "two")
        self.tree2.shard("shard-0", cases=["aa"])
        self.tree2.shard("shard-1", cases=["bb"], card_overrides={"comparability_key": "6" * 64})
        _, report, _ = run_check(self.tree2)
        self.assert_only_fails(report, "G1", "comparability keys differ")

    def test_g1_card_sha_tampered(self):
        directory = self.tree.shard()
        body = json.loads((directory / "protocol_card.json").read_text())
        body["tp"] = 2
        (directory / "protocol_card.json").write_text(json.dumps(body))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G1", "card_sha256 does not match")

    # G2
    def test_g2_status(self):
        live = live_report()
        live["structures"][2]["chat"]["status"] = 400
        live["structures"][2]["chat"]["prompt_tokens"] = None
        self.tree.shard(live=live)
        _, report, _ = run_check(self.tree)
        self.assertEqual(self.gates(report)["G2"], "FAIL")
        self.assertIn("S3: status 400", " ".join(report["runs"][0]["gates"]["G2"]["problems"]))

    def test_g2_missing_preflight(self):
        directory = self.tree.shard()
        (directory / "attempts" / "mpp1_preflight.json").unlink()
        _, report, _ = run_check(self.tree)
        self.assertEqual(self.gates(report)["G2"], "FAIL")
        self.assertEqual(self.gates(report)["G3"], "FAIL")

    # G3
    def test_g3_preflight_count_mismatch(self):
        live = live_report()
        live["structures"][1]["chat"]["prompt_tokens"] = 1051
        self.tree.shard(live=live)
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G3", "!= prompt_tokens 1051")

    def test_g3_settings_not_effective(self):
        live = live_report()
        live["image_tokens"]["expectation"]["settings_effective"] = False
        self.tree.shard(live=live)
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G3", "settings not effective")

    def test_g3_row_size_not_measured(self):
        self.tree.shard(live=live_report(size=(884, 1606)))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G3", "no measured image tokens for row sizes ['52x78']")

    def test_g3_per_turn_counts(self):
        directory = self.tree.shard()
        log = tokenize_log()
        log[2]["count"] = 301
        self.tree.episode(directory, "aa", tokenize=log)
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G3", "vision_report #5 FAIL")

    # G4
    def test_g4_first_image(self):
        directory = self.tree.shard()
        self.tree.episode(directory, "aa", side={"first_image_sha256": "0" * 64})
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G4", "first image sha256")

    def test_g4_fonts_and_rows(self):
        directory = self.tree.shard()
        audit_path = directory / "attempts" / "aa-vision" / "aa-vision.vision_audit.json"
        audit = json.loads(audit_path.read_text())
        audit["raster"]["fonts"][0]["sha256"] = "f" * 64
        audit_path.write_text(json.dumps(audit))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G4", "font shas")

    def test_g4_lab_commit(self):
        self.tree.shard(lab="unknown")
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G4", "does not start with 52f85f1")
        code, report, _ = run_check(self.tree, extra=["--allow-test-stamp"])
        self.assertEqual(code, 0, report["runs"][0]["gates"]["G4"])

    def test_g4_card_uses_the_receipt_content_sha(self):
        directory = self.tree.shard()
        path = directory / "protocol_card.json"
        body = json.loads(path.read_text())
        body["receipt_sha256"] = self.tree.receipt_sha  # the receipt file's sha is not the key's component
        body.pop("card_sha256")
        body["card_sha256"] = hashlib.sha256(onboard.canonical_json(body).encode()).hexdigest()
        path.write_text(json.dumps(body))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G4", "content sha256")

    def test_g4_rows_carry_the_receipt_content_sha(self):
        directory = self.tree.shard()
        rows_path = directory.parent / "shard-0.input.jsonl"
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        rows[0]["msb"]["receipt_content_sha256"] = "0" * 64
        rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G4", "msb.receipt_content_sha256")

    def test_g4_needs_the_receipt(self):
        self.tree.shard()
        out = self.tmp / "noreceipt"
        argv = [a for a in self.tree.argv(out=out) if a not in ("--render-receipt", str(self.tree.receipt_path))]
        with mock.patch("sys.stdout"):
            self.assertEqual(onboard.main(argv), 1)
        report = json.loads((out / "onboard_report.json").read_text())
        self.assertIn("--render-receipt is required", report["runs"][0]["gates"]["G4"]["problems"][0])

    # G5
    def test_g5_gold_and_parser(self):
        self.tree.shard()
        self.tree.gold.write_text(json.dumps({"ok": False}))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G5", "ok is False")
        self.tree.gold.write_text(json.dumps({"ok": True}))
        self.tree.parser.unlink()
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G5", "unreadable")

    # G6
    def test_g6_missing_sidecar(self):
        directory = self.tree.shard()
        (directory / "attempts" / "bb-vision" / "bb-vision.mpp1.jsonl").unlink()
        _, report, _ = run_check(self.tree)
        self.assertEqual(self.gates(report)["G6"], "FAIL")
        self.assertIn("no bb-vision.mpp1.jsonl", " ".join(report["runs"][0]["gates"]["G6"]["problems"]))

    def test_g6_http_400(self):
        directory = self.tree.shard()
        log = tokenize_log()
        log.insert(0, {"schema": "kit.tokenize/1", "seq": 0, "kind": "tokenize", "turn": 0, "status": 400})
        self.tree.episode(directory, "aa", tokenize=log)
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G6", "HTTP 400 in tokenize.jsonl")

    def test_g6_job_not_finished(self):
        directory = self.tree.shard()
        (directory / "done.json").write_text(json.dumps({"exit_status": 1}))
        _, report, _ = run_check(self.tree)
        self.assert_only_fails(report, "G6", "vision_report #1 FAIL")

    def test_g6_infra_failure(self):
        directory = self.tree.shard()
        record = episode("aa-vision")
        record["result"].update(reward=None, termination="request_or_environment_failure")
        self.tree.episode(directory, "aa", record=record)
        code, report, _ = run_check(self.tree)
        self.assertEqual(code, 1)
        self.assertEqual(self.gates(report)["G6"], "FAIL")

    def test_g6_frames_under_static(self):
        directory = self.tree.shard()
        folder = directory / "attempts" / "aa-vision"
        record = episode("aa-vision")
        record["events"][0]["observations"] = [{"done": False, "image_request": {"revision": 1}}]
        (folder / "aa-vision.json").write_text(json.dumps(record))
        _, report, _ = run_check(self.tree)
        self.assertEqual(self.gates(report)["G6"], "FAIL")
        self.assertIn("frames appeared", " ".join(report["runs"][0]["gates"]["G6"]["problems"]))

    # recorded
    def test_pause_audit_and_wall_cap(self):
        directory = self.tree.shard()
        self.tree.episode(directory, "aa", mpp1=mpp1_log(call_in_reasoning=(1,), empty=(1, 2), fallback=(2,),
                                                         first_image=self.tree.png["aa"]))
        timeout = episode("bb-vision", termination="episode_timeout")
        folder = self.tree.episode(directory, "bb", record=timeout)
        (folder / "bb-vision.mpp1.json").unlink()  # the wall cap ends the episode before finalize_record
        code, report, _ = run_check(self.tree)
        self.assertEqual(code, 0, report["runs"][0]["gates"])
        stats = report["runs"][0]["recorded"]
        self.assertEqual(stats["call_in_reasoning_rate"], round(1 / 6, 4))
        self.assertEqual(stats["empty_content_with_reasoning_rate"], round(2 / 6, 4))
        self.assertEqual(stats["fallback_turn_rate"], round(1 / 6, 4))
        self.assertEqual(stats["terminations"], {"terminal": 1, "wall_cap": 1})
        self.assertEqual(stats["wall_cap"], 1)
        self.assertEqual(sorted(stats["pause_audit_triggered"]),
                         ["call_in_reasoning", "empty_content_with_reasoning", "wall_cap"])

    def test_unknown_tool_rate(self):
        directory = self.tree.shard()
        calls = [[call(0, "submit", action="x")], [call(1, "murdoku", action="board")], [call(2, "murdoku", action="submit")]]
        self.tree.episode(directory, "aa", record=episode("aa-vision", calls=calls))
        _, report, _ = run_check(self.tree)
        stats = report["runs"][0]["recorded"]
        self.assertEqual(stats["unknown_tool_rate"], round(1 / 6, 4))
        self.assertIn("unknown_tool", stats["pause_audit_triggered"])

    def test_text_run(self):
        tree = Tree(self.tmp / "text", view="text")
        tree.shard(run="qwen3.5-4b-think.mpp1.dev-text")
        code, report, _ = run_check(tree)
        self.assertEqual(code, 0, report["runs"][0]["gates"])
        self.assertEqual(report["runs"][0]["view"], "text")
        self.assertEqual(report["runs"][0]["gates"]["G3"]["details"]["text_turns_compared"], 6)
        directory = tree.results / "qwen3.5-4b-think.mpp1.dev-text" / "shard-0"
        log = mpp1_log()
        log[3]["model_count"] = 299
        tree.episode(directory, "aa", mpp1=log)
        _, report, _ = run_check(tree)
        self.assert_only_fails(report, "G3", "model count 299 != prompt_tokens 300")

    def test_live_report_feeds_the_check(self):
        """A real run_live report (fake server, measured image table) as the shard's preflight."""
        directory = self.tree.shard()
        attempts = directory / "attempts"
        fake = Fake()
        server = serve(fake)
        try:
            endpoint = self.tmp / "endpoint.json"
            endpoint.write_text(json.dumps({"base_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
                                            "model": "served"}))
            manifest = json.loads((directory / "manifest.json").read_text())
            args = types.SimpleNamespace(endpoint=str(endpoint), input=manifest["input"], asset_root=str(self.tree.assets),
                                         out=str(attempts / "aa-vision"), seed=42, request_timeout=30)
            rows = [json.loads(line) for line in Path(manifest["input"]).read_text().splitlines()]
            report, expected = asyncio.run(onboard.run_live(
                args, rows[0], config(), transform=lambda m: m, inputs=local_inputs, trim=TRIM,
                environ={"MODEL": MODEL, "REVISION": REVISION, "INPUT": manifest["input"]}))
        finally:
            server.shutdown()
            server.server_close()
        self.assertTrue(report["ok"], report["g3"])
        self.assertEqual(list(expected), [(52, 78)])
        (attempts / "mpp1_preflight.json").write_text(json.dumps(report))
        code, check, _ = run_check(self.tree, extra=["--allow-test-stamp"])
        self.assertEqual(code, 0, check["runs"][0]["gates"])

    # D1
    def probe_shard(self, run, truncated, n=10, cap=32768):
        directory = self.tmp / "probes" / run / "shard-0"
        attempts = directory / "attempts"
        attempts.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps({"run_name": run, "profile": "probe",
                                                             "bench_module": "perception_probe",
                                                             "started_at": "2026-10-25T16:00:00+00:00"}))
        (directory / "done.json").write_text(json.dumps({"exit_status": 0}))
        for i in range(n):
            finish = "length" if i < truncated else "stop"
            probe = {"uid": f"p{i}-vision", "run_name": run, "groups_requested": ["D1"],
                     "groups": {"D1": {"status": "ok", "sampling": {"max_tokens": cap, "thinking": True},
                                       "response": {"content": "" if finish == "length" else '{"areas": []}',
                                                    "finish_reason": finish, "usage": {"completion_tokens": 100}}}}}
            (attempts / f"p{i}-vision").mkdir()
            (attempts / f"p{i}-vision" / f"p{i}-vision.probe.json").write_text(json.dumps(probe))
        return directory

    def test_d1_truncation_rule(self):
        self.tree.shard()
        long_run = self.probe_shard("qwen3.5-4b-think.probe.dev-d1", truncated=3)
        short_run = self.probe_shard("gemma-4-e4b-think.probe.dev-d1", truncated=2)
        code, report, out = run_check(self.tree, extra=["--probe", str(long_run), str(short_run)])
        self.assertEqual(code, 0)
        runs = report["probe"]["runs"]
        self.assertEqual(runs["qwen3.5-4b-think.probe.dev-d1"]["truncation_rate"], 0.3)
        self.assertEqual(runs["qwen3.5-4b-think.probe.dev-d1"]["d1_max_tokens"], 81920)
        self.assertEqual(runs["gemma-4-e4b-think.probe.dev-d1"]["d1_max_tokens"], 32768)
        self.assertEqual(report["probe"]["canary"]["status"], "N/A")
        self.assertIn("## D1 probe", (out / "onboard_report.md").read_text())

    # input and import hygiene
    def test_unusable_input(self):
        out = self.tmp / "o"
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(onboard.main(self.tree.argv(self.tmp / "nothing", out=out)), 2)
            self.tree.shard()
            self.tree.config_path.write_text(json.dumps({"protocol": "v1"}))
            self.assertEqual(onboard.main(self.tree.argv(out=out)), 2)

    def test_check_never_imports_the_lab(self):
        self.tree.shard()
        out = self.tmp / "sub"
        code = ("import json, sys, urllib.request\n"
                "before = urllib.request.urlopen\n"
                "import onboard\n"
                "loaded = {'vision_report': 'vision_report' in sys.modules, 'urlopen': urllib.request.urlopen is before}\n"
                f"rc = onboard.main({json.dumps(self.tree.argv(out=out))})\n"
                "print(json.dumps(dict(loaded, rc=rc, lab='murdoku_lab' in sys.modules,"
                " vision_bench='vision_bench' in sys.modules, mpp1='mpp1' in sys.modules)))\n")
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(KIT), capture_output=True, text=True,
                              timeout=120, env=dict(os.environ, PYTHONPATH=str(KIT)))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(result, {"vision_report": False, "urlopen": True, "rc": 0, "lab": False,
                                  "vision_bench": False, "mpp1": False})


if __name__ == "__main__":
    unittest.main()
