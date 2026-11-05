"""Tests for vision_bench.py and the raster package lock.

Most tests need murdoku_lab at the pinned commit and the kit modules lab_commit, image_tokens and
kit_raster; they skip when those are not importable, so the stdlib run
(python3 -m unittest discover -s tests) still passes. Run them from the lab environment:

    PYTHONPATH=<lab checkout> KIT_LAB_COMMIT_STAMP=<stamp.json> KIT_NODE=<node> \\
    KIT_RASTER_ROOT=<dir with node_modules/@resvg> KIT_FONTS_MANIFEST=<fonts.json> \\
    KIT_IMAGE_TOKENS_SOURCE=formula KIT_TEST_DATA=<dir with validation.smoke9.both.jsonl and images/> \\
    <lab python> -m unittest discover -s tests

Tests that run episodes also need a working rasterizer (node + resvg) and KIT_TEST_DATA. The model
server is a small scripted stub in this file. Its token count is mock_vllm.count_tokens for both
/tokenize and chat: the Qwen formula per image, so formula-mode expectations are exact, and text
rendered like Qwen3.5's chat template (content |trim), so "text\n" + image costs the image plus the
"\n" token over "text\n" alone, as vLLM does. trim=False models a template that keeps it,
trim="item" Gemma 3's template, which trims every text part on its own (so it drops it everywhere).
"""

import asyncio
import base64
import contextlib
import copy
import importlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SMOKE_FILE = "validation.smoke9.both.jsonl"
UID = "3ab77f3db998dc35-vision"
PUBLISHED_SIZE = (680, 1157)
EXPECTED = "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd"

_STATE = {"vb": None, "reason": None, "raster": None}


def load_vision_bench():
    """Import vision_bench once; returns (module, None) or (None, reason to skip)."""
    if _STATE["vb"] is None and _STATE["reason"] is None:
        try:
            import murdoku_lab  # noqa: F401
        except ImportError as exc:
            _STATE["reason"] = f"murdoku_lab not importable: {exc}"
            return None, _STATE["reason"]
        for name in ("lab_commit", "image_tokens", "kit_raster"):
            try:
                importlib.import_module(name)
            except ImportError as exc:
                _STATE["reason"] = f"kit module {name} not importable: {exc}"
                return None, _STATE["reason"]
        try:
            _STATE["vb"] = importlib.import_module("vision_bench")
        except SystemExit as exc:
            _STATE["reason"] = f"vision_bench refused this lab (set KIT_LAB_COMMIT_STAMP?): {exc}"
        except ImportError as exc:
            _STATE["reason"] = f"vision_bench not importable here: {exc}"
    return _STATE["vb"], _STATE["reason"]


def raster_problem():
    """None when kit_raster can render, else why not."""
    if _STATE["raster"] is None:
        if not (os.environ.get("KIT_NODE") and os.environ.get("KIT_RASTER_ROOT")):
            _STATE["raster"] = "KIT_NODE or KIT_RASTER_ROOT not set"
        else:
            import kit_raster
            try:
                kit_raster.png_from_svg('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>')
                _STATE["raster"] = ""
            except Exception as exc:
                _STATE["raster"] = f"rasterizer unavailable: {exc!r}"
    return _STATE["raster"] or None


def test_data():
    root = os.environ.get("KIT_TEST_DATA")
    if not root or not (Path(root) / SMOKE_FILE).is_file():
        return None
    return Path(root)


def smoke_row(data, uid):
    for line in (data / SMOKE_FILE).read_text().splitlines():
        if line.strip() and json.loads(line)["query"]["prompt_uid"] == uid:
            return json.loads(line)
    raise KeyError(uid)


# ----------------------------------------------------------------------------- stub model server

def png_size(data):
    assert data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def stub_count(payload, trim=True):
    """Identical for /tokenize and chat, so equal payloads give equal counts (mock_vllm's tokenizer)."""
    import mock_vllm
    return mock_vllm.count_tokens(payload, trim)


def cell_name(k, width):
    row, col = divmod(k, width)
    return f"{chr(ord('a') + col)}{row + 1}"


def scripted_calls(case, turn):
    """Turn 0: board. Turn 1: place everyone, check, board. Turn 2: submit."""
    width = case["scene"]["W"]
    if turn == 0:
        return [{"action": "board"}]
    if turn == 1:
        calls = [{"action": "place", "person": p, "cell": cell_name(k, width)} for p, k in case["solution"].items()]
        return calls + [{"action": "check"}, {"action": "board"}]
    submit = {"action": "submit", "placements": {p: cell_name(k, width) for p, k in case["solution"].items()}}
    if case.get("answer", "murderer") == "murderer":
        submit["murderer"] = case["answer_key"]
    else:
        submit["answer"] = cell_name(case["solution"][case["answer_key"]], width)
    return [submit]


class StubServer:
    def __init__(self, case=None, model="stub-model"):
        self.case, self.model = case, model
        self.break_tokenize = 0
        self.trim = True  # the chat template trims message content (Qwen3.5); "item": each text part (Gemma 3)
        self.image_bonus = 0  # added to every count of a payload with an image (a wrong expectation)
        self.prompt_bonus = 0  # added to completion-form counts of a prompt ending in whitespace
        self.fail_paths = set()
        self.requests = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append((self.path, body))
                if self.path in server.fail_paths:
                    return self.reply(500, {"error": "stub failure"})
                if body.get("model") != server.model:
                    return self.reply(404, {"error": "unknown model"})
                if self.path == "/tokenize":
                    if "prompt" in body:
                        import mock_vllm
                        count = mock_vllm.completion_tokens(body)
                        count += server.prompt_bonus if body["prompt"][-1:].isspace() else 0
                    else:
                        count = server.count(body)
                    return self.reply(200, {"count": count + server.break_tokenize,
                                            "max_model_len": 131072, "tokens": []})
                if self.path == "/v1/chat/completions":
                    return self.reply(200, server.chat(body))
                return self.reply(404, {"error": self.path})

            def reply(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def count(self, body):
        import mock_vllm
        images = mock_vllm._image_parts(body.get("messages") or [])
        return stub_count(body, self.trim) + (self.image_bonus if images else 0)

    def chat(self, body):
        usage = {"prompt_tokens": self.count(body)}
        if body.get("max_tokens") == 1:
            usage["completion_tokens"] = 1
            message = {"role": "assistant", "content": "x"}
            return {"choices": [{"message": message, "finish_reason": "length"}], "usage": usage}
        turn = sum(m.get("role") == "assistant" for m in body["messages"])
        calls = [{"id": f"call_{turn}_{i}", "type": "function",
                  "function": {"name": "murdoku", "arguments": json.dumps(arguments)}}
                 for i, arguments in enumerate(scripted_calls(self.case, turn))]
        usage["completion_tokens"] = 20
        message = {"role": "assistant", "content": "", "reasoning": "stub", "tool_calls": calls}
        return {"choices": [{"message": message, "finish_reason": "tool_calls"}], "usage": usage}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def subprocess_env(**extra):
    """This process's import path (lab checkout, kit) for a child interpreter."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **extra)
    env["PYTHONPATH"] = os.pathsep.join([str(KIT)] + [p for p in sys.path if p and Path(p).is_dir()])
    return env


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ----------------------------------------------------------------------------- raster package lock (stdlib)

class RasterLockTest(unittest.TestCase):
    def test_lock_matches_package_and_pins_linux_binary(self):
        raster = KIT / "raster"
        package = json.loads((raster / "package.json").read_text())
        lock = json.loads((raster / "package-lock.json").read_text())
        self.assertEqual(package["dependencies"], {"@resvg/resvg-js": "2.6.2"})
        self.assertEqual((lock["lockfileVersion"], lock["requires"]), (3, True))
        self.assertEqual(lock["packages"][""]["dependencies"], package["dependencies"])
        main = lock["packages"]["node_modules/@resvg/resvg-js"]
        self.assertEqual(main["version"], "2.6.2")
        for name, version in main["optionalDependencies"].items():
            entry = lock["packages"]["node_modules/" + name]
            self.assertEqual(entry["version"], version)
            self.assertTrue(entry["integrity"].startswith("sha512-") and entry["optional"])
        self.assertEqual(len(lock["packages"]), 1 + 1 + len(main["optionalDependencies"]))
        self.assertFalse(any(entry.get("dev") for entry in lock["packages"].values()))
        self.assertIn("node_modules/@resvg/resvg-js-linux-x64-gnu", lock["packages"])

    def test_lock_is_derived_from_lab_lock(self):
        lab = os.environ.get("KIT_TEST_LAB_PATH")
        if not lab or not (Path(lab) / "package-lock.json").is_file():
            self.skipTest("set KIT_TEST_LAB_PATH to the 52f85f1 checkout")
        check = subprocess.run([sys.executable, str(KIT / "raster" / "make_lock.py"),
                                str(Path(lab) / "package-lock.json"), "--check"],
                               capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)


# ----------------------------------------------------------------------------- lab commit assertion

class LabCommitTest(unittest.TestCase):
    def setUp(self):
        self.vb, reason = load_vision_bench()
        if self.vb is None:
            self.skipTest(reason)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def import_in_subprocess(self, stamp_commit):
        stamp = self.root / "stamp.json"
        stamp.write_text(json.dumps({"commit": stamp_commit, "note": "test"}))
        env = subprocess_env(KIT_LAB_COMMIT_STAMP=str(stamp))
        return subprocess.run([sys.executable, "-c", "import vision_bench; print(vision_bench.LAB['source'])"],
                              cwd=str(self.root), env=env, capture_output=True, text=True, timeout=300)

    def test_stamp_decides_without_git(self):
        import lab_commit
        if (lab_commit.lab_root() / ".git").exists():
            self.skipTest("the lab checkout has .git; stamps are ignored there")
        wrong = self.import_in_subprocess("0" * 40)
        self.assertEqual(wrong.returncode, 1, wrong.stdout + wrong.stderr)
        self.assertIn(EXPECTED, wrong.stderr)
        right = self.import_in_subprocess(EXPECTED)
        self.assertEqual(right.returncode, 0, right.stderr)
        self.assertEqual(right.stdout.split()[-1], "stamp")
        self.assertEqual(self.vb.LAB["source"], "stamp")
        self.assertEqual(self.vb.LAB["commit"], EXPECTED)

    def test_git_checkout_ignores_stamp(self):
        import lab_commit
        repo = self.root / "repo"
        (repo / "murdoku_lab").mkdir(parents=True)
        (repo / "murdoku_lab" / "__init__.py").write_text("")
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        stamp = self.root / "stamp.json"
        stamp.write_text(json.dumps({"commit": EXPECTED}))
        old = os.environ.get("KIT_LAB_COMMIT_STAMP")
        os.environ["KIT_LAB_COMMIT_STAMP"] = str(stamp)
        try:
            info = lab_commit.lab_commit_info(repo)
        finally:
            if old is None:
                os.environ.pop("KIT_LAB_COMMIT_STAMP")
            else:
                os.environ["KIT_LAB_COMMIT_STAMP"] = old
        self.assertEqual((info["source"], info["commit"]), ("git", head))
        self.assertFalse(info["dirty"])


# ----------------------------------------------------------------------------- patches without episodes

class PatchTest(unittest.TestCase):
    def setUp(self):
        self.vb, reason = load_vision_bench()
        if self.vb is None:
            self.skipTest(reason)
        self.server = StubServer()
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.server.close()
        self.tmp.cleanup()

    def post(self, path, payload):
        request = urllib.request.Request(self.server.base_url.removesuffix("/v1") + path,
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as reply:
            return json.load(reply)

    def test_patches_installed_once(self):
        import murdoku_lab.environment.vision as lab_vision
        self.vb.install()
        self.vb.install()
        self.assertIs(self.vb.base.frame_message, self.vb._audited_frame_message)
        self.assertIs(urllib.request.urlopen, self.vb._logged_urlopen)
        self.assertIs(lab_vision.IllustratedMurdokuEnvironment.render_png, self.vb._render_png)
        self.assertIsNot(self.vb._ORIGINAL["urlopen"], self.vb._logged_urlopen)

    def test_no_audit_passes_through(self):
        payload = {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.post("/tokenize", payload)["count"], stub_count(payload))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_audit_logs_calls_and_errors(self):
        audit = self.vb._Audit("u", self.out)
        token = self.vb._AUDIT.set(audit)
        try:
            payload = {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]}
            count = self.post("/tokenize", payload)["count"]
            self.server.fail_paths.add("/v1/chat/completions")
            with self.assertRaises(urllib.error.HTTPError):
                self.post("/v1/chat/completions", payload)
        finally:
            self.vb._AUDIT.reset(token)
        log = read_jsonl(self.out / "u.tokenize.jsonl")
        self.assertEqual([(e["kind"], e["turn"], e["status"]) for e in log], [("tokenize", 0, 200), ("chat", 0, 500)])
        self.assertEqual(log[0]["count"], count)
        self.assertIn("HTTPError", log[1]["error"])
        self.assertEqual(audit.chat_calls, 1)

    def test_image_audit_measures_each_new_image_once(self):
        import image_tokens
        png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 300, 200)
               + b"\x08\x02\x00\x00\x00" + b"\x00" * 4)
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        audit = self.vb._Audit("u", self.out)
        token = self.vb._AUDIT.set(audit)
        message = {"role": "user", "content": [{"type": "text", "text": "look"},
                                                {"type": "image_url", "image_url": {"url": url}}]}
        try:
            for _ in range(2):
                self.post("/tokenize", {"model": "stub-model", "messages": [message]})
        finally:
            self.vb._AUDIT.reset(token)
        log = read_jsonl(self.out / "u.tokenize.jsonl")
        self.assertEqual([e["kind"] for e in log], ["tokenize", "tokenize_audit", "tokenize"])
        audit_line = log[1]
        self.assertEqual(audit_line["image_sizes"], [[300, 200]])
        self.assertEqual(audit_line["image_tokens_predicted"], image_tokens.formula_tokens(300, 200))
        self.assertEqual(audit_line["image_tokens_measured"], audit_line["image_tokens_predicted"])
        stripped = self.server.requests[1][1]["messages"][0]["content"]
        self.assertEqual(stripped, [{"type": "text", "text": "look"}])

    def test_image_audit_trims_edge_whitespace(self):
        """The released rows' first user text ends with "\n" before the image. The template keeps that
        "\n" only next to the image, so with-minus-without-images would count it as an image token."""
        import image_tokens

        def png_url(width, height):
            png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height)
                   + b"\x08\x02\x00\x00\x00" + b"\x00" * 4)
            return "data:image/png;base64," + base64.b64encode(png).decode()

        first = {"role": "user", "content": [{"type": "text", "text": "Solve this case.\n"},
                                             {"type": "image_url", "image_url": {"url": png_url(300, 200)}}]}
        frame = {"role": "user", "content": [{"type": "text", "text": "Current board, revision 1."},
                                             {"type": "image_url", "image_url": {"url": png_url(400, 300)}}]}
        system = {"role": "system", "content": "Solve."}
        one = image_tokens.formula_tokens(300, 200)
        two = one + image_tokens.formula_tokens(400, 300)
        payload = {"model": "stub-model", "messages": [system, first]}
        naive = stub_count(payload) - stub_count(dict(payload, messages=self.vb._strip_images(payload["messages"])))
        self.assertEqual(naive, one + 1)  # the job-6396529 failure: 759 = 758 + 1
        stripped = dict(payload, messages=self.vb._strip_images(payload["messages"]))
        self.assertEqual(stub_count(payload, trim=False) - stub_count(stripped, trim=False), one)
        for trim in (True, False):  # the audit is exact for a trimming and a keeping template alike
            self.server.trim = trim
            self.server.requests.clear()
            out = self.out / str(trim)
            audit = self.vb._Audit("u", out)
            token = self.vb._AUDIT.set(audit)
            try:
                count = self.post("/tokenize", payload)["count"]
                self.post("/tokenize", {"model": "stub-model", "messages": [system, first, frame]})
            finally:
                self.vb._AUDIT.reset(token)
            log = read_jsonl(out / "u.tokenize.jsonl")
            self.assertEqual([e["kind"] for e in log], ["tokenize", "tokenize_audit"] * 2)
            for line, predicted in ((log[1], one), (log[3], two)):
                self.assertEqual(line["image_tokens_predicted"], predicted)
                self.assertEqual(line["image_tokens_measured"], predicted, (trim, line))
                self.assertEqual(line["image_text_trimmed"], [{"message": 1, "chars": 1}])
                self.assertEqual(line["whitespace_tokens"], 1)  # the "\n" removed from the request
                self.assertEqual(line["status_with_images"], 200)
            self.assertEqual(log[1]["count_with_images"], count - 1)
            with_images, without = self.server.requests[1][1], self.server.requests[2][1]
            self.assertEqual(with_images["messages"][1]["content"][0], {"type": "text", "text": "Solve this case."})
            self.assertEqual(len(self.vb._image_parts(with_images["messages"])), 1)
            self.assertEqual(without["messages"][1]["content"], [{"type": "text", "text": "Solve this case."}])
            self.assertEqual(without["messages"][0], system)

    def test_strip_text_edges(self):
        image = {"type": "image_url", "image_url": {"url": "data:x"}}
        parts, removed = self.vb._strip_text_edges([{"type": "text", "text": " a "}, {"type": "text", "text": "\n"},
                                                    image])
        self.assertEqual((parts, removed), ([{"type": "text", "text": "a"}, image], 3))  # the emptied part is dropped
        parts, removed = self.vb._strip_text_edges([{"type": "text", "text": "body"}, {"type": "text", "text": "\n"}],
                                                   leading=False)  # trailing whitespace in its own part
        self.assertEqual((parts, removed), ([{"type": "text", "text": "body"}], 1))
        parts, removed = self.vb._strip_text_edges([{"type": "text", "text": ""}, {"type": "text", "text": "x\n"}])
        self.assertEqual((parts, removed), ([{"type": "text", "text": ""}, {"type": "text", "text": "x"}], 1))
        parts, removed = self.vb._strip_text_edges([image, {"type": "text", "text": "\n b\n"}], leading=False)
        self.assertEqual((parts[1]["text"], removed), ("\n b", 1))
        trimmed, changed = self.vb._trim_image_messages([{"role": "user", "content": [{"type": "text", "text": "x\n"}]},
                                                         {"role": "user", "content": "y\n"}])
        self.assertEqual((trimmed[0]["content"][0]["text"], trimmed[1]["content"], changed), ("x\n", "y\n", []))

    def test_processor_predictions_never_fall_back_to_the_formula(self):
        import image_tokens
        saved = dict(self.vb._PREFLIGHT)
        png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 300, 200)
               + b"\x08\x02\x00\x00\x00" + b"\x00" * 4)
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
        try:
            self.vb._PREFLIGHT.update(source="processor", expected={(680, 1157): 999})
            self.assertEqual(self.vb._predicted((680, 1157)), (999, "processor"))
            self.assertEqual(self.vb._predicted((300, 200)), (None, "unknown"))
            audit = self.vb._Audit("p", self.out)
            token = self.vb._AUDIT.set(audit)
            try:
                self.post("/tokenize", {"model": "stub-model", "messages": [message]})
            finally:
                self.vb._AUDIT.reset(token)
            line = [e for e in read_jsonl(self.out / "p.tokenize.jsonl") if e["kind"] == "tokenize_audit"][0]
            self.assertIsNone(line["image_tokens_predicted"])
            self.assertIn("not covered by the preflight", line["error"])
            self.vb._PREFLIGHT.update(source="formula", expected={})
            self.assertEqual(self.vb._predicted((300, 200)), (image_tokens.formula_tokens(300, 200), "formula"))
        finally:
            self.vb._PREFLIGHT.clear()
            self.vb._PREFLIGHT.update(saved)


# ----------------------------------------------------------------------------- main(): input checks

class MainInputTest(unittest.TestCase):
    def setUp(self):
        self.vb, reason = load_vision_bench()
        if self.vb is None:
            self.skipTest(reason)
        self.data = test_data()
        if self.data is None:
            self.skipTest("set KIT_TEST_DATA to the smoke9 data directory")
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, rows):
        path = self.root / "query.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        endpoint = self.root / "endpoint.json"
        endpoint.write_text(json.dumps({"base_url": "http://127.0.0.1:9/v1", "model": "m"}))
        args = self.vb.p.parse_args(["--input", str(path), "--out", str(self.root / "out"),
                                     "--endpoint", str(endpoint), "--asset-root", str(self.data)])
        return asyncio.run(self.vb.main(args))

    def test_rejects_rows_it_cannot_run(self):
        row = smoke_row(self.data, UID)
        with self.assertRaisesRegex(ValueError, "one puzzle per call"):
            self.run_main([row, smoke_row(self.data, "1d9e75b35bfe6318-vision")])
        full = json.loads(json.dumps(row))
        full["query"]["murdoku_view"] = "full"
        with self.assertRaisesRegex(ValueError, "not supported"):
            self.run_main([full])
        with self.assertRaisesRegex(ValueError, "screenshot rows only"):
            self.run_main([smoke_row(self.data, "3ab77f3db998dc35")])
        self.assertFalse((self.root / "vision_preflight.json").exists())


class TemplateWhitespaceRuleTest(unittest.TestCase):
    """_template_whitespace with scripted /tokenize counts: the offset is 0 or trailing_tokens, never negative."""

    def setUp(self):
        self.vb, reason = load_vision_bench()
        if self.vb is None:
            self.skipTest(reason)

    def measure(self, kept_without, kept_with, trailing_tokens=1):
        texts = [{"type": "text", "text": "Solve this case.\n"}]
        counts = {0: 100, 1: 900}  # the preflight's 0- and 1-image /tokenize counts

        def post(url, body, timeout):
            if "prompt" in body:
                return 200, {"count": 4 + (trailing_tokens if body["prompt"].endswith("\n") else 0)}, None
            images = body["trial"]["images"]
            return 200, {"count": counts[len(images)] - (kept_with if images else kept_without)}, None

        errors = []
        with mock.patch.object(self.vb, "_post", post):
            result = asyncio.run(self.vb._template_whitespace(
                {"model": "m"}, "http://127.0.0.1:9/tokenize", types.SimpleNamespace(request_timeout=5), texts,
                counts, ("data:x", (1, 1)), lambda parts, images: {"parts": parts, "images": images},
                lambda trial: {"trial": trial}, errors))
        return result, errors

    def test_offset_is_zero_or_trailing_tokens(self):
        for kept, offset in (((0, 0), 0), ((1, 1), 0), ((0, 1), 1)):  # Gemma 3, a keeping template, Qwen3.5
            result, errors = self.measure(*kept)
            self.assertEqual(errors, [], kept)
            self.assertEqual((result["trailing_tokens"], result["kept_without_images"], result["kept_with_images"],
                              result["offset"]), (1, kept[0], kept[1], offset))

    def test_negative_offset_fails(self):
        """Kept without images but dropped before one (s = -1): both "kept" are 0 or 1, yet it fails."""
        result, errors = self.measure(1, 0)
        self.assertIsNone(result["offset"])
        self.assertEqual((result["kept_without_images"], result["kept_with_images"]), (1, 0))
        self.assertEqual(len(errors), 1)
        self.assertIn("keeps 1 of them without images and 0 with one image", errors[0])
        self.assertIn("no fewer with the image", errors[0])
        result, errors = self.measure(0, 2, trailing_tokens=2)  # still fine with a 2-token whitespace
        self.assertEqual((errors, result["offset"]), ([], 2))
        result, errors = self.measure(2, 0, trailing_tokens=2)
        self.assertIsNone(result["offset"])
        self.assertEqual(len(errors), 1)


# ----------------------------------------------------------------------------- preflight and episodes

class EpisodeTest(unittest.TestCase):
    def setUp(self):
        self.vb, reason = load_vision_bench()
        if self.vb is None:
            self.skipTest(reason)
        problem = raster_problem()
        if problem:
            self.skipTest(problem)
        self.data = test_data()
        if self.data is None:
            self.skipTest("set KIT_TEST_DATA to the smoke9 data directory")
        if os.environ.get("KIT_IMAGE_TOKENS_SOURCE") != "formula":
            self.skipTest("the stub counts image tokens with the formula; set KIT_IMAGE_TOKENS_SOURCE=formula")
        self.row = smoke_row(self.data, UID)
        self.server = StubServer(self.row["query"]["murdoku_case"])
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vb.reset_preflight()

    def tearDown(self):
        self.vb.reset_preflight()
        self.server.close()
        self.tmp.cleanup()

    def bench_args(self):
        endpoint = self.root / "endpoint.json"
        endpoint.write_text(json.dumps({"base_url": self.server.base_url, "model": "stub-model"}))
        return ["--endpoint", str(endpoint), "--turns", "6", "--tokens", "2048", "--context", "131072",
                "--generation-limit", "100000", "--request-timeout", "120", "--thinking", "--preserve-thinking",
                "--asset-root", str(self.data)]

    def episode(self, name="attempts"):
        attempts = self.root / name
        directory = attempts / UID
        directory.mkdir(parents=True)
        query = directory / "query.jsonl"
        query.write_text(json.dumps(self.row) + "\n")
        args = self.vb.p.parse_args(["--input", str(query), "--out", str(directory), "--parallel", "1"]
                                    + self.bench_args())
        return attempts, directory, args

    def run(self, result=None):
        with contextlib.redirect_stdout(io.StringIO()):  # the harness prints every result
            return super().run(result)

    def test_episode_preflight_frames_and_token_log(self):
        attempts, directory, args = self.episode()
        asyncio.run(self.vb.main(args))

        preflight = json.loads((attempts / "vision_preflight.json").read_text())
        self.assertTrue(preflight["ok"], preflight["errors"])
        self.assertEqual(preflight["expected_source"], "formula")
        self.assertEqual([r["images"] for r in preflight["rows"]], [0, 1, 2, 4])
        rows = preflight["rows"]
        self.assertTrue(all(r["tokenize_count"] == r["prompt_tokens"] and r["status"] == 200 for r in rows))
        self.assertEqual([r["step_from"] for r in rows], [None, 0, 1, 2])
        self.assertTrue(all(r["delta"] == r["expected_delta"] for r in rows[1:]))
        whitespace = preflight["whitespace"]
        self.assertEqual((whitespace["trailing"], whitespace["trailing_tokens"], whitespace["kept_without_images"],
                          whitespace["kept_with_images"], whitespace["offset"]), ("\n", 1, 0, 1, 1))
        self.assertEqual(rows[1]["delta"], rows[1]["image_tokens_added"] + 1)  # 759 = 758 + 1, as measured on vLLM
        self.assertEqual(preflight["render"]["revision0_size"], list(PUBLISHED_SIZE))
        kwargs = [body["chat_template_kwargs"] for _, body in self.server.requests[:8]]
        self.assertEqual(kwargs, [{"enable_thinking": True, "preserve_thinking": True}] * 8)

        result = json.loads((directory / f"{UID}.json").read_text())["result"]
        self.assertEqual(result["termination"], "terminal")
        self.assertTrue(result["score"]["solved"])

        log = read_jsonl(directory / f"{UID}.tokenize.jsonl")
        chats = [e for e in log if e["kind"] == "chat"]
        self.assertEqual([e["turn"] for e in chats], [0, 1, 2])
        for chat in chats:
            counts = [e["count"] for e in log if e["kind"] == "tokenize" and e["turn"] == chat["turn"]]
            self.assertEqual(counts[-1], chat["prompt_tokens"])
        audits = [e for e in log if e["kind"] == "tokenize_audit"]
        self.assertEqual([(e["turn"], len(e["image_sizes"])) for e in audits], [(0, 1), (1, 2), (2, 3)])
        for entry in audits:
            self.assertEqual(entry["image_tokens_measured"], entry["image_tokens_predicted"])
            self.assertEqual(entry["whitespace_tokens"], 1)  # the first user message's trailing "\n"
            self.assertEqual(entry["image_text_trimmed"][0]["chars"], 1)

        frames = read_jsonl(directory / f"{UID}.frames.jsonl")
        self.assertEqual([(f["index"], f["turn"], f["revision"]) for f in frames], [(1, 0, 1), (2, 1, 9)])
        import hashlib
        for frame in frames:
            self.assertEqual((frame["style"], frame["svg_style"], frame["scope"]), ("fluent", "fluent", "board"))
            self.assertEqual((frame["width"], frame["height"]), PUBLISHED_SIZE)
            data = (directory / frame["png"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), frame["sha256"])
            self.assertEqual(png_size(data), PUBLISHED_SIZE)
            self.assertEqual(frame["predicted_source"], "formula")

        audit = json.loads((directory / f"{UID}.vision_audit.json").read_text())
        self.assertEqual((audit["frames"], audit["chat_calls"], audit["tokenize_audits"]), (2, 3, 3))
        self.assertNotIn("result", audit)

    def test_preflight_covers_every_row_of_the_shard(self):
        attempts, directory, args = self.episode()
        shard = self.root / "shard.jsonl"
        rows = [self.row, smoke_row(self.data, "02bc0acba9a332f6-vision"), smoke_row(self.data, "02bc0acba9a332f6")]
        shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with mock.patch.dict(os.environ, {"INPUT": str(shard)}):
            report = asyncio.run(self.vb.preflight(args, self.vb.base.query_from_row(self.row)))
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["shard_sizes"], ["680x1157", "980x1379"])  # the text row has no image
        self.assertEqual(set(report["expected_tokens"]), {"680x1157", "980x1379"})

    def preflight_report(self, name, record=None):
        _, _, args = self.episode(name)
        record = record or self.vb.base.query_from_row(self.row)
        self.server.requests.clear()
        return asyncio.run(self.vb.preflight(args, record))

    def test_preflight_template_whitespace(self):
        """Job 6396529 (Qwen3.5-4B): "1 images: token increase 759 != expected 758". The template drops
        the text's trailing "\n" without images and keeps it before one; the per-step rule accepts
        exactly that measured offset and nothing else."""
        record = self.vb.base.query_from_row(self.row)
        users = [m for m in record["messages"] if m.get("role") == "user"]
        text = "".join(p["text"] for p in users[0]["content"] if p.get("type") == "text")
        self.assertTrue(text.endswith("\n") and not text.endswith("\n\n"), repr(text[-20:]))

        report = self.preflight_report("trim")
        self.assertTrue(report["ok"], report["errors"])
        rows = report["rows"]
        self.assertEqual(rows[1]["delta"] - rows[1]["image_tokens_added"], 1)  # the old rule's failure
        self.assertEqual([r["whitespace_offset"] for r in rows], [None, 1, 0, 0])
        self.assertEqual(report["whitespace"]["offset"], 1)
        prompts = [body for path, body in self.server.requests if path == "/tokenize" and "prompt" in body]
        self.assertEqual([sorted(body) for body in prompts], [["add_special_tokens", "model", "prompt"]] * 2)
        self.assertEqual([(body["prompt"] == text, body["add_special_tokens"]) for body in prompts],
                         [(True, False), (False, False)])

        self.server.trim = False  # a template that keeps the whitespace: no offset
        report = self.preflight_report("keep")
        self.assertTrue(report["ok"], report["errors"])
        whitespace = report["whitespace"]
        self.assertEqual((whitespace["kept_without_images"], whitespace["kept_with_images"], whitespace["offset"]),
                         (1, 1, 0))
        self.server.trim = True

        self.server.image_bonus = 1  # one token nobody explains: still a failure
        report = self.preflight_report("bonus")
        self.assertFalse(report["ok"])
        self.assertEqual([e for e in report["errors"] if "token increase" in e],
                         [f"0 -> 1 images: token increase {rows[1]['delta'] + 1} != expected {rows[1]['delta']} "
                          f"({rows[1]['image_tokens_added']} image tokens + 1 template whitespace)"])
        self.server.image_bonus = 0

        self.server.prompt_bonus = 1  # the "\n" tokenizes as 2 tokens alone but 1 is kept: not whitespace
        report = self.preflight_report("inconsistent")
        self.assertFalse(report["ok"])
        self.assertTrue(any(e.startswith("template whitespace '\\n' is 2 tokens") for e in report["errors"]),
                        report["errors"])
        self.server.prompt_bonus = 0

        clean = copy.deepcopy(record)  # no trailing whitespace: no offset and no extra request
        for message in clean["messages"]:
            if message.get("role") == "user" and isinstance(message.get("content"), list):
                message["content"] = [dict(p, text=p["text"].rstrip()) if p.get("type") == "text" else p
                                      for p in message["content"]]
                break
        report = self.preflight_report("clean", clean)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual((report["whitespace"]["measured"], report["whitespace"]["offset"]), (False, 0))
        self.assertEqual(rows[1]["image_tokens_added"], report["rows"][1]["delta"])
        self.assertEqual(len(self.server.requests), 8)

    def test_preflight_template_whitespace_per_part_trim(self):
        """Gemma 3's template trims every text part on its own: the trailing "\n" is dropped with and
        without an image, so the measured offset is 0 (kept 0/0) and the 0 -> 1 step is the image alone."""
        self.server.trim = "item"
        report = self.preflight_report("gemma")
        self.assertTrue(report["ok"], report["errors"])
        whitespace = report["whitespace"]
        self.assertEqual((whitespace["measured"], whitespace["trailing"], whitespace["trailing_tokens"],
                          whitespace["kept_without_images"], whitespace["kept_with_images"], whitespace["offset"]),
                         (True, "\n", 1, 0, 0, 0))
        rows = report["rows"]
        self.assertEqual([r["whitespace_offset"] for r in rows], [None, 0, 0, 0])
        self.assertEqual(rows[1]["delta"], rows[1]["image_tokens_added"])

    def test_preflight_trailing_whitespace_in_its_own_part(self):
        """The trailing "\n" sent as its own text part: the core copy drops that part instead of sending
        an empty one, and the offset is the same as with the "\n" at the end of the text."""
        record = self.vb.base.query_from_row(self.row)
        user = next(m for m in record["messages"] if m.get("role") == "user" and isinstance(m.get("content"), list))
        last = max(i for i, part in enumerate(user["content"]) if part.get("type") == "text")
        text = user["content"][last]["text"]
        self.assertTrue(text.endswith("\n") and not text.endswith("\n\n"), repr(text[-20:]))
        user["content"][last:last + 1] = [dict(user["content"][last], text=text[:-1]), {"type": "text", "text": "\n"}]
        n_texts = sum(part.get("type") == "text" for part in user["content"])
        for trim, kept, offset in ((True, (0, 1), 1), ("item", (0, 0), 0), (False, (1, 1), 0)):
            self.server.trim = trim
            report = self.preflight_report(f"own-part-{trim}", record)
            self.assertTrue(report["ok"], (trim, report["errors"]))
            whitespace = report["whitespace"]
            self.assertEqual((whitespace["trailing"], whitespace["trailing_tokens"], whitespace["kept_without_images"],
                              whitespace["kept_with_images"], whitespace["offset"]), ("\n", 1) + kept + (offset,), trim)
            core = [body for path, body in self.server.requests if path == "/tokenize" and "messages" in body][4:]
            self.assertEqual(len(core), 2)  # core_0_images, core_1_image
            for body in core:
                content = next(m for m in body["messages"] if m.get("role") == "user")["content"]
                texts = [part for part in content if part.get("type") == "text"]
                self.assertEqual(len(texts), n_texts - 1)  # the "\n" part is dropped, not sent as ""
                self.assertTrue(all(part["text"] for part in texts))
                self.assertEqual(texts[-1]["text"], text[:-1])
        self.server.trim = True

    def test_preflight_failure_stops_before_any_episode(self):
        self.server.break_tokenize = 1
        attempts, directory, args = self.episode()
        with self.assertRaises(SystemExit) as raised:
            asyncio.run(self.vb.main(args))
        self.assertIn("preflight failed", str(raised.exception.code))
        preflight = json.loads((attempts / "vision_preflight.json").read_text())
        self.assertFalse(preflight["ok"])
        self.assertTrue(any("!= chat prompt_tokens" in e for e in preflight["errors"]))
        self.assertFalse((directory / f"{UID}.json").exists())
        self.assertFalse(any(path == "/v1/chat/completions" and body.get("max_tokens") != 1
                             for path, body in self.server.requests))

    def test_preflight_runs_once_per_process(self):
        _, _, args = self.episode("first")
        asyncio.run(self.vb.main(args))
        before = len(self.server.requests)
        attempts, _, args = self.episode("second")
        asyncio.run(self.vb.main(args))
        self.assertFalse((attempts / "vision_preflight.json").exists())
        self.assertFalse(any(body.get("max_tokens") == 1 for _, body in self.server.requests[before:]))

    def test_run_episodes_exit_status(self):
        """Through run_episodes.py: a good preflight runs the episode, a failed one exits 1 first."""
        shard = self.root / "shard.jsonl"
        shard.write_text(json.dumps(self.row) + "\n")
        for broken, status in ((0, 0), (1, 1)):
            self.server.break_tokenize = broken
            attempts = self.root / f"run{broken}" / "attempts"
            run = subprocess.run([sys.executable, str(KIT.parent / "bench" / "run_episodes.py"), "--input", str(shard),
                                  "--out", str(attempts), "--parallel", "1", "--bench-module", "vision_bench",
                                  "--"] + self.bench_args(),
                                 cwd=str(self.root), env=subprocess_env(), capture_output=True, text=True,
                                 timeout=600)
            self.assertEqual(run.returncode, status, run.stderr[-2000:])
            preflight = json.loads((attempts / "vision_preflight.json").read_text())
            self.assertEqual(preflight["ok"], not broken)
            episode = attempts / UID / f"{UID}.json"
            if broken:
                self.assertIn("preflight failed", run.stderr)
                self.assertFalse(episode.exists())
                self.assertFalse((attempts / "episodes.json").exists())
            else:
                self.assertEqual(json.loads(episode.read_text())["result"]["termination"], "terminal")


if __name__ == "__main__":
    unittest.main()
