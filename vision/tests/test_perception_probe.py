"""perception_probe.py against an in-process stub of the vLLM chat endpoint.

Needs murdoku_lab (the lab venv, with the 52f85f1 tree first on PYTHONPATH) and the smoke9 data
(KIT_TEST_DATA: validation.smoke9.both.jsonl, images/, receipt.json); skips otherwise. A lab tree
without .git is accepted through a stamp file this test writes (KIT_LAB_COMMIT_STAMP), and image
tokens use the formula (KIT_IMAGE_TOKENS_SOURCE=formula), as the stub counts with the same formula.
"""

import asyncio
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mock_vllm  # noqa: E402
import probe_grading as G  # noqa: E402
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "bench"))
import run_episodes  # noqa: E402

try:
    import murdoku_lab  # noqa: F401
    HAVE_LAB = True
except ImportError:
    HAVE_LAB = False
DATA = Path(os.environ.get("KIT_TEST_DATA", "/nonexistent"))
SMOKE9 = DATA / "validation.smoke9.both.jsonl"
EXPECTED_COMMIT = "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd"
CASES = ["3ab77f3db998dc35", "1d9e75b35bfe6318", "992c206c4bf740b7"]  # two 6x6 and the 14x14 singleton
ENV_KEYS = ("KIT_LAB_COMMIT_STAMP", "KIT_IMAGE_TOKENS_SOURCE", "PROBE_GROUPS", "PROBE_PERMUTATION",
            "PROBE_FULL_DIR", "INPUT", "RUN_NAME")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class StubServer:
    """Chat completions only. prompt_tokens = mock_vllm.count_tokens (image tokens by the formula, text
    rendered with the template's content |trim), so V - N is exactly the image tokens. Replies with the truth of the case
    the image shows (S1 sha), else of the case the text names; no image and no scene -> {"areas": []}."""

    def __init__(self, queries, text_queries, asset_root, image_tokens):
        self.tok = image_tokens
        self.by_sha, self.by_text, self.full_texts = {}, {}, set()
        for case_id, q in queries.items():
            self.by_sha[sha((asset_root / f"images/{case_id}-fluent.png").read_bytes())] = q
            self.by_text[G.vision_text(q)] = q
            self.by_text[G.text_text(q, G.scene_block(text_queries[case_id]))] = q
            self.by_text[G.full_text(q)] = q
            self.full_texts.add(G.full_text(q))
        self.requests, self.fail, self.lock = [], None, threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with stub.lock:
                    stub.requests.append({"path": self.path, "body": body})
                if self.path != "/v1/chat/completions" or (stub.fail and stub.fail(body)):
                    return self.reply(500, {"error": "stub failure"})
                self.reply(200, stub.answer(body))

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
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def answer(self, body):
        parts = body["messages"][1]["content"]
        urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        text = next(p["text"] for p in parts if p["type"] == "text")
        # mock_vllm's tokenizer: formula image tokens and Qwen3.5's content |trim (see its docstring).
        prompt = mock_vllm.count_tokens({"messages": body["messages"],
                                         "chat_template_kwargs": body.get("chat_template_kwargs")})
        q = None
        for url in urls:
            data = self.tok.data_url_bytes(url)
            q = q or self.by_sha.get(sha(data))
        if urls and q is None:  # the 2x image: match the case by its text
            q = self.by_text.get(text)
        if not urls and "COMPACT SCENE" in text:
            q = self.by_text.get(text)
        if q is None:
            answer = {"areas": []}
        elif text in self.full_texts:
            answer = G.truth_full(q)
        else:
            answer = G.truth(q)
        content = json.dumps(answer)
        thinking = body["chat_template_kwargs"]["enable_thinking"]
        if thinking:
            content = "```json\n" + content + "\n```"
        return {"choices": [{"message": {"role": "assistant", "content": content,
                                         "reasoning": "mock" if thinking else None},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": len(content) // 4,
                          "total_tokens": prompt + len(content) // 4}}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@unittest.skipUnless(HAVE_LAB, "murdoku_lab is not importable (run with the lab venv, see README)")
@unittest.skipUnless(SMOKE9.is_file(), "set KIT_TEST_DATA to a directory with validation.smoke9.both.jsonl")
class PerceptionProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.saved_env = {k: os.environ.get(k) for k in ENV_KEYS}
        if not os.environ.get("KIT_LAB_COMMIT_STAMP"):
            stamp = cls.root / "lab_stamp.json"
            stamp.write_text(json.dumps({"commit": EXPECTED_COMMIT, "note": "test: lab tree without .git"}))
            os.environ["KIT_LAB_COMMIT_STAMP"] = str(stamp)
        os.environ["KIT_IMAGE_TOKENS_SOURCE"] = "formula"
        try:
            import perception_probe
            import image_tokens
        except ImportError as exc:
            cls.restore_env()
            raise unittest.SkipTest(f"kit module missing: {exc}")
        except SystemExit as exc:
            cls.restore_env()
            raise unittest.SkipTest(f"lab commit check failed: {exc}")
        cls.pp, cls.tok = perception_probe, image_tokens
        rows = [json.loads(line) for line in SMOKE9.read_text().splitlines() if line.strip()]
        cls.rows = {r["query"]["paired_case_id"]: r for r in rows if r["query"]["murdoku_observation"] == "vision"}
        cls.text = {r["query"]["paired_case_id"]: r["query"] for r in rows
                    if r["query"]["murdoku_observation"] == "text"}
        cls.queries = {c: r["query"] for c, r in cls.rows.items()}
        receipt = json.loads((DATA / "receipt.json").read_text())["files"]
        cls.permutation = cls.root / "probe_permutation.json"
        pair = {CASES[0]: CASES[1], CASES[1]: CASES[0]}
        cls.permutation.write_text(json.dumps({
            "schema": "kit.probe-permutation/1", "sizes": {"6x6": 2, "14x14": 1}, "singletons": [CASES[2]],
            "pairs": {c: {"image_case": o, "image": f"images/{o}-fluent.png", "sha256": receipt[f"images/{o}-fluent.png"]}
                      for c, o in pair.items()}}))
        cls.stub = StubServer(cls.queries, cls.text, DATA, image_tokens)
        cls.endpoint = cls.root / "endpoint.json"
        cls.endpoint.write_text(json.dumps({"base_url": f"http://127.0.0.1:{cls.stub.port}/v1", "model": "stub/model"}))

    @classmethod
    def restore_env(cls):
        for k, v in cls.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    @classmethod
    def tearDownClass(cls):
        cls.stub.close()
        cls.restore_env()
        cls.tmp.cleanup()

    def setUp(self):
        for k in ("PROBE_GROUPS", "PROBE_PERMUTATION", "PROBE_FULL_DIR", "INPUT", "RUN_NAME"):
            os.environ.pop(k, None)
        self.stub.fail = None
        self.stub.requests.clear()
        self.work = Path(tempfile.mkdtemp(dir=self.root))

    def write_input(self, cases, name="shard.jsonl"):
        path = self.work / name
        path.write_text("".join(json.dumps(self.rows[c]) + "\n" for c in cases))
        return path

    def bench_argv(self, *extra):
        """The flags run_shard.sh passes for the probe profile, plus --asset-root."""
        return ["--endpoint", str(self.endpoint), "--seed", "42", "--temperature", "1.0", "--top-p", "0.95",
                "--top-k", "20", "--min-p", "0", "--presence-penalty", "0", "--repetition-penalty", "1",
                "--tokens", "16384", "--turns", "1", "--context", "65536", "--context-clear",
                "--clear-trigger", "49152", "--clear-target", "32768", "--generation-limit", "300000",
                "--request-timeout", "1800", "--workspace", "--python-timeout", "120", "--thinking",
                "--asset-root", str(DATA), *extra]

    def run_direct(self, cases, *extra):
        shard = self.write_input(cases)
        out = self.work / "out"
        args = self.pp.p.parse_args(["--input", str(shard), "--out", str(out), "--parallel", "1"]
                                    + self.bench_argv(*extra))
        asyncio.run(self.pp.main(args))
        return out

    def probe(self, directory, uid):
        return json.loads((directory / f"{uid}.probe.json").read_text())

    def test_lenient_parser_accepts_the_run_shard_argv(self):
        ns = self.pp.p.parse_args(["--input", "q.jsonl", "--out", "o", "--parallel", "1"]
                                  + self.bench_argv() + ["--top-k", "-1", "--preserve-thinking"])
        self.assertEqual((ns.input, ns.out, ns.parallel, ns.seed, ns.request_timeout), ("q.jsonl", "o", 1, 42, 1800))
        self.assertEqual(ns.asset_root, str(DATA))
        self.assertEqual(ns.endpoint, str(self.endpoint))
        for flag in ("--thinking", "--context-clear", "--workspace", "--tokens", "--top-k", "-1", "--preserve-thinking"):
            self.assertIn(flag, ns.ignored)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.pp.p.parse_args(["--out", "o"])  # --input and --endpoint stay required

    def test_parse_groups(self):
        self.assertEqual(self.pp.parse_groups(None), ["V-off", "N-off", "T-off", "S-off", "V-on"])
        self.assertEqual(self.pp.parse_groups("VF,V2,V"), ["V-off", "V2-off", "VF-off"])
        with self.assertRaises(SystemExit):
            self.pp.parse_groups("V-off,X-off")

    def test_three_rows_all_groups_except_vf(self):
        os.environ.update(PROBE_GROUPS="V-off,V2-off,V-on,T-off,S-off,N-off",
                          PROBE_PERMUTATION=str(self.permutation), RUN_NAME="stub.probe.vision-smoke")
        shard = self.write_input(CASES)
        os.environ["INPUT"] = str(shard)
        out = self.work / "attempts"
        run_episodes.main(["--input", str(shard), "--out", str(out), "--parallel", "2",
                           "--bench-module", "perception_probe", "--"] + self.bench_argv())
        for case_id in CASES:
            uid = case_id + "-vision"
            self.assertFalse((out / uid / f"{uid}.json").exists(), "the probe never writes <uid>.json")
            res = self.probe(out / uid, uid)
            q = self.queries[case_id]
            self.assertEqual(res["schema"], "kit.probe-result/1")
            self.assertEqual((res["uid"], res["paired_case_id"], res["model"], res["run_name"]),
                             (uid, case_id, "stub/model", "stub.probe.vision-smoke"))
            self.assertEqual(res["band"], q["murdoku_case"]["target_band"])
            self.assertEqual(res["lab"]["commit"], EXPECTED_COMMIT)
            self.assertEqual(set(res["sha256"]), {"perception_probe.py", "probe_grading.py"})
            self.assertEqual(res["groups_requested"], ["V-off", "N-off", "T-off", "S-off", "V2-off", "V-on"])
            groups = res["groups"]
            self.assertEqual(list(groups), list(self.pp.GROUPS))
            self.assertEqual((groups["VF-off"]["status"], groups["VF-off"]["skip_reason"]),
                             ("skipped", "not in PROBE_GROUPS"))
            v, n, t, v2, on = (groups[g] for g in ("V-off", "N-off", "T-off", "V2-off", "V-on"))
            for g in (v, n, t, v2, on):
                self.assertEqual(g["status"], "ok")
                self.assertEqual(g["text_sha256"], sha(g["text"].encode()))
            self.assertEqual(v["text"], n["text"])
            self.assertIsNone(n["image"])
            self.assertIn(G.scene_block(self.text[case_id]), t["text"])
            self.assertEqual(v["image"]["source"], f"images/{case_id}-fluent.png")
            own = (DATA / v["image"]["source"]).read_bytes()
            self.assertEqual(v["image"]["sha256"], sha(own))
            w, h = self.tok.png_size(own)
            self.assertEqual((v2["image"]["width"], v2["image"]["height"]), (2 * w, 2 * h))
            self.assertEqual(v2["image"]["source"], f"2x nearest of images/{case_id}-fluent.png")
            import png_util
            self.assertEqual(v2["image"]["sha256"], sha(png_util.upscale_nearest(own, 2)))
            self.assertEqual(on["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "thinking": True,
                                              "max_tokens": 16384, "seed": 42})
            self.assertEqual(on["response"]["reasoning"], "mock")
            for g in (v, v2, on, t):
                obj, err = G.parse_response(g["response"]["content"])
                self.assertTrue(G.grade(obj, q)["board_exact"], (case_id, err))
            self.assertEqual(G.parse_response(n["response"]["content"])[0], {"areas": []})
            canary = res["canary"]
            self.assertEqual(canary["expected_source"], "formula")
            self.assertIs(canary["ok"], True)
            self.assertEqual(canary["requests"], {})  # N-off ran, so no canary-only request
            self.assertEqual(canary["checks"]["V-off"]["expected"], self.tok.formula_tokens(w, h))
            self.assertEqual(canary["checks"]["V2-off"]["measured"], self.tok.formula_tokens(2 * w, 2 * h))
            s = groups["S-off"]
            if case_id == CASES[2]:
                self.assertEqual((s["status"], s["skip_reason"]), ("skipped", "no other puzzle of this size"))
                self.assertNotIn("S-off", canary["checks"])
            else:
                other = CASES[1] if case_id == CASES[0] else CASES[0]
                self.assertEqual((s["image"]["source"], s["image"]["image_case"]), (f"images/{other}-fluent.png", other))
                self.assertEqual(s["text"], v["text"])  # this puzzle's text, the other puzzle's picture
                obj, _ = G.parse_response(s["response"]["content"])
                self.assertFalse(G.grade(obj, q)["board_exact"])
                self.assertTrue(G.grade(obj, self.queries[other])["board_exact"])
                self.assertIs(canary["checks"]["S-off"]["ok"], True)
        bodies = [r["body"] for r in self.stub.requests]
        self.assertEqual(len(bodies), 6 * 2 + 5)
        for b in bodies:
            self.assertNotIn("tools", b)
            self.assertEqual((b["model"], b["seed"]), ("stub/model", 42))
            self.assertEqual(b["messages"][0], {"role": "system", "content": G.SYSTEM})
        off = [b for b in bodies if not b["chat_template_kwargs"]["enable_thinking"]]
        self.assertTrue(all(b["temperature"] == 0.0 and b["max_tokens"] == 4096 and "top_k" not in b for b in off))

    def test_http_error_writes_the_probe_then_fails_the_uid(self):
        os.environ["PROBE_GROUPS"] = "V,V-on,N"
        self.stub.fail = lambda body: body["chat_template_kwargs"]["enable_thinking"]
        shard = self.write_input([CASES[1]])
        out = self.work / "attempts"
        run_episodes.main(["--input", str(shard), "--out", str(out), "--parallel", "1",
                           "--bench-module", "perception_probe", "--"] + self.bench_argv())
        uid = CASES[1] + "-vision"
        res = self.probe(out / uid, uid)
        self.assertEqual(res["groups"]["V-on"]["status"], "http_error")
        self.assertIn("HTTPError", res["groups"]["V-on"]["error"])
        self.assertIsNone(res["groups"]["V-on"]["response"])
        self.assertEqual((res["groups"]["V-off"]["status"], res["groups"]["N-off"]["status"]), ("ok", "ok"))
        self.assertIs(res["canary"]["ok"], True)
        failure = json.loads((out / uid / f"{uid}.json").read_text())["result"]
        self.assertEqual(failure["termination"], "request_or_environment_failure")
        self.assertIn("probe groups failed", failure["error"])
        self.assertIn("V-on", failure["error"])
        with self.assertRaises(RuntimeError):
            self.run_direct([CASES[1]])

    def test_vf_group_and_its_skips(self):
        full = self.work / "full"
        (full / "images").mkdir(parents=True)
        os.environ.update(PROBE_GROUPS="VF", PROBE_FULL_DIR=str(full))
        out = self.run_direct([CASES[0]])  # the full dir is empty: VF is skipped, nothing is sent
        res = self.probe(out, CASES[0] + "-vision")
        self.assertEqual(res["groups"]["VF-off"]["status"], "skipped")
        self.assertIn("no 3ab77f3db998dc35-full-fluent.png", res["groups"]["VF-off"]["skip_reason"])
        self.assertEqual((self.stub.requests, res["canary"]["ok"]), ([], None))

        image = full / "images" / f"{CASES[0]}-full-fluent.png"
        shutil.copy(DATA / f"images/{CASES[0]}-fluent.png", image)  # stands in for a full-page render
        shutil.rmtree(out)
        out = self.run_direct([CASES[0]])
        res = self.probe(out, CASES[0] + "-vision")
        vf = res["groups"]["VF-off"]
        self.assertEqual((vf["status"], vf["image"]["source"]), ("ok", str(image)))
        self.assertEqual(vf["text"], G.full_text(self.queries[CASES[0]]))
        for g in ("V-off", "N-off", "T-off", "S-off", "V2-off", "V-on"):
            self.assertEqual(res["groups"][g]["skip_reason"], "not in PROBE_GROUPS")
        self.assertEqual(list(res["canary"]["requests"]), ["NF"])
        self.assertEqual(res["canary"]["requests"]["NF"]["sampling"]["max_tokens"], 1)
        self.assertIs(res["canary"]["checks"]["VF-off"]["ok"], True)
        self.assertIs(res["canary"]["ok"], True)
        obj, _ = G.parse_response(vf["response"]["content"])
        g = G.grade_full(obj, self.queries[CASES[0]], p_star=G.solvable(obj, self.queries[CASES[0]])["solvable"])
        self.assertTrue(g["board_exact"] and g["clue_all_exact"] and g["p_star_s2"])

        os.environ["PROBE_FULL_DIR"] = ""
        shutil.rmtree(out)
        out = self.run_direct([CASES[0]])
        self.assertEqual(self.probe(out, CASES[0] + "-vision")["groups"]["VF-off"]["skip_reason"],
                         "PROBE_FULL_DIR is empty")

    def test_canary_only_n_request_without_n_off(self):
        os.environ["PROBE_GROUPS"] = "V"
        out = self.run_direct([CASES[1]])
        res = self.probe(out, CASES[1] + "-vision")
        self.assertEqual(res["groups"]["N-off"]["status"], "skipped")
        self.assertEqual(list(res["canary"]["requests"]), ["N"])
        self.assertIs(res["canary"]["checks"]["V-off"]["ok"], True)
        self.assertEqual(len(self.stub.requests), 2)

    def test_input_errors(self):
        os.environ["PROBE_GROUPS"] = "V"
        shard = self.write_input([CASES[0]])
        args = self.pp.p.parse_args(["--input", str(shard), "--out", str(self.work / "o"),
                                     "--endpoint", str(self.endpoint)])
        with self.assertRaisesRegex(ValueError, "asset-root"):
            asyncio.run(self.pp.main(args))
        os.environ["PROBE_GROUPS"] = "S"
        with self.assertRaisesRegex(ValueError, "PROBE_PERMUTATION"):
            self.run_direct([CASES[0]])
        os.environ["PROBE_PERMUTATION"] = str(self.work / "missing.json")
        with self.assertRaisesRegex(ValueError, "vision_prep.py data"):
            self.run_direct([CASES[0]])
        text_row = self.work / "text.jsonl"
        text_row.write_text(json.dumps({"query": self.text[CASES[0]], "rollout": None}) + "\n")
        args = self.pp.p.parse_args(["--input", str(text_row), "--out", str(self.work / "t")] + self.bench_argv())
        with self.assertRaisesRegex(ValueError, "vision row"):
            asyncio.run(self.pp.main(args))
        self.assertEqual(self.stub.requests, [])


if __name__ == "__main__":
    unittest.main()
