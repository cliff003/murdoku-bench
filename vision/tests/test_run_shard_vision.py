"""run_shard.sh with the screenshot variables, end to end without vLLM or a GPU.

"vLLM" is a shell script that only sleeps; this test serves /health itself. The bench
modules are fakes that record the namespace and environment they were given: fakebench
for --bench-module, and a stand-in murdoku_lab.evaluation.tools for the default harness.
Env files come from a dry run of scripts/plan_runs.py. Stdlib only.
"""

import contextlib
import http.server
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
RUN_SHARD = KIT / "bench" / "run_shard.sh"
sys.path.insert(0, str(KIT / "scripts"))
import plan_runs  # noqa: E402

SEEN_KEYS = ("ASSET_ROOT", "BENCH_MODULE", "PROBE_GROUPS", "PROBE_PERMUTATION", "PROBE_FULL_DIR",
             "KIT_VLLM_PYTHON", "RUN_NAME", "MODEL", "REVISION", "INPUT", "OUT")

FAKE_BENCH = textwrap.dedent(
    """
    import argparse, json, os, sys
    from pathlib import Path

    class Lenient(argparse.ArgumentParser):
        def parse_args(self, args=None, namespace=None):
            namespace, rest = self.parse_known_args(args, namespace)
            namespace.ignored = rest
            return namespace

    p = Lenient()
    for flag in ("--input", "--out", "--endpoint", "--asset-root"):
        p.add_argument(flag)
    p.add_argument("--parallel", type=int)
    p.add_argument("--request-timeout", type=int, default=600)

    async def main(args):
        row = json.loads(Path(args.input).read_text().splitlines()[0])
        uid = row.get("query", row)["prompt_uid"]
        out = Path(args.out)
        seen = {"module": __name__, "args": vars(args), "argv": sys.argv,
                "env": {key: os.environ.get(key) for key in %r}}
        (out / "seen.json").write_text(json.dumps(seen))
        result = {"case_id": uid, "reward": 1.0, "termination": "terminal", "turns": 1,
                  "generated_tokens": 1, "seconds": 0.0, "submit_turn": 1, "score": {"solved": True}}
        (out / f"{uid}.json").write_text(json.dumps({"result": result, "events": []}))
    """
) % (SEEN_KEYS,)


class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def log_message(self, *args):
        pass


def query(uid, observation, **extra):
    q = {"prompt_uid": uid, "split": "validation", "murdoku_observation": observation, "messages": []}
    if observation == "vision":
        case = uid.split("-")[0]
        q["messages"] = [{"role": "system", "content": "s"},
                         {"role": "user", "content": [{"type": "text", "text": "t\n"},
                                                      {"type": "image_url", "image_url": {"url": f"images/{case}.png"}}]}]
    q.update(extra)
    return {"query": q, "rollout": None}


@unittest.skipUnless(shutil.which("bash") and shutil.which("curl"), "needs bash and curl")
class RunShardVisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        lib = self.root / "pylib"
        (lib / "murdoku_lab" / "evaluation").mkdir(parents=True)
        (lib / "fakebench.py").write_text(FAKE_BENCH)
        (lib / "murdoku_lab" / "__init__.py").write_text("")
        (lib / "murdoku_lab" / "evaluation" / "__init__.py").write_text("")
        (lib / "murdoku_lab" / "evaluation" / "tools.py").write_text(FAKE_BENCH)
        self.vllm = self.root / "bin" / "vllm"
        self.vllm.parent.mkdir()
        self.vllm.write_text("#!/bin/sh\nexec sleep 600\n")
        self.vllm.chmod(0o755)
        (self.root / "lab").mkdir()
        self.assets = self.root / "hf"
        (self.assets / "images").mkdir(parents=True)
        for case in ("aaa", "bbb"):
            (self.assets / "images" / f"{case}.png").write_bytes(b"\x89PNG fake")
        self.env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(self.root)),
            "PYTHONPATH": str(lib),
            "PYTHONDONTWRITEBYTECODE": "1",  # run_episodes.py imports request_filters from the kit
            "PYTHON": sys.executable,
            "VLLM": str(self.vllm),
            "MURDOKU_LAB": str(self.root / "lab"),
            "PORT": str(self.port),
            "PARALLEL": "1",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def run_shard(self, out, env_file=None, **values):
        env = dict(self.env, OUT=str(out), **values)
        if env_file:
            # as scripts/run_local.sh does: source the env file, then override what the test fakes
            overrides = " ".join(f"{k}={v}" for k, v in values.items())
            command = ["bash", "-c", f'set -a; . "$1"; set +a; {overrides} exec bash "$2"', "_", str(env_file),
                       str(RUN_SHARD)]
        else:
            command = ["bash", str(RUN_SHARD)]
        return subprocess.run(command, env=env, cwd=self.root, capture_output=True, text=True, timeout=120)

    def finished(self, proc, out):
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        manifest = json.loads((out / "manifest.json").read_text())
        done = json.loads((out / "done.json").read_text())
        self.assertEqual(done["exit_status"], 0)
        return manifest

    def seen(self, out, uid):
        return json.loads((out / "attempts" / uid / "seen.json").read_text())

    def test_bench_module_before_separator_and_asset_root_after(self):
        rows = [query("ccc", "text"), query("aaa-vision", "vision", murdoku_view="board"), query("bbb-vision", "vision")]
        out = self.root / "out-vision"
        proc = self.run_shard(out, MODEL="fake/model", INPUT=str(self.write("mixed.jsonl", rows)),
                              ASSET_ROOT="hf", BENCH_MODULE="fakebench", PROBE_GROUPS="V-off,T-off",
                              PROBE_PERMUTATION="/abs/probe_permutation.json")
        manifest = self.finished(proc, out)
        absolute = str(self.assets)
        seen = self.seen(out, "aaa-vision")
        self.assertEqual(seen["module"], "fakebench")
        self.assertEqual(os.path.realpath(seen["args"]["asset_root"]), os.path.realpath(absolute))
        self.assertTrue(os.path.isabs(seen["args"]["asset_root"]))
        self.assertEqual(seen["env"]["ASSET_ROOT"], seen["args"]["asset_root"])
        self.assertEqual(seen["env"]["PROBE_GROUPS"], "V-off,T-off")
        self.assertEqual(seen["env"]["KIT_VLLM_PYTHON"], str(self.vllm.parent / "python"))
        self.assertNotIn("--bench-module", seen["args"]["ignored"])  # the harness parser never sees it
        self.assertIn("--bench-module", seen["argv"][:seen["argv"].index("--")])
        command = manifest["bench_command"]
        own, _, bench = command.partition(" -- ")
        self.assertIn("--bench-module fakebench", own)
        self.assertNotIn("--bench-module", bench)
        self.assertIn(f"--asset-root {seen['args']['asset_root']}", bench)
        self.assertNotIn("--asset-root", own)
        self.assertEqual(manifest["asset_root"], seen["args"]["asset_root"])
        self.assertEqual(manifest["bench_module"], "fakebench")
        self.assertEqual(manifest["input_rows"], 3)
        self.assertEqual(manifest["input_observations"], {"text": 1, "vision": 2})
        self.assertEqual(manifest["input_views"], {"board": 1})
        self.assertEqual(manifest["probe_groups"], "V-off,T-off")
        self.assertEqual(manifest["probe_permutation"], "/abs/probe_permutation.json")
        self.assertIsNone(manifest["probe_full_dir"])

    def test_text_run_is_unchanged(self):
        out = self.root / "out-text"
        shard = self.write("text.jsonl", [query("ccc", "text"), query("ddd", "text")])
        manifest = self.finished(self.run_shard(out, MODEL="fake/model", INPUT=str(shard)), out)
        seen = self.seen(out, "ccc")
        self.assertEqual(seen["module"], "murdoku_lab.evaluation.tools")  # the default harness
        self.assertIsNone(seen["args"]["asset_root"])
        legacy = (
            f"python {KIT / 'bench'}/run_episodes.py --input {shard} --out {out}/attempts --parallel 1"
            f" --episode-timeout 0 -- --endpoint {out}/endpoint.json --seed 42 --temperature 0.7 --top-p 0.9"
            " --top-k -1 --min-p 0 --presence-penalty 0 --repetition-penalty 1 --tokens 10240 --turns 100"
            " --context 65536 --context-clear --clear-trigger 49152 --clear-target 32768 --generation-limit 300000"
            " --request-timeout 1800 --workspace --python-timeout 120"
        )
        self.assertEqual(manifest["bench_command"].replace(os.path.realpath(self.root), str(self.root)),
                         legacy.replace(os.path.realpath(self.root), str(self.root)))
        self.assertEqual(manifest["bench_module"], "murdoku_lab.evaluation.tools")
        self.assertEqual(manifest["input_observations"], {"text": 2, "vision": 0})
        self.assertEqual(manifest["input_views"], {})
        for key in ("asset_root", "probe_groups", "probe_permutation", "probe_full_dir"):
            self.assertIsNone(manifest[key])

    def test_missing_asset_root_exits_2(self):
        out = self.root / "out-missing"
        proc = self.run_shard(out, MODEL="fake/model", INPUT=str(self.write("v.jsonl", [query("aaa-vision", "vision")])),
                              ASSET_ROOT="/nonexistent")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ASSET_ROOT /nonexistent is not a directory", proc.stderr)
        self.assertFalse(out.exists())

    def test_env_files_from_submit_dry_run(self):
        """The plan's P0 mock check: dry-run env files carry both flags to the right place."""
        shard = self.write("smoke.jsonl", [query("aaa-vision", "vision"), query("bbb-vision", "vision")])
        permutation = self.root / "probe_permutation.json"
        permutation.write_text("{}")
        jobs = self.root / "jobs"
        cases = {
            "qwen3.5-4b-think.native.vision-smoke": ["--profile", "native", "--bench-module", "vision_bench",
                                                     "--smoke-turns", "50"],
            "qwen3.5-4b-think.probe.vision-smoke": ["--profile", "probe", "--bench-module", "perception_probe",
                                                    "--probe-permutation", str(permutation)],
        }
        for label, flags in cases.items():
            with self.subTest(label=label), contextlib.redirect_stdout(io.StringIO()):
                plan_runs.main(["--input", str(shard), "--set-name", "vision", "--smoke", "--asset-root",
                                       str(self.assets), "--runs", "qwen3.5-4b-think", "--jobs-dir", str(jobs), *flags])
            env_file = jobs / f"{label}.env"
            values = dict(line[len("export "):].split("=", 1) for line in env_file.read_text().splitlines())
            out = self.root / f"out-{label}"
            # the real kit modules import the pinned lab; the fake takes their place, everything else is as written
            manifest = self.finished(self.run_shard(out, env_file=env_file, BENCH_MODULE="fakebench"), out)
            seen = self.seen(out, "aaa-vision")
            self.assertEqual(seen["args"]["asset_root"], values["ASSET_ROOT"])
            self.assertEqual(manifest["asset_root"], values["ASSET_ROOT"])
            self.assertEqual(manifest["run_name"], label)
            self.assertEqual(manifest["input_observations"], {"text": 0, "vision": 2})
            own, _, bench = manifest["bench_command"].partition(" -- ")
            self.assertIn("--bench-module fakebench", own)
            self.assertIn("--asset-root " + values["ASSET_ROOT"], bench)
            if "probe" in label:
                self.assertEqual(seen["env"]["PROBE_GROUPS"], "V-off,V2-off,V-on,T-off,S-off,N-off")
                self.assertEqual(seen["env"]["PROBE_PERMUTATION"], str(permutation.resolve()))
                self.assertEqual(manifest["protocol"]["turns"], "1")
                self.assertIn("--turns 1", bench)
            else:
                self.assertEqual(seen["env"]["PROBE_GROUPS"], "")
                self.assertIn("--turns 50 ", bench)
                self.assertIn("--context-feedback", bench)


if __name__ == "__main__":
    unittest.main()
