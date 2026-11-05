"""Mock end-to-end test of the screenshot track.

Runs the real pipeline against vision/tests/mock_vllm.py instead of vLLM, as a GPU job would:

  1. vision_prep.py data / vt --all / vx --selftest (append, replace); make_shards.py on the VT rows;
     perception_probe_selftest.py on the 9 cases
  2. scripts/plan_runs.py dry runs (env files) for the episode, VX-T and probe sets, and
     check_assets.py on each of their inputs as scripts/run_local.sh runs it (plus a corrupted copy)
  3. bench/run_shard.sh sourcing each env file, with VLLM = a wrapper around mock_vllm.py:
       episodes  V 6x6, V 9x9, V 14x14, VT 6x6, VX 7x7 (vision_bench): scripted board / place +
                 check + board / submit, frames rendered by kit_raster (resvg)
       VX-T      one text row through the default harness
       probe     3 vision rows (6x6, 6x6, 14x14) through perception_probe, groups of qwen3.8-27b-think
       stress    two 6x6 episodes with CLEAR_TRIGGER 4000 / CLEAR_TARGET 3500 (context clearing)
  4. vision_report.py grade-probe, check (expected exit 0, #14-19 N/A) and compare
  5. a probe whose own-image transcription of one case is wrong (areas 1 and 2 swapped):
     grade-probe board_exact false for it, vision_prep.py vx --probe on those files, check #13
  6. negative runs: /tokenize count +1 (preflight fails, run_shard exits 1, check #3 FAIL),
     HTTP 500 for V-on (probe.json + failure record, check #1 FAIL), check without the
     --allow-test-stamp / --allow-formula-tokens flags (#3 and #4 FAIL)

The whole pipeline runs once in setUpClass (about 2 minutes: run_shard.sh polls the server every
10 s); each test method asserts one part of the outputs.

Opt-in: it runs only with KIT_TEST_E2E=1, under a Python that imports murdoku_lab (the lab venv),
and otherwise skips, so `python3 -m unittest discover -s tests` stays fast and stdlib-only.
scripts/self_test.py --track vision sets everything up. Environment:

  KIT_TEST_E2E=1          required
  KIT_TEST_QUERIES        JSONL holding the text and vision rows of the 9 smoke cases (default
                          $KIT_TEST_DATA/validation.smoke9.both.jsonl; or data/hf/query_rollouts.jsonl,
                          which the test filters down to those 9 cases)
  KIT_TEST_ASSET_ROOT     directory with images/ and receipt.json (default $KIT_TEST_DATA)
  KIT_TEST_E2E_OUT        keep all outputs here (a new or empty directory); default: a temp dir, removed
  KIT_TEST_STDLIB_PYTHON  Python for the stdlib scripts and the mock (default python3 if >= 3.9)
  plus what vision_bench needs: KIT_NODE, KIT_RASTER_ROOT (dir with node_modules/@resvg; default
  vision/raster), KIT_FONTS_MANIFEST (default vision/raster/fonts.json), and
  KIT_LAB_COMMIT_STAMP for a lab tree without .git. The test always sets
  KIT_IMAGE_TOKENS_SOURCE=formula: the mock counts image tokens with the formula.
"""

import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
ROOT = KIT.parent
BENCH = ROOT / "bench"
SCRIPTS = ROOT / "scripts"
MOCK = Path(__file__).resolve().parent / "mock_vllm.py"
KIT_MODULES = ("lab_commit", "image_tokens", "kit_raster", "png_util", "probe_grading",
               "vision_bench", "perception_probe", "vision_prep", "vision_report", "check_assets",
               "perception_probe_selftest")

SMOKE = ["02bc0acba9a332f6", "0a77ca3141da1134", "0d7718d2f6161912", "1a381ce48cb9d2ca",
         "1b2ca4c3f9dfb780", "1d9e75b35bfe6318", "239dbb65d3c9d06d", "3ab77f3db998dc35",
         "992c206c4bf740b7"]
EPISODES = ["3ab77f3db998dc35-vision", "02bc0acba9a332f6-vision", "992c206c4bf740b7-vision",
            "1d9e75b35bfe6318-vision-vt", "0d7718d2f6161912-vision-vx"]
VXT = "1a381ce48cb9d2ca-vxt"
PROBE_CASES = ["3ab77f3db998dc35", "1d9e75b35bfe6318", "992c206c4bf740b7"]
STRESS = ["3ab77f3db998dc35-vision", "1d9e75b35bfe6318-vision-vt"]
CORRUPT = "3ab77f3db998dc35"
SINGLETON = "992c206c4bf740b7"

EPISODE_RUN = "qwen3.5-4b-think"
PROBE_RUN = "qwen3.8-27b-think"
SMOKE_FLAGS = ["--profile", "native", "--smoke", "--smoke-turns", "50", "--smoke-gen-limit", "300000",
               "--hours", "3"]


def _env_path(name, default=None):
    value = os.environ.get(name)
    if value:
        return Path(value)
    return default


def _queries_file():
    data = _env_path("KIT_TEST_DATA")
    return _env_path("KIT_TEST_QUERIES", data / "validation.smoke9.both.jsonl" if data else None)


def _asset_root():
    return _env_path("KIT_TEST_ASSET_ROOT", _env_path("KIT_TEST_DATA"))


def skip_reason():
    if os.environ.get("KIT_TEST_E2E") != "1":
        return "set KIT_TEST_E2E=1 to run the mock end-to-end test (scripts/self_test.py --track vision)"
    if importlib.util.find_spec("murdoku_lab") is None:
        return "murdoku_lab is not importable (run with the lab venv)"
    missing = [name for name in KIT_MODULES if not (KIT / f"{name}.py").is_file()
               and importlib.util.find_spec(name) is None]
    if missing:
        return f"kit modules missing: {missing}"
    queries, assets = _queries_file(), _asset_root()
    if not (queries and queries.is_file()):
        return "set KIT_TEST_QUERIES or KIT_TEST_DATA (validation.smoke9.both.jsonl)"
    if not (assets and (assets / "images").is_dir() and (assets / "receipt.json").is_file()):
        return "set KIT_TEST_ASSET_ROOT or KIT_TEST_DATA (images/ and receipt.json)"
    if not os.environ.get("KIT_NODE") and not shutil.which("node"):
        return "no node: set KIT_NODE"
    return None


def _stdlib_python():
    chosen = os.environ.get("KIT_TEST_STDLIB_PYTHON") or shutil.which("python3")
    if chosen:
        probe = subprocess.run([chosen, "-c", "import sys; print(sys.version_info >= (3, 9))"],
                               capture_output=True, text=True)
        if probe.stdout.strip() == "True":
            return chosen
    return sys.executable


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _uid(row):
    return row.get("query", row)["prompt_uid"]


def _write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _png_size(path):
    data = Path(path).read_bytes()[:24]
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", data[16:24])


class Pipeline:
    """Runs every step once and keeps the outputs; failures are recorded, not raised."""

    def __init__(self, out):
        self.out = out
        self.data = out / "data"
        self.logs = out / "logs"
        self.jobs = out / "jobs"
        for directory in (self.data, self.logs, self.jobs):
            directory.mkdir(parents=True, exist_ok=True)
        self.py = sys.executable
        self.py3 = _stdlib_python()
        self.queries_src = _queries_file()
        self.assets = _asset_root().resolve()
        spec = importlib.util.find_spec("murdoku_lab")
        self.lab = Path(spec.origin).resolve().parents[1]
        self.stamp = not (self.lab / ".git").exists()
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", KIT_IMAGE_TOKENS_SOURCE="formula")
        self.results = {}
        bin_dir = out / "bin"
        bin_dir.mkdir(exist_ok=True)
        self.vllm = bin_dir / "vllm"
        self.vllm.write_text("#!/bin/sh\n# Fake vLLM: vllm serve MODEL ... --port P -> tests/mock_vllm.py\n"
                             f"exec {shlex.quote(self.py3)} {shlex.quote(str(MOCK))} \"$@\"\n")
        self.vllm.chmod(0o755)

    def run(self, name, cmd, env=None, cwd=None):
        proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd or self.out), env=env or self.env,
                              capture_output=True, text=True)
        (self.logs / f"{name}.log").write_text(
            f"$ {shlex.join([str(c) for c in cmd])}\nexit {proc.returncode}\n--- stdout\n{proc.stdout}"
            f"\n--- stderr\n{proc.stderr}", encoding="utf-8")
        self.results[name] = proc
        return proc

    def vision_report(self, name, *args):
        return self.run(name, [self.py, KIT / "vision_report.py", *args])

    def submit(self, name, *args):
        return self.run(name, [self.py3, SCRIPTS / "plan_runs.py", "--jobs-dir", self.jobs, *args])

    @staticmethod
    def env_values(env_file):
        values = {}
        for line in Path(env_file).read_text().splitlines():
            if line.startswith("export ") and "=" in line:
                key, value = line[len("export "):].split("=", 1)
                values[key] = value
        return values

    def check_assets(self, name, env_file, asset_root=None):
        """check_assets.py as scripts/run_local.sh calls it (python -I, the job's env values)."""
        if not Path(env_file).is_file():
            return None
        values = {k: (shlex.split(v) or [""])[0] for k, v in self.env_values(env_file).items()}
        cmd = [self.py, "-I", "-B", KIT / "check_assets.py", "--input", values["INPUT"]]
        root = asset_root or values.get("ASSET_ROOT")
        cmd += ["--asset-root", root] if root else []
        cmd += ["--permutation", values["PROBE_PERMUTATION"]] if values.get("PROBE_PERMUTATION") else []
        cmd += ["--full-dir", values["PROBE_FULL_DIR"]] if values.get("PROBE_FULL_DIR") else []
        return self.run(name, cmd)

    def shard(self, name, env_file, results_dir, mock_env=None, overrides=None):
        """run_shard.sh as scripts/run_local.sh runs it: source the env file, then run (a fresh OUT)."""
        if not Path(env_file).is_file():  # its plan_runs.py dry run failed; see that step's log
            return None, self.out / results_dir / Path(env_file).stem / "local"
        values = self.env_values(env_file)
        run_name = shlex.split(values["RUN_NAME"])[0]
        out = self.out / results_dir / run_name / "local"
        env = dict(self.env, VLLM=str(self.vllm), MURDOKU_LAB=str(self.lab), PYTHON=self.py,
                   PORT=str(_free_port()), OUT=str(out), MOCK_ASSET_ROOT=str(self.assets),
                   MOCK_QUERIES=shlex.split(values["INPUT"])[0], MOCK_LOG=str(self.logs / f"{name}.mock.jsonl"))
        env.update(mock_env or {})
        exports = "".join(f"export {key}={shlex.quote(str(value))}; " for key, value in (overrides or {}).items())
        script = f"set -a; . {shlex.quote(str(env_file))}; set +a; {exports}exec bash {shlex.quote(str(BENCH / 'run_shard.sh'))}"
        proc = self.run(name, ["bash", "-c", script], env=env)
        return proc, out

    # ------------------------------------------------------------------ steps
    def prepare(self):
        rows = [row for row in _rows(self.queries_src)
                if row.get("query", row).get("paired_case_id") in SMOKE
                and row.get("query", row).get("split", "validation") == "validation"
                and _uid(row) in set(SMOKE) | {c + "-vision" for c in SMOKE}]
        self.queries = self.data / "smoke9.both.jsonl"
        _write_rows(self.queries, rows)
        d = self.data
        self.run("prep_data", [self.py3, KIT / "vision_prep.py", "data", self.queries,
                               "--out", d / "validation.vision.jsonl", "--asset-root", self.assets])
        self.run("prep_vt", [self.py, KIT / "vision_prep.py", "vt", "--all", "--vision", d / "validation.vision.jsonl",
                             "--text", self.queries, "--out", d / "vt.jsonl"])
        self.run("prep_vx_append", [self.py, KIT / "vision_prep.py", "vx", "--mode", "append", "--selftest",
                                    "--base", d / "validation.vision.jsonl", "--out", d / "vx.jsonl"])
        self.run("prep_vx_replace", [self.py, KIT / "vision_prep.py", "vx", "--mode", "replace", "--selftest",
                                     "--base", d / "validation.vision.jsonl", "--text", self.queries,
                                     "--out", d / "vxt.jsonl"])
        self.run("make_shards_vt", [self.py3, BENCH / "make_shards.py", d / "vt.jsonl", "--observation", "vision",
                                    "--shards", "2", "--out", self.out / "shards-vt"])
        # Without -I here: PYTHONPATH must put the lab under test first.
        self.run("probe_selftest", [self.py, KIT / "perception_probe_selftest.py", self.queries,
                                    "--asset-root", self.assets, "--expect", len(SMOKE),
                                    "--out", self.out / "probe-selftest"])
        by_uid = {}
        for name in ("validation.vision.jsonl", "vt.jsonl", "vx.jsonl", "vxt.jsonl"):
            if (d / name).is_file():
                by_uid.update({_uid(row): row for row in _rows(d / name)})
        _write_rows(d / "episodes.jsonl", [by_uid[uid] for uid in EPISODES if uid in by_uid])
        _write_rows(d / "vxt1.jsonl", [by_uid[VXT]] if VXT in by_uid else [])
        _write_rows(d / "probe3.jsonl", [by_uid[c + "-vision"] for c in PROBE_CASES if c + "-vision" in by_uid])
        _write_rows(d / "stress.jsonl", [by_uid[uid] for uid in STRESS if uid in by_uid])
        self.by_uid = by_uid

    def dry_runs(self):
        d, assets = self.data, self.assets
        self.submit("submit_episodes", "--input", d / "episodes.jsonl", "--set-name", "vision", *SMOKE_FLAGS,
                    "--bench-module", "vision_bench", "--asset-root", assets, "--runs", EPISODE_RUN)
        self.submit("submit_vxt", "--input", d / "vxt1.jsonl", "--set-name", "text1vxt", *SMOKE_FLAGS,
                    "--runs", EPISODE_RUN)
        self.submit("submit_probe", "--input", d / "probe3.jsonl", "--set-name", "vision", "--profile", "probe",
                    "--smoke", "--hours", "1", "--bench-module", "perception_probe", "--asset-root", assets,
                    "--probe-permutation", d / "probe_permutation.json", "--runs", PROBE_RUN)
        self.submit("submit_stress", "--input", d / "stress.jsonl", "--set-name", "visionstress", *SMOKE_FLAGS,
                    "--bench-module", "vision_bench", "--asset-root", assets, "--runs", EPISODE_RUN)
        self.env_files = {
            "episodes": self.jobs / f"{EPISODE_RUN}.native.vision-smoke.env",
            "vxt": self.jobs / f"{EPISODE_RUN}.native.text1vxt-smoke.env",
            "probe": self.jobs / f"{PROBE_RUN}.probe.vision-smoke.env",
            "stress": self.jobs / f"{EPISODE_RUN}.native.visionstress-smoke.env",
        }

    def check_all_assets(self):
        f = self.env_files
        for key in ("episodes", "vxt", "probe"):
            self.check_assets(f"assets_{key}", f[key])
        # A copy of the episode images with one byte of one image changed: the receipt catches it.
        bad = self.out / "assets-corrupt"
        (bad / "images").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.assets / "receipt.json", bad / "receipt.json")
        for uid in EPISODES:
            case = uid.split("-")[0]
            shutil.copyfile(self.assets / "images" / f"{case}-fluent.png", bad / "images" / f"{case}-fluent.png")
        target = bad / "images" / f"{CORRUPT}-fluent.png"
        data = bytearray(target.read_bytes())
        data[-20] ^= 0xFF
        target.write_bytes(bytes(data))
        self.check_assets("assets_corrupt", f["episodes"], asset_root=bad)

    def shards(self):
        f = self.env_files
        self.dirs = {}
        _, self.dirs["episodes"] = self.shard("shard_episodes", f["episodes"], "results")
        _, self.dirs["vxt"] = self.shard("shard_vxt", f["vxt"], "results")
        _, self.dirs["probe"] = self.shard("shard_probe", f["probe"], "results")
        _, self.dirs["stress"] = self.shard("shard_stress", f["stress"], "stress",
                                            overrides={"CLEAR_TRIGGER": 4000, "CLEAR_TARGET": 3500})
        _, self.dirs["corrupt"] = self.shard("shard_probe_corrupt", f["probe"], "corrupt",
                                             mock_env={"MOCK_CORRUPT_CASES": CORRUPT})
        _, self.dirs["neg_tokenize"] = self.shard("shard_neg_tokenize", f["episodes"], "neg-tokenize",
                                                  mock_env={"MOCK_BREAK_TOKENIZE": "1"})
        _, self.dirs["neg_http"] = self.shard("shard_neg_http", f["probe"], "neg-http",
                                              mock_env={"MOCK_HTTP_ERROR_GROUP": "V-on"})

    def reports(self):
        d, dirs = self.data, self.dirs
        vx = sorted(str(p) for p in d.glob("vx_status.selftest.*.json"))
        flags = ["--allow-formula-tokens"] + (["--allow-test-stamp"] if self.stamp else [])
        main = [dirs["episodes"], dirs["vxt"], dirs["probe"]]
        self.vision_report("grade_probe", "grade-probe", dirs["probe"], "--queries", self.queries,
                           "--out", self.out / "grades")
        self.vision_report("check", "check", *main, "--vx", *vx, *flags, "--out", self.out / "check.json")
        self.vision_report("check_stress", "check", dirs["stress"], *flags, "--out", self.out / "check-stress.json")
        self.vision_report("check_no_stamp_flag", "check", *main, "--vx", *vx, "--allow-formula-tokens",
                           "--out", self.out / "check-no-stamp-flag.json")
        self.vision_report("check_no_formula_flag", "check", *main, "--vx", *vx,
                           *(["--allow-test-stamp"] if self.stamp else []),
                           "--out", self.out / "check-no-formula-flag.json")
        self.vision_report("check_neg_tokenize", "check", dirs["neg_tokenize"], *flags,
                           "--out", self.out / "check-neg-tokenize.json")
        self.vision_report("check_neg_http", "check", dirs["neg_http"], *flags, "--out", self.out / "check-neg-http.json")
        compare_queries = d / "compare_queries.jsonl"
        _write_rows(compare_queries, _rows(self.queries) + list(self.by_uid.values()))
        self.run("compare", [self.py3, KIT / "vision_report.py", "compare", dirs["episodes"], dirs["vxt"],
                             "--queries", compare_queries, "--vx", *vx, "--out", self.out / "compare"])
        # The wrong transcription: grades, VX / VX-T rows from the probe files, gate check #13.
        # 10-25 report fix: the acceptance layers with image dependence, and the stdlib report commands.
        self.vision_report("check_grades", "check", *main, "--vx", *vx, *flags, "--grades",
                           self.out / "grades" / "grades.jsonl", "--out", self.out / "check-grades.json")
        self.run("probe_stats", [self.py3, KIT / "vision_report.py", "probe-stats", dirs["probe"], "--grades",
                                 self.out / "grades" / "grades.jsonl", "--queries", self.queries,
                                 "--episodes", dirs["episodes"], "--out", self.out / "probe_validity"])
        self.run("image_stats", [self.py3, KIT / "vision_report.py", "image-stats", dirs["probe"], dirs["episodes"],
                                 "--queries", compare_queries, "--out", self.out / "image_stats"])
        self.run("failures", [self.py3, KIT / "vision_report.py", "failures", dirs["episodes"], dirs["vxt"],
                              "--queries", compare_queries, "--out", self.out / "episode_failures"])
        (self.out / "legacy").mkdir(exist_ok=True)
        shutil.copyfile(self.out / "check.json", self.out / "legacy" / "check.json")
        self.run("revalidate", [self.py3, KIT / "vision_report.py", "revalidate", *main, "--queries", compare_queries,
                                "--checks", self.out / "legacy" / "check.json", "--grades",
                                self.out / "grades" / "grades.jsonl", "--out", self.out / "revalidated.json"])
        self.vision_report("grade_probe_corrupt", "grade-probe", dirs["corrupt"], "--queries", self.queries,
                           "--out", self.out / "grades-corrupt")
        _write_rows(d / "probe3.base.jsonl", [self.by_uid[c + "-vision"] for c in PROBE_CASES])
        probe_glob = str(dirs["corrupt"] / "attempts" / "*")
        self.run("vx_probe_append", [self.py, KIT / "vision_prep.py", "vx", "--mode", "append", "--probe", probe_glob,
                                     "--base", d / "probe3.base.jsonl", "--out", d / "vx3.jsonl"])
        self.run("vx_probe_replace", [self.py, KIT / "vision_prep.py", "vx", "--mode", "replace", "--probe",
                                      probe_glob, "--base", d / "probe3.base.jsonl", "--text", self.queries,
                                      "--out", d / "vxt3.jsonl"])
        self.vision_report("check_corrupt", "check", dirs["corrupt"], "--vx",
                           *sorted(str(p) for p in d.glob(f"vx_status.{PROBE_RUN}.*.json")), *flags,
                           "--out", self.out / "check-corrupt.json")

    def all(self):
        self.prepare()
        self.dry_runs()
        self.check_all_assets()
        self.shards()
        self.reports()


REASON = skip_reason()


@unittest.skipIf(REASON, REASON or "")
class VisionE2ETest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        keep = os.environ.get("KIT_TEST_E2E_OUT")
        if keep:
            out = Path(keep).resolve()
            if out.exists() and any(out.iterdir()):
                raise unittest.SkipTest(f"KIT_TEST_E2E_OUT {out} is not empty")
            out.mkdir(parents=True, exist_ok=True)
            cls._tmp = None
        else:
            cls._tmp = tempfile.TemporaryDirectory(prefix="kit-e2e-")
            out = Path(cls._tmp.name)
        cls.p = Pipeline(out)
        cls.p.all()

    @classmethod
    def tearDownClass(cls):
        if cls._tmp is not None:
            cls._tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def ok(self, name, code=0):
        proc = self.p.results.get(name)
        self.assertIsNotNone(proc, f"step {name} did not run")
        self.assertEqual(proc.returncode, code, f"{name}: see {self.p.logs / (name + '.log')}\n"
                                                f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        return proc

    def attempt(self, shard, uid, suffix=".json"):
        return self.p.dirs[shard] / "attempts" / uid / f"{uid}{suffix}"

    def report(self, name):
        report = json.loads((self.p.out / name).read_text())
        return report, {c["id"]: c for c in report["checks"]}

    def published_size(self, uid):
        row = self.p.by_uid[uid].get("query", self.p.by_uid[uid])
        url = next(part["image_url"]["url"] for message in row["messages"] if isinstance(message["content"], list)
                   for part in message["content"] if part.get("type") == "image_url")
        return _png_size(self.p.assets / url)

    # ------------------------------------------------------------------ 1-2 data and dry runs
    def test_1_data_preparation(self):
        self.ok("prep_data")
        self.assertEqual(len(_rows(self.p.data / "validation.vision.jsonl")), 9)
        perm = json.loads((self.p.data / "probe_permutation.json").read_text())
        self.assertEqual(perm["singletons"], [SINGLETON])
        pairs = {case: pair["image_case"] for case, pair in perm["pairs"].items()}
        self.assertTrue(all(case != other for case, other in pairs.items()))
        self.assertEqual(pairs["3ab77f3db998dc35"], "1d9e75b35bfe6318")
        for step in ("prep_vt", "prep_vx_append", "prep_vx_replace", "make_shards_vt"):
            self.ok(step)
        self.assertEqual(len(_rows(self.p.data / "vt.jsonl")), 9)
        for mode in ("append", "replace"):
            status = json.loads((self.p.data / f"vx_status.selftest.{mode}.json").read_text())
            self.assertEqual((status["rows"], status["usable"], status["selftest"]), (9, 9, True))

    def test_2_dry_runs_write_env_files(self):
        for step in ("submit_episodes", "submit_vxt", "submit_probe", "submit_stress"):
            self.ok(step)
            self.assertIn("ENV_FILE=", self.p.results[step].stdout)
        episodes = self.p.env_files["episodes"].read_text()
        self.assertIn(f"export ASSET_ROOT={self.p.assets}", episodes)
        self.assertIn("export BENCH_MODULE=vision_bench", episodes)
        vxt = self.p.env_files["vxt"].read_text()
        self.assertNotIn("BENCH_MODULE", vxt)
        self.assertNotIn("ASSET_ROOT", vxt)
        probe = self.p.env_files["probe"].read_text()
        self.assertIn("export PROBE_GROUPS=V-off,V2-off,V-on,T-off,S-off,N-off", probe)
        self.assertIn("export PROBE_PERMUTATION=", probe)

    # ------------------------------------------------------------------ 3-4 episodes
    def test_3_run_shard_manifest(self):
        self.ok("shard_episodes")
        manifest = json.loads((self.p.dirs["episodes"] / "manifest.json").read_text())
        before, after = manifest["bench_command"].split(" -- ", 1)
        self.assertIn("--bench-module vision_bench", before)
        self.assertIn(f"--asset-root {self.p.assets}", after)
        self.assertEqual(manifest["bench_module"], "vision_bench")
        self.assertEqual(manifest["asset_root"], str(self.p.assets))
        self.assertEqual(manifest["input_observations"], {"text": 0, "vision": len(EPISODES)})
        self.assertEqual(json.loads((self.p.dirs["episodes"] / "done.json").read_text())["exit_status"], 0)
        vxt = json.loads((self.p.dirs["vxt"] / "manifest.json").read_text())
        self.assertNotIn("--bench-module", vxt["bench_command"])
        self.assertNotIn("--asset-root", vxt["bench_command"])
        self.assertEqual(vxt["bench_module"], "murdoku_lab.evaluation.tools")

    def test_4_episodes_solved(self):
        self.ok("shard_episodes")
        for uid in EPISODES:
            result = json.loads(self.attempt("episodes", uid).read_text())["result"]
            self.assertEqual(result["termination"], "terminal", uid)
            self.assertTrue(result["score"]["solved"], uid)
        self.ok("shard_vxt")
        result = json.loads(self.attempt("vxt", VXT).read_text())["result"]
        self.assertEqual((result["termination"], result["score"]["solved"]), ("terminal", True))
        self.assertEqual(list((self.p.dirs["vxt"] / "attempts" / VXT).glob("*.frame-*.png")), [])
        self.assertFalse(self.attempt("vxt", VXT, ".frames.jsonl").exists())

    def test_5_preflight(self):
        preflight = json.loads((self.p.dirs["episodes"] / "attempts" / "vision_preflight.json").read_text())
        self.assertTrue(preflight["ok"], preflight.get("errors"))
        self.assertEqual([row["images"] for row in preflight["rows"]], [0, 1, 2, 4])
        self.assertEqual(preflight["expected_source"], "formula")
        render = preflight["render"]
        self.assertEqual(render["revision0_size"], render["published_size"])
        self.assertEqual(preflight["lab"]["commit"], "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd")
        self.assertEqual(preflight["lab"]["source"], "stamp" if self.p.stamp else "git")
        # One expected-token table covers every screenshot row of the shard, not only the first.
        sizes = sorted({self.published_size(uid) for uid in EPISODES})
        self.assertEqual(preflight["shard_sizes"], [f"{w}x{h}" for w, h in sizes])
        self.assertTrue(set(preflight["shard_sizes"]) <= set(preflight["expected_tokens"]))
        # The mock trims message content like Qwen3.5's template: the released text ends
        # with "\n", kept only before an image, so 0 -> 1 adds the image tokens + 1 and nothing else.
        whitespace = preflight["whitespace"]
        self.assertEqual((whitespace["trailing"], whitespace["trailing_tokens"], whitespace["kept_without_images"],
                          whitespace["kept_with_images"], whitespace["offset"]), ("\n", 1, 0, 1, 1))
        rows = preflight["rows"]
        self.assertEqual([(r["step_from"], r["whitespace_offset"]) for r in rows],
                         [(None, None), (0, 1), (1, 0), (2, 0)])
        for row in rows[1:]:
            self.assertEqual(row["delta"], row["expected_delta"], row)
        self.assertEqual(rows[1]["delta"], rows[1]["image_tokens_added"] + 1)

    def test_6_frames(self):
        for uid in EPISODES:
            frames = _rows(self.attempt("episodes", uid, ".frames.jsonl"))
            self.assertEqual([f["index"] for f in frames], [1, 2], uid)
            self.assertEqual([f["turn"] for f in frames], [0, 1], uid)
            size = self.published_size(uid)
            published = (self.p.assets / "images" / f"{uid.split('-')[0]}-fluent.png").read_bytes()
            for frame in frames:
                self.assertEqual((frame["style"], frame["svg_style"]), ("fluent", "fluent"), uid)
                self.assertEqual((frame["width"], frame["height"]), size, uid)
                png = (self.attempt("episodes", uid, "").parent / frame["png"]).read_bytes()
                self.assertEqual(hashlib.sha256(png).hexdigest(), frame["sha256"], uid)
                self.assertNotEqual(png, published, f"{uid}: a frame is the published image, not a render")
            self.assertNotEqual(frames[0]["sha256"], frames[1]["sha256"], f"{uid}: placements not drawn")
            audit = json.loads(self.attempt("episodes", uid, ".vision_audit.json").read_text())
            self.assertEqual((audit["frames"], audit["chat_calls"]), (2, 3), uid)
            self.assertNotIn("error", audit["raster"], uid)
            self.assertEqual(audit["raster"]["resvg"], "2.6.2", uid)

    def test_7_tokenize_log(self):
        for uid in EPISODES:
            log = _rows(self.attempt("episodes", uid, ".tokenize.jsonl"))
            chats = [entry for entry in log if entry["kind"] == "chat"]
            self.assertEqual([entry["turn"] for entry in chats], [0, 1, 2], uid)
            for chat in chats:
                counts = [e["count"] for e in log if e["kind"] == "tokenize" and e["turn"] == chat["turn"]]
                self.assertEqual(counts[-1], chat["prompt_tokens"], f"{uid} turn {chat['turn']}")
            audits = [entry for entry in log if entry["kind"] == "tokenize_audit"]
            self.assertTrue(audits, uid)
            for entry in audits:
                self.assertEqual(entry["image_tokens_measured"], entry["image_tokens_predicted"], uid)
                # The first user message's trailing "\n" is removed from both audit counts.
                self.assertEqual(entry["whitespace_tokens"], 1, uid)
                self.assertEqual(entry["image_tokens_measured"],
                                 entry["count_with_images"] - entry["count_without_images"], uid)

    def test_8_context_clearing_stress(self):
        self.ok("shard_stress")
        for uid in STRESS:
            record = json.loads(self.attempt("stress", uid).read_text())
            self.assertGreaterEqual(record["result"]["context_clears"], 1, uid)
            self.assertTrue(record["result"]["score"]["solved"], uid)
            log = _rows(self.attempt("stress", uid, ".tokenize.jsonl"))
            cleared = record["context_events"][0]["turn"]
            per_pop = [e for e in log if e["kind"] == "tokenize" and e["turn"] == cleared]
            self.assertGreater(len(per_pop), 1, f"{uid}: no per-pop /tokenize calls logged")
        self.ok("check_stress")
        _, checks = self.report("check-stress.json")
        for number in (1, 3, 5, 6, 7):
            self.assertEqual(checks[number]["status"], "PASS", checks[number])

    # ------------------------------------------------------------------ probe
    def test_9_probe_outputs(self):
        self.ok("shard_probe")
        for case in PROBE_CASES:
            uid = case + "-vision"
            self.assertFalse(self.attempt("probe", uid).exists(), f"{uid}: the probe wrote <uid>.json")
            result = json.loads(self.attempt("probe", uid, ".probe.json").read_text())
            groups = result["groups"]
            self.assertEqual(result["groups_requested"], ["V-off", "N-off", "T-off", "S-off", "V2-off", "V-on"])
            self.assertTrue(result["canary"]["ok"], result["canary"])
            if case == SINGLETON:
                self.assertEqual((groups["S-off"]["status"], groups["S-off"]["skip_reason"]),
                                 ("skipped", "no other puzzle of this size"))
            else:
                self.assertEqual(groups["S-off"]["status"], "ok")
            w, h = groups["V-off"]["image"]["width"], groups["V-off"]["image"]["height"]
            self.assertEqual((groups["V2-off"]["image"]["width"], groups["V2-off"]["image"]["height"]), (2 * w, 2 * h))

    def grades(self, directory):
        table = {}
        for row in _rows(self.p.out / directory / "grades.jsonl"):
            table.setdefault(row["group"], []).append(row)
        return table

    def test_10_grade_probe(self):
        self.ok("grade_probe")
        grades = self.grades("grades")
        for group in ("V-off", "V2-off", "V-on", "T-off"):
            rows = grades[group]
            self.assertEqual(len(rows), 3, group)
            self.assertTrue(all(r["board_exact"] and r["p_star"] for r in rows), (group, rows))
        self.assertEqual([r["board_exact"] for r in grades["S-off"]], [False, False])
        self.assertTrue(all(r["parsed"] and not r["board_exact"] for r in grades["N-off"]))

    def test_11_corrupted_transcription(self):
        self.ok("shard_probe_corrupt")
        self.ok("grade_probe_corrupt")
        grades = self.grades("grades-corrupt")
        for row in grades["V-off"]:
            self.assertEqual(row["board_exact"], row["case"] != CORRUPT, row)
        self.assertTrue(all(r["board_exact"] for r in grades["T-off"]))
        self.ok("vx_probe_append")
        self.ok("vx_probe_replace")
        status = json.loads((self.p.data / f"vx_status.{PROBE_RUN}.append.json").read_text())
        entry = status["entries"][CORRUPT]
        self.assertEqual((entry["status"], entry["vx_block_exact"], entry["scene_equal"], entry["board_exact"]),
                         ("ok", False, False, False))
        others = [e for case, e in status["entries"].items() if case != CORRUPT]
        self.assertTrue(all(e["vx_block_exact"] and e["board_exact"] for e in others))
        self.ok("check_corrupt")

    # ------------------------------------------------------------------ check and compare
    def test_12_check_passes(self):
        self.ok("check")
        report, checks = self.report("check.json")
        self.assertTrue(report["ok"])
        for number in (1, 2, 3, 4, 5, 6, 7, 8, 13):
            self.assertEqual(checks[number]["status"], "PASS", checks[number])
        for number in range(14, 20):
            self.assertEqual(checks[number]["status"], "N/A", checks[number])
        self.assertEqual(checks[6]["details"]["frames"], 2 * len(EPISODES))
        # kit.vision-check/2: execution and coverage complete; without --grades the image-dependence part
        # of the default probe is not evaluated, so measurement validity is unknown.
        self.assertEqual(report["schema"], "kit.vision-check/2")
        self.assertEqual((report["execution_complete"], report["coverage_complete"], report["measurement_valid"]),
                         (True, True, None))
        self.assertTrue(all(r["valid"] for r in checks[8]["details"]["rates"]), checks[8]["details"]["rates"])
        self.assertEqual(report["ok"], report["execution_complete"] and checks[8]["status"] != "FAIL")
        self.ok("check_grades")
        graded, _ = self.report("check-grades.json")
        self.assertEqual((graded["execution_complete"], graded["coverage_complete"], graded["measurement_valid"]),
                         (True, True, True), graded["acceptance"]["measurement"]["reasons"])
        self.assertIn("measurement_valid: true", self.p.results["check_grades"].stdout)

    def test_20_report_fix_subcommands(self):
        for name in ("probe_stats", "image_stats", "failures", "revalidate"):
            self.ok(name)
        validity = json.loads((self.p.out / "probe_validity" / "probe_validity.json").read_text())
        self.assertTrue(all(g["valid"] for g in validity["groups"].values()), validity["groups"].keys())
        self.assertTrue(validity["run_level"]["probe_default_valid"])
        self.assertEqual(validity["derived"]["image_dependence"]["valid"], True)
        images = json.loads((self.p.out / "image_stats" / "image_stats.json").read_text())
        self.assertEqual(images["conditions"]["probe V-off"]["n"], len(PROBE_CASES))
        v = images["conditions"]["V"]
        self.assertEqual(v["join"]["no_probe_record"], ["02bc0acba9a332f6-vision"])  # not a probe case
        self.assertEqual((v["n"], v["tokens_equal_probe_v_off"]), (2, 2))
        self.assertEqual(images["conditions"]["VT"]["join"]["url_eq_probe_v_off_source"], "1/1")
        failures = json.loads((self.p.out / "episode_failures" / "failures.json").read_text())
        counted = sum(sum(t["primary"].values()) for conds in failures["models"].values() for t in conds.values())
        self.assertEqual(counted, sum(t["n"] for conds in failures["models"].values() for t in conds.values()))
        self.assertEqual(counted, len(EPISODES) + 1)  # the screenshot episodes and the VX-T episode
        revalidated = json.loads((self.p.out / "revalidated.json").read_text())
        self.assertEqual(set(revalidated["local_recompute"].values()), {"same"}, revalidated["local_recompute"])
        self.assertEqual((revalidated["ok"], revalidated["execution_complete"], revalidated["coverage_complete"],
                          revalidated["measurement_valid"]), (True, True, True, True))

    def test_13_compare(self):
        self.ok("compare")
        text = (self.p.out / "compare" / "compare.md").read_text()
        for condition in ("V", "VT", "VX", "VX-T"):
            self.assertIn(f"| {EPISODE_RUN} | {condition} |", text)
        self.assertTrue((self.p.out / "compare" / "compare.csv").is_file())

    # ------------------------------------------------------------------ negative runs
    def test_14_broken_tokenize_stops_before_any_episode(self):
        self.ok("shard_neg_tokenize", 1)
        attempts = self.p.dirs["neg_tokenize"] / "attempts"
        preflight = json.loads((attempts / "vision_preflight.json").read_text())
        self.assertFalse(preflight["ok"])
        self.assertEqual([p.name for p in attempts.glob("*/*.json")], [])
        self.ok("check_neg_tokenize", 1)
        _, checks = self.report("check-neg-tokenize.json")
        self.assertEqual(checks[3]["status"], "FAIL")
        self.assertEqual(checks[1]["status"], "FAIL")

    def test_15_http_error_group(self):
        self.ok("shard_neg_http")
        for case in PROBE_CASES:
            uid = case + "-vision"
            result = json.loads(self.attempt("neg_http", uid, ".probe.json").read_text())
            self.assertEqual(result["groups"]["V-on"]["status"], "http_error")
            self.assertEqual(result["groups"]["V-off"]["status"], "ok")
            failure = json.loads(self.attempt("neg_http", uid).read_text())["result"]
            self.assertEqual(failure["termination"], "request_or_environment_failure")
        self.ok("check_neg_http", 1)
        _, checks = self.report("check-neg-http.json")
        self.assertEqual(checks[1]["status"], "FAIL")

    def test_16_check_flags_are_needed(self):
        self.ok("check_no_formula_flag", 1)
        _, checks = self.report("check-no-formula-flag.json")
        self.assertEqual((checks[3]["status"], checks[4]["status"]), ("FAIL", "FAIL"))
        if self.p.stamp:
            self.ok("check_no_stamp_flag", 1)
            _, checks = self.report("check-no-stamp-flag.json")
            self.assertEqual((checks[3]["status"], checks[4]["status"]), ("FAIL", "FAIL"))

    def test_18_check_assets(self):
        self.assertIn("5 screenshot rows", self.ok("assets_episodes").stdout)
        self.assertIn("no screenshot rows", self.ok("assets_vxt").stdout)
        self.assertIn("3 screenshot rows", self.ok("assets_probe").stdout)
        proc = self.ok("assets_corrupt", 1)
        self.assertIn(f"{CORRUPT}-fluent.png sha256", proc.stderr)

    def test_19_probe_selftest(self):
        self.assertIn("SELFTEST PASSED", self.ok("probe_selftest").stdout)
        report = json.loads((self.p.out / "probe-selftest" / "selftest_report.json").read_text())
        self.assertEqual(set(report["checks"].values()), {len(SMOKE)})
        self.assertTrue(all(e["ok"] for e in report["expectations"].values()))
        self.assertEqual(report["lab"]["source"], "stamp" if self.p.stamp else "git")

    def test_17_mock_saw_every_group(self):
        log = _rows(self.p.logs / "shard_probe.mock.jsonl")
        groups = Counter(entry.get("group") for entry in log if entry.get("kind") == "probe")
        self.assertEqual(groups, Counter({"V-off": 3, "N-off": 3, "T-off": 3, "V2-off": 3, "V-on": 3, "S-off": 2}))


if __name__ == "__main__":
    unittest.main()
