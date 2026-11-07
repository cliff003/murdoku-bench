"""Screenshot-run flags and guards of scripts/plan_runs.py and the probe profile.

Every test is a dry run through main([...]): env files go to a temporary jobs
directory and nothing is submitted. Stdlib only; no murdoku_lab needed.
"""

import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KIT / "scripts"))
import plan_runs  # noqa: E402

LEGACY_KEYS = {"RUN_NAME", "PROFILE", "MODEL", "REVISION", "TOOL_PARSER", "REASONING_PARSER", "VLLM_ARGS",
               "THINKING", "PARALLEL", "GEN_LIMIT", "SEED", "INPUT"} | {k.upper() for k in plan_runs.PROFILE_KEYS}
SCREENSHOT_KEYS = {"ASSET_ROOT", "BENCH_MODULE", "PROBE_GROUPS", "PROBE_PERMUTATION", "PROBE_FULL_DIR"}
SIX = "V-off,V2-off,V-on,T-off,S-off,N-off"


def messages(image=None):
    user = [{"type": "text", "text": "Solve the board.\n"}]
    if image:
        user.append({"type": "image_url", "image_url": {"url": image}})
    return [{"role": "system", "content": "system"}, {"role": "user", "content": user if image else "Solve.\n"}]


def text_row(uid):
    return {"query": {"prompt_uid": uid, "split": "validation", "murdoku_observation": "text",
                      "paired_case_id": uid.split("-")[0], "messages": messages()}, "rollout": None}


def vision_row(uid, image=None, **extra):
    case = uid.split("-")[0]
    query = {"prompt_uid": uid, "split": "validation", "murdoku_observation": "vision", "paired_case_id": case,
             "messages": messages(image or f"images/{case}-fluent.png")}
    query.update(extra)
    return {"query": query, "rollout": None}


def full_row(case):
    return vision_row(f"{case}-vision-full", image=f"images/{case}-full-fluent.png", murdoku_view="full")


def read_env(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        key, _, value = line[len("export "):].partition("=")
        values[key] = shlex.split(value)[0] if value else ""
    return values


class SubmitTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.assets = self.root / "hf"
        (self.assets / "images").mkdir(parents=True)
        for case in ("aaa", "bbb", "ccc"):
            (self.assets / "images" / f"{case}-fluent.png").write_bytes(b"\x89PNG fake")
            (self.assets / "images" / f"{case}-full-fluent.png").write_bytes(b"\x89PNG fake")
        self.jobs = self.root / "jobs"
        self.permutation = self.root / "probe_permutation.json"
        self.permutation.write_text("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def submit(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            plan_runs.main(["--jobs-dir", str(self.jobs), *map(str, argv)])
        return out.getvalue()

    def rejects(self, fragment, *argv):
        with self.assertRaises(SystemExit) as caught:
            self.submit(*argv)
        self.assertIn(fragment, str(caught.exception))
        self.assertFalse(self.jobs.exists() and any(self.jobs.iterdir()), "no env file may be written")

    def clear_jobs(self):
        for path in self.jobs.iterdir():
            path.unlink()

    def env(self, label):
        return read_env(self.jobs / f"{label}.env")

    def vision_input(self):
        return self.write("vision.jsonl", [vision_row("aaa-vision"), vision_row("bbb-vision")])


class GuardTest(SubmitTestCase):
    """Each guard rejects exactly its own case; the matching good input passes."""

    def test_vision_rows_need_asset_root(self):
        self.rejects("need --asset-root", "--input", self.vision_input(), "--set-name", "vision", "--runs", "qwen3.5-4b")

    def test_asset_root_needs_images_dir(self):
        self.rejects("no images/", "--input", self.vision_input(), "--set-name", "vision", "--runs", "qwen3.5-4b",
                     "--asset-root", self.root)

    def test_missing_or_escaping_image(self):
        for image in ("images/zzz-fluent.png", "../outside.png"):
            with self.subTest(image=image):
                (self.root / "outside.png").write_bytes(b"x")
                path = self.write("bad.jsonl", [vision_row("aaa-vision", image=image)])
                self.rejects("missing under", "--input", path, "--set-name", "vision", "--runs", "qwen3.5-4b",
                             "--asset-root", self.assets)

    def test_data_urls_need_no_file(self):
        path = self.write("inline.jsonl", [vision_row("aaa-vision", image="data:image/png;base64,AAAA")])
        self.submit("--input", path, "--set-name", "vision", "--runs", "qwen3.5-4b", "--asset-root", self.assets,
                    "--plain-harness")

    def test_vision_rows_need_a_kit_module(self):
        self.rejects("need --bench-module vision_bench", "--input", self.vision_input(), "--set-name", "vision",
                     "--runs", "qwen3.5-4b", "--asset-root", self.assets)
        self.submit("--input", self.vision_input(), "--set-name", "vision", "--runs", "qwen3.5-4b-think",
                    "--asset-root", self.assets, "--profile", "native", "--bench-module", "vision_bench")
        self.clear_jobs()
        self.submit("--input", self.vision_input(), "--set-name", "vision", "--runs", "qwen3.5-4b",
                    "--asset-root", self.assets, "--plain-harness")
        self.assertEqual(self.env("qwen3.5-4b.lab.vision").get("BENCH_MODULE", ""), "")

    def test_vision_set_rejects_text_rows(self):
        path = self.write("mixed.jsonl", [vision_row("aaa-vision"), text_row("bbb")])
        self.rejects("are not vision rows", "--input", path, "--set-name", "vision", "--runs", "qwen3.5-4b",
                     "--asset-root", self.assets)

    def test_vision_set_reads_every_shard(self):
        shards = self.root / "shards"
        shards.mkdir()
        (shards / "shard-0-of-2.jsonl").write_text(json.dumps(vision_row("aaa-vision")) + "\n")
        (shards / "shard-1-of-2.jsonl").write_text(json.dumps(text_row("bbb")) + "\n")
        self.rejects("are not vision rows", "--shards-dir", shards, "--set-name", "vision", "--runs", "qwen3.5-4b",
                     "--asset-root", self.assets)

    def test_vision_rows_need_vision_set_name(self):
        for name in ("", "large"):
            with self.subTest(set_name=name):
                self.rejects("need a --set-name containing 'vision'", "--input", self.vision_input(),
                             "--set-name", name, "--runs", "qwen3.5-4b", "--asset-root", self.assets)

    def test_vxt_set(self):
        good = self.write("vxt.jsonl", [text_row("aaa-vxt"), text_row("bbb-vxt")])
        self.submit("--input", good, "--set-name", "text1vxt", "--runs", "qwen3.5-4b")
        self.assertEqual(set(self.env("qwen3.5-4b.lab.text1vxt")), LEGACY_KEYS)
        self.clear_jobs()
        with_image = text_row("aaa-vxt")
        with_image["query"]["messages"] = messages("data:image/png;base64,AAAA")
        cases = {
            "image": [with_image],
            "uid": [text_row("aaa-vxt"), text_row("bbb")],
        }
        for what, rows in cases.items():
            with self.subTest(case=what):
                self.rejects("text rows ending in -vxt", "--input", self.write("bad.jsonl", rows),
                             "--set-name", "text1vxt", "--runs", "qwen3.5-4b")
        self.rejects("must contain 'vxt'", "--input", good, "--set-name", "text1", "--runs", "qwen3.5-4b")

    def test_full_set(self):
        good = self.write("full.jsonl", [full_row("aaa"), full_row("bbb")])
        self.submit("--input", good, "--set-name", "visionfull", "--runs", "qwen3.5-4b", "--asset-root", self.assets,
                    "--plain-harness")
        self.clear_jobs()
        board = self.write("board.jsonl", [full_row("aaa"), vision_row("bbb-vision")])
        self.rejects("are not -vision-full rows", "--input", board, "--set-name", "visionfull",
                     "--runs", "qwen3.5-4b", "--asset-root", self.assets)
        unlabeled = vision_row("aaa-vision-full", image="images/aaa-full-fluent.png")  # no murdoku_view
        self.rejects("are not -vision-full rows", "--input", self.write("u.jsonl", [unlabeled]),
                     "--set-name", "visionfull", "--runs", "qwen3.5-4b", "--asset-root", self.assets)
        self.rejects("need a --set-name containing 'full'", "--input", board, "--set-name", "vision",
                     "--runs", "qwen3.5-4b", "--asset-root", self.assets)

    def test_vision_bench_needs_native_profile(self):
        self.rejects("runs under --profile native", "--input", self.vision_input(), "--set-name", "vision",
                     "--bench-module", "vision_bench", "--asset-root", self.assets, "--runs", "qwen3.5-4b-think")

    def test_native_v2_screenshots_with_the_vision_sampling(self):
        self.submit("--input", self.vision_input(), "--set-name", "vision", "--profile", "native-v2",
                    "--bench-module", "vision_bench", "--asset-root", self.assets, "--runs", "qwen3-vl-4b-think")
        env = self.env("qwen3-vl-4b-think.native-v2.vision")
        self.assertEqual((env["PRESENCE_PENALTY"], env["TOP_K"], env["TOOL_EXIT"]), ("0.0", "20", "observation"))
        self.assertIn("VL", env["SAMPLING_SOURCE"])
        self.assertNotIn("KIT_FRAME_STYLE", env)

    def test_frame_style_follows_the_published_images(self):
        casebook = self.write("casebook.jsonl", [vision_row("aaa-vision", image="images/aaa-casebook.png")])
        (self.assets / "images" / "aaa-casebook.png").write_bytes(b"\x89PNG fake")
        common = ("--input", casebook, "--set-name", "vision-casebook", "--profile", "native-v2",
                  "--bench-module", "vision_bench", "--asset-root", self.assets, "--runs", "qwen3.5-4b-think")
        self.rejects("plan them with --frame-style casebook", *common)
        self.rejects("have no fluent image", *common, "--frame-style", "fluent")
        self.submit(*common, "--frame-style", "casebook")
        self.assertEqual(self.env("qwen3.5-4b-think.native-v2.vision-casebook")["KIT_FRAME_STYLE"], "casebook")
        self.clear_jobs()
        self.rejects("have no casebook image", "--input", self.vision_input(), "--set-name", "vision",
                     "--profile", "native-v2", "--bench-module", "vision_bench", "--asset-root", self.assets,
                     "--frame-style", "casebook", "--runs", "qwen3.5-4b-think")

    def test_frame_style_needs_vision_bench(self):
        text = self.write("text.jsonl", [text_row("aaa")])
        self.rejects("only applies with --bench-module vision_bench", "--input", text, "--frame-style", "casebook",
                     "--runs", "qwen3.5-4b-think")

    def test_bench_modules_run_vision_rows_only(self):
        text = self.write("text.jsonl", [text_row("aaa")])
        self.rejects("runs vision rows only", "--input", text, "--profile", "native",
                     "--bench-module", "vision_bench", "--runs", "qwen3.5-4b-think")
        self.rejects("runs vision rows only", "--input", text, "--profile", "probe",
                     "--bench-module", "perception_probe", "--runs", "qwen3.5-4b-think")

    def test_probe_module_and_profile_go_together(self):
        self.rejects("go together", "--input", self.vision_input(), "--set-name", "vision", "--profile", "native",
                     "--bench-module", "perception_probe", "--asset-root", self.assets, "--runs", "qwen3.5-4b-think")
        self.rejects("go together", "--input", self.vision_input(), "--set-name", "vision", "--profile", "probe",
                     "--asset-root", self.assets, "--runs", "qwen3.5-4b-think")

    def test_unknown_bench_module(self):
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
            self.submit("--input", self.vision_input(), "--bench-module", "my_bench", "--runs", "qwen3.5-4b")
        self.assertEqual(caught.exception.code, 2)  # argparse choices

    def test_probe_flags_need_probe_module(self):
        for flag, value in (("--probe-groups", "V"), ("--probe-permutation", self.permutation),
                            ("--probe-full-dir", self.assets)):
            with self.subTest(flag=flag):
                self.rejects("only apply with --bench-module perception_probe", "--input", self.vision_input(),
                             "--set-name", "vision", "--profile", "native", "--bench-module", "vision_bench",
                             "--asset-root", self.assets, "--runs", "qwen3.5-4b-think", flag, value)


class ProbeTest(SubmitTestCase):
    def probe(self, *extra, runs="qwen3.8-27b-think,qwen3.5-27b-think"):
        return self.submit("--input", self.vision_input(), "--set-name", "vision", "--profile", "probe",
                           "--bench-module", "perception_probe", "--asset-root", self.assets, "--runs", runs,
                           "--smoke", *extra)

    def test_per_run_groups_and_env(self):
        printed = self.probe("--probe-permutation", self.permutation, "--hours", "1", "--slurm")
        teacher, student = self.env("qwen3.8-27b-think.probe.vision-smoke"), self.env("qwen3.5-27b-think.probe.vision-smoke")
        self.assertEqual(teacher["PROBE_GROUPS"], SIX)        # the profile's default: the groups of the reported runs
        self.assertEqual(student["PROBE_GROUPS"], SIX)
        for env in (teacher, student):
            self.assertEqual(set(env), LEGACY_KEYS | {"ASSET_ROOT", "BENCH_MODULE", "PROBE_GROUPS", "PROBE_PERMUTATION"})
            self.assertEqual(env["BENCH_MODULE"], "perception_probe")
            self.assertEqual(env["ASSET_ROOT"], str(self.assets.resolve()))
            self.assertEqual(env["PROBE_PERMUTATION"], str(self.permutation.resolve()))
            self.assertEqual(env["PROFILE"], "probe")
            self.assertEqual(env["TURNS"], "1")
        self.assertIn("--time=01:00:00", printed)

    def test_default_permutation_is_in_the_data_folder(self):
        (self.root / "data").mkdir()
        (self.root / "data" / "probe_permutation.json").write_text("{}")
        models = str(plan_runs.REPO / "bench" / "models.json")
        with mock.patch.object(plan_runs, "REPO", self.root):
            self.probe("--models", models, runs="qwen3.5-27b-think")
        env = self.env("qwen3.5-27b-think.probe.vision-smoke")
        self.assertEqual(env["PROBE_PERMUTATION"], str((self.root / "data" / "probe_permutation.json").resolve()))

    def test_s_off_needs_permutation(self):
        self.rejects("prepare_sets.sh", "--input", self.vision_input(), "--set-name", "vision",
                     "--profile", "probe", "--bench-module", "perception_probe", "--asset-root", self.assets,
                     "--runs", "qwen3.5-27b-think", "--probe-permutation", self.root / "nope.json")

    def test_explicit_groups_and_aliases(self):
        self.probe("--probe-groups", "V,T,N-off,V", runs="qwen3.8-27b-think")
        env = self.env("qwen3.8-27b-think.probe.vision-smoke")
        self.assertEqual(env["PROBE_GROUPS"], "V-off,T-off,N-off")
        self.assertNotIn("PROBE_PERMUTATION", env)  # no S-off, so no permutation needed or passed

    def test_unknown_group(self):
        self.rejects("unknown probe group 'X-off'", "--input", self.vision_input(), "--set-name", "vision",
                     "--profile", "probe", "--bench-module", "perception_probe", "--asset-root", self.assets,
                     "--runs", "qwen3.5-27b-think", "--probe-groups", "V,X-off")

    def test_vf_needs_full_dir(self):
        self.rejects("VF-off needs --probe-full-dir", "--input", self.vision_input(), "--set-name", "vision",
                     "--profile", "probe", "--bench-module", "perception_probe", "--asset-root", self.assets,
                     "--runs", "qwen3.5-27b-think", "--probe-groups", "VF")

    def test_full_dir_adds_vf_unless_groups_are_explicit(self):
        full = self.root / "s2"
        full.mkdir()
        self.probe("--probe-permutation", self.permutation, "--probe-full-dir", full, runs="qwen3.5-27b-think")
        env = self.env("qwen3.5-27b-think.probe.vision-smoke")
        self.assertEqual(env["PROBE_GROUPS"], SIX + ",VF-off")
        self.assertEqual(env["PROBE_FULL_DIR"], str(full.resolve()))
        self.probe("--probe-full-dir", full, "--probe-groups", "VF", runs="qwen3.5-27b-think")
        env = self.env("qwen3.5-27b-think.probe.vision-smoke")
        self.assertEqual((env["PROBE_GROUPS"], env["PROBE_FULL_DIR"]), ("VF-off", str(full.resolve())))
        self.assertNotIn("PROBE_PERMUTATION", env)

    def test_full_dir_must_exist(self):
        self.rejects("is not a directory", "--input", self.vision_input(), "--set-name", "vision",
                     "--profile", "probe", "--bench-module", "perception_probe", "--asset-root", self.assets,
                     "--runs", "qwen3.5-27b-think", "--probe-groups", "VF", "--probe-full-dir", self.root / "nope")


class EnvFileTest(SubmitTestCase):
    def test_vision_bench_smoke_with_input(self):
        printed = self.submit("--input", self.vision_input(), "--set-name", "vision", "--profile", "native",
                              "--smoke", "--smoke-turns", "50", "--smoke-gen-limit", "300000", "--hours", "3",
                              "--bench-module", "vision_bench", "--asset-root", os.path.relpath(self.assets),
                              "--runs", "qwen3.5-4b-think")
        label = "qwen3.5-4b-think.native.vision-smoke"
        self.assertIn(f"ENV_FILE={self.jobs.resolve() / label}.env", printed)
        env = self.env(label)
        self.assertEqual(env["RUN_NAME"], label)
        self.assertTrue(env["RUN_NAME"].endswith(".native.vision-smoke"))
        self.assertEqual(env["ASSET_ROOT"], str(self.assets.resolve()))
        self.assertTrue(Path(env["ASSET_ROOT"]).is_absolute())
        self.assertEqual(env["BENCH_MODULE"], "vision_bench")
        self.assertEqual((env["TURNS"], env["GEN_LIMIT"]), ("50", "300000"))
        self.assertEqual(set(env), LEGACY_KEYS | {"ASSET_ROOT", "BENCH_MODULE"})

    def test_text_run_env_is_unchanged(self):
        path = self.write("text.jsonl", [text_row("aaa"), text_row("bbb")])
        self.submit("--input", path, "--set-name", "large", "--runs", "qwen3.5-4b-think,qwen3.5-4b")
        for label in ("qwen3.5-4b-think.lab.large", "qwen3.5-4b.lab.large"):
            env_text = (self.jobs / f"{label}.env").read_text()
            self.assertEqual(set(read_env(self.jobs / f"{label}.env")), LEGACY_KEYS)
            for key in SCREENSHOT_KEYS:
                self.assertNotIn(key, env_text)
            # the legacy order: run identity, then the 15 profile keys
            keys = [line.split("=")[0][len("export "):] for line in env_text.splitlines()]
            self.assertEqual(keys[:12], ["RUN_NAME", "PROFILE", "MODEL", "REVISION", "TOOL_PARSER",
                                         "REASONING_PARSER", "VLLM_ARGS", "THINKING", "PARALLEL", "GEN_LIMIT",
                                         "SEED", "INPUT"])
            self.assertEqual(keys[12:], [k.upper() for k in plan_runs.PROFILE_KEYS])


class ModelsProbeTest(unittest.TestCase):
    """The probe profile in models.json."""

    def setUp(self):
        self.runs, self.profiles = plan_runs.load_spec(KIT / "bench" / "models.json")

    def test_probe_profile_is_complete(self):
        probe = self.profiles["probe"]
        for key in plan_runs.PROFILE_KEYS + ("hours", "probe_groups", "description"):
            self.assertIn(key, probe)
        self.assertNotIn("gpu", probe)
        self.assertNotIn("thinking_only", probe)
        self.assertEqual((probe["hours"], probe["turns"], probe["tokens"]), (1, 1, 16384))
        plan_runs.probe_groups(probe["probe_groups"], "probe profile")

    def test_run_probe_groups_are_valid(self):
        listed = {r["name"]: r["probe_groups"] for r in self.runs if "probe_groups" in r}
        for name, text in listed.items():
            plan_runs.probe_groups(text, name)


if __name__ == "__main__":
    unittest.main()
