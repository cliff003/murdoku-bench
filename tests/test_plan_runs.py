import contextlib
import io
import json
import shlex
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plan_runs  # noqa: E402


def read_env(path):
    values = {}
    for line in path.read_text().splitlines():
        key, _, value = line.removeprefix("export ").partition("=")
        values[key] = shlex.split(value)[0] if value else ""
    return values


class PlanRunsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        shards = self.root / "validation-s4"
        shards.mkdir()
        for name in ("shard-01-of-04.jsonl", "shard-02-of-04.jsonl", "smoke.jsonl"):
            (shards / name).write_text(json.dumps({"query": {"prompt_uid": name}}) + "\n")
        self.large = self.root / "large.text.jsonl"
        self.large.write_text(json.dumps({"prompt_uid": "estate"}) + "\n")
        self.jobs = self.root / "jobs"

    def tearDown(self):
        self.tmp.cleanup()

    def plan(self, *argv):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            plan_runs.main([*argv, "--jobs-dir", str(self.jobs)])
        return printed.getvalue()

    def test_native_env_matches_the_profile(self):
        self.plan("--shards-dir", str(self.root / "validation-s4"), "--profile", "native", "--runs", "qwen3.8-27b-think")
        env = read_env(self.jobs / "qwen3.8-27b-think.native-shard-01.env")
        self.assertEqual(env["RUN_NAME"], "qwen3.8-27b-think.native")
        self.assertEqual((env["MODEL"], env["REVISION"]), ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"))
        self.assertEqual((env["CONTEXT"], env["TURNS"], env["TOKENS"]), ("131072", "50", "81920"))
        self.assertEqual((env["TEMPERATURE"], env["TOP_P"], env["TOP_K"], env["PRESENCE_PENALTY"]), ("1.0", "0.95", "20", "1.5"))
        self.assertEqual((env["PRESERVE_THINKING"], env["CONTEXT_FEEDBACK"], env["THINKING"]), ("1", "1", "1"))
        self.assertEqual((env["EPISODE_TIMEOUT"], env["REQUEST_TIMEOUT"], env["GEN_LIMIT"], env["SEED"]),
                         ("7200", "3600", "300000", "42"))
        self.assertTrue(env["INPUT"].endswith("shard-01-of-04.jsonl"))

    def test_large_replicates_get_their_own_names_and_seeds(self):
        out = self.plan("--input", str(self.large), "--set-name", "large", "--profile", "native",
                        "--replicates", "4", "--gen-limit", "600000", "--runs", "qwen3.5-4b-think")
        names = sorted(p.stem for p in self.jobs.glob("*.env"))
        self.assertEqual(names, [f"qwen3.5-4b-think.native.large-r{i}" for i in (1, 2, 3, 4)])
        self.assertEqual(read_env(self.jobs / "qwen3.5-4b-think.native.large-r3.env")["SEED"], "2042")
        self.assertEqual(read_env(self.jobs / "qwen3.5-4b-think.native.large-r1.env")["GEN_LIMIT"], "600000")
        self.assertIn("4 jobs", out)

    def test_one_replicate_can_be_planned_alone(self):
        self.plan("--input", str(self.large), "--set-name", "large", "--profile", "native", "--replicates", "4",
                  "--only-replicate", "2", "--runs", "qwen3.5-4b-think")
        self.assertEqual([p.stem for p in self.jobs.glob("*.env")], ["qwen3.5-4b-think.native.large-r2"])
        self.assertEqual(read_env(self.jobs / "qwen3.5-4b-think.native.large-r2.env")["SEED"], "1042")
        with self.assertRaises(SystemExit):
            self.plan("--input", str(self.large), "--replicates", "4", "--only-replicate", "5", "--runs", "qwen3.5-4b")

    def test_smoke_shortens_the_budget(self):
        self.plan("--shards-dir", str(self.root / "validation-s4"), "--profile", "lab", "--smoke", "--runs", "qwen3.5-4b")
        env = read_env(self.jobs / "qwen3.5-4b.lab-smoke.env")
        self.assertEqual((env["TURNS"], env["GEN_LIMIT"], env["THINKING"]), ("15", "60000", "0"))

    def test_thinking_only_profiles_skip_non_thinking_runs(self):
        out = self.plan("--shards-dir", str(self.root / "validation-s4"), "--profile", "native", "--tier", "A")
        self.assertIn("# skipped qwen3.5-4b:", out)
        self.assertFalse(any(p.name.startswith("qwen3.5-4b.") for p in self.jobs.glob("*.env")))

    def test_slurm_commands_carry_gpus_and_extra_options(self):
        out = self.plan("--shards-dir", str(self.root / "validation-s4"), "--profile", "native", "--slurm",
                        "--runs", "qwen3.8-flash-next-think", "--sbatch-arg=--partition=gpu")
        line = next(l for l in out.splitlines() if l.startswith("sbatch"))
        self.assertIn("--gres=gpu:4", line)
        self.assertIn("--partition=gpu", line)
        self.assertIn("--time=03:00:00", line)
        self.assertIn("dry run", out)

    def test_native_v2_samples_with_the_runs_own_values(self):
        self.plan("--shards-dir", str(self.root / "validation-s4"), "--profile", "native-v2", "--runs", "qwen3.8-27b-think")
        env = read_env(self.jobs / "qwen3.8-27b-think.native-v2-shard-01.env")
        self.assertEqual(env["RUN_NAME"], "qwen3.8-27b-think.native-v2")
        self.assertEqual((env["TEMPERATURE"], env["TOP_P"], env["TOP_K"], env["MIN_P"], env["PRESENCE_PENALTY"],
                          env["REPETITION_PENALTY"]), ("1.0", "0.95", "20", "0", "0.0", "1.0"))
        self.assertEqual((env["TURNS"], env["TOKENS"], env["CONTEXT"], env["GEN_LIMIT"]), ("50", "81920", "131072", "300000"))
        self.assertEqual((env["EPISODE_TIMEOUT"], env["REQUEST_TIMEOUT"], env["TOOL_EXIT"]), ("14400", "3600", "observation"))
        self.assertIn("Thinking Mode", env["SAMPLING_SOURCE"])
        self.assertTrue(env["SAMPLING_URL"].startswith("https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2"))
        qwen = self.plan_env("native-v2", "qwen3.5-4b-think")
        self.assertEqual((qwen["TOP_K"], qwen["PRESENCE_PENALTY"]), ("20", "1.5"))

    def test_gemma_image_budget_is_only_in_screenshot_runs(self):
        runs, profiles = plan_runs.load_spec(str(REPO / "bench" / "models.json"))
        gemma = next(run for run in runs if run["name"] == "gemma-4-e4b-think")

        def serve_flags(bench_module):
            args = types.SimpleNamespace(bench_module=bench_module, gen_limit=300000, smoke=False)
            return plan_runs.env_values(gemma, "native-v2", profiles["native-v2"], args, "x", Path("s.jsonl"), 1)["VLLM_ARGS"]

        self.assertEqual(serve_flags(""), "")
        self.assertEqual(serve_flags("vision_bench"), '--mm-processor-kwargs {"max_soft_tokens":1120}')

    def plan_env(self, profile, run):
        self.plan("--shards-dir", str(self.root / "validation-s4"), "--profile", profile, "--runs", run)
        return read_env(self.jobs / f"{run}.{profile}-shard-01.env")

    def test_native_v2_needs_a_sampling_entry(self):
        with self.assertRaises(SystemExit) as caught:
            self.plan("--shards-dir", str(self.root / "validation-s4"), "--profile", "native-v2",
                      "--runs", "nemotron-3-nano-4b-think")
        self.assertIn("no 'sampling' entry", str(caught.exception))

    def test_native_v2_t100_changes_only_the_turns(self):
        base = self.plan_env("native-v2", "ministral-3-3b-think")
        longer = self.plan_env("native-v2-t100", "ministral-3-3b-think")
        changed = {key for key in base if base[key] != longer.get(key)}
        self.assertEqual(changed, {"RUN_NAME", "PROFILE", "TURNS"})
        self.assertEqual((base["TURNS"], longer["TURNS"]), ("50", "100"))
        self.assertEqual((base["TEMPERATURE"], base["TOP_K"]), ("0.7", "-1"))

    def test_v1_profiles_keep_their_keys(self):
        env = self.plan_env("native", "qwen3.5-4b-think")
        for key in ("TOOL_EXIT", "SAMPLING_SOURCE", "SAMPLING_URL", "KIT_FRAME_STYLE"):
            self.assertNotIn(key, env)
        self.assertEqual(env["PRESENCE_PENALTY"], "1.5")

    def test_every_sampling_entry_is_complete(self):
        runs, profiles = plan_runs.load_spec(REPO / "bench" / "models.json")
        sampled = [r for r in runs if "sampling" in r]
        self.assertGreaterEqual(len(sampled), 8)
        for run in sampled:
            values, source, url = plan_runs.official_sampling(run, "native-v2", vision=True)
            self.assertEqual(set(values), set(plan_runs.SAMPLING_KEYS))
            self.assertTrue(source and url.startswith("https://huggingface.co/"), run["name"])
            self.assertIn(run["revision"], url, run["name"])
        for name in ("native-v2", "native-v2-t100"):
            self.assertEqual((profiles[name]["sampling"], profiles[name]["tool_exit"]), ("official", "observation"))
            self.assertEqual(profiles[name]["episode_timeout"], 14400)

    def test_local_commands_and_unknown_runs(self):
        out = self.plan("--input", str(self.large), "--profile", "lab", "--runs", "qwen3.5-4b")
        self.assertIn("scripts/run_local.sh", out)
        with self.assertRaises(SystemExit):
            self.plan("--input", str(self.large), "--runs", "no-such-run")
        with self.assertRaises(SystemExit):
            self.plan("--input", str(self.large), "--runs", "qwen3.5-4b", "--submit")


if __name__ == "__main__":
    unittest.main()
