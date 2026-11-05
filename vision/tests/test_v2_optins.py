"""Unit tests of the benchmark v2 opt-ins added to existing kit modules (msb-v2 pilot).

image_tokens: KIT_IMAGE_TOKENS_TABLE (source "measured"). perception_probe: KIT_PROBE_EXTRA=d1 (group
D1 and its thinking-on canary base N1; lab). vision_bench: adopt_preflight (lab). The default
behaviour of the same modules is covered by tests/test_default_path_identity.py.
"""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import image_tokens  # noqa: E402

HAVE_LAB = importlib.util.find_spec("murdoku_lab") is not None and bool(os.environ.get("KIT_TEST_LAB_PATH"))
CONFIG = KIT / "protocols" / "mpp1.json"
QWEN = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")


def _env(**values):
    env = {k: v for k, v in os.environ.items()
           if k not in ("KIT_IMAGE_TOKENS_SOURCE", "KIT_IMAGE_TOKENS_TABLE", "KIT_PROBE_EXTRA", "KIT_PROTOCOL_CONFIG",
                        "KIT_D1_MAX_TOKENS", "MODEL", "REVISION")}
    env.update(values)
    return env


class MeasuredTableTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "image_tokens_by_size.json"
        self.path.write_text(json.dumps({"schema": "kit.image-tokens-by-size/1", "source": "measured",
                                         "tokens": [[884, 1403, 1214], [884, 1504, 1318]],
                                         "by_size": {"884x1403": 1214, "884x1504": 1318, "680x1079": 750}}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_measured_table_is_used(self):
        with mock.patch.dict(os.environ, _env(KIT_IMAGE_TOKENS_TABLE=str(self.path)), clear=True):
            self.assertEqual(image_tokens.source(), "measured")
            table, source = image_tokens.expected_tokens([(884, 1504), (680, 1079)])
        self.assertEqual(source, "measured")
        self.assertEqual(table, {(680, 1079): 750, (884, 1504): 1318})

    def test_missing_size_is_an_error(self):
        with mock.patch.dict(os.environ, _env(KIT_IMAGE_TOKENS_TABLE=str(self.path)), clear=True):
            with self.assertRaises(image_tokens.ImageTokenError):
                image_tokens.expected_tokens([(1274, 1894)])

    def test_conflicts_and_misuse(self):
        with mock.patch.dict(os.environ, _env(KIT_IMAGE_TOKENS_TABLE=str(self.path), KIT_IMAGE_TOKENS_SOURCE="formula"),
                             clear=True):
            with self.assertRaises(image_tokens.ImageTokenError):
                image_tokens.source()
        with mock.patch.dict(os.environ, _env(KIT_IMAGE_TOKENS_SOURCE="measured"), clear=True):
            with self.assertRaises(image_tokens.ImageTokenError):
                image_tokens.source()
        with mock.patch.dict(os.environ, _env(KIT_IMAGE_TOKENS_TABLE=str(self.path), KIT_IMAGE_TOKENS_SOURCE="measured"),
                             clear=True):
            self.assertEqual(image_tokens.source(), "measured")

    def test_bad_tables(self):
        cases = [{"schema": "x", "source": "measured", "tokens": [[1, 1, 1]]},
                 {"schema": "kit.image-tokens-by-size/1", "source": "processor", "tokens": [[1, 1, 1]]},
                 {"schema": "kit.image-tokens-by-size/1", "source": "measured", "tokens": []},
                 {"schema": "kit.image-tokens-by-size/1", "source": "measured", "tokens": [[1, 1, 1]],
                  "by_size": {"1x1": 2}}]
        for case in cases:
            self.path.write_text(json.dumps(case))
            with self.subTest(case=case), self.assertRaises(image_tokens.ImageTokenError):
                image_tokens.measured_table(self.path)

    def test_default_unchanged(self):
        with mock.patch.dict(os.environ, _env(), clear=True):
            self.assertEqual(image_tokens.source(), "processor")
        with mock.patch.dict(os.environ, _env(KIT_IMAGE_TOKENS_SOURCE="formula"), clear=True):
            self.assertEqual(image_tokens.expected_tokens([(884, 1606)]), ({(884, 1606): 1402}, "formula"))


@unittest.skipUnless(HAVE_LAB, "needs murdoku_lab and KIT_TEST_LAB_PATH (lab suite)")
class ProbeExtraTest(unittest.TestCase):
    CODE = ("import json, sys; sys.path.insert(0, sys.argv[1]); import perception_probe as m; "
            "print(json.dumps([list(m.GROUPS), m.GROUPS.get('D1'), m.CANARY_BASE, sorted(m.CANARY_REQUESTS), "
            "m.parse_groups('D1')]))")

    def run_probe(self, **env):
        return subprocess.run([sys.executable, "-B", "-c", self.CODE, str(KIT)], capture_output=True, text=True,
                              env=_env(**env))

    def test_d1_group(self):
        proc = self.run_probe(KIT_PROBE_EXTRA="d1", KIT_PROTOCOL_CONFIG=str(CONFIG), MODEL=QWEN[0], REVISION=QWEN[1])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        order, d1, canary_base, canary_requests, parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(order, ["V-off", "N-off", "T-off", "S-off", "V2-off", "V-on", "D1", "VF-off"])
        self.assertEqual(d1, {"image": "own", "text": "vision", "thinking": True, "max_tokens": 32768,
                              "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0,
                                           "presence_penalty": 1.5, "repetition_penalty": 1}})
        self.assertEqual(canary_base["D1"], "N1")
        self.assertEqual(canary_requests, ["N", "N1", "NF"])
        self.assertEqual(parsed, ["D1"])

    def test_d1_max_tokens_and_unknown_model(self):
        proc = self.run_probe(KIT_PROBE_EXTRA="d1", KIT_PROTOCOL_CONFIG=str(CONFIG), KIT_D1_MAX_TOKENS="81920",
                              MODEL="some/model", REVISION="0" * 40)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        d1 = json.loads(proc.stdout.strip().splitlines()[-1])[1]
        self.assertEqual(d1["max_tokens"], 81920)
        self.assertEqual(d1["sampling"]["top_k"], -1)  # neutral default

    def test_refusals(self):
        self.assertNotEqual(self.run_probe(KIT_PROBE_EXTRA="d1").returncode, 0)  # no KIT_PROTOCOL_CONFIG
        self.assertNotEqual(self.run_probe(KIT_PROBE_EXTRA="d2", KIT_PROTOCOL_CONFIG=str(CONFIG)).returncode, 0)

    def test_default_has_no_d1(self):
        proc = subprocess.run([sys.executable, "-B", "-c", self.CODE.replace("m.parse_groups('D1')", "None"), str(KIT)],
                              capture_output=True, text=True, env=_env())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        order, d1, canary_base, canary_requests, _ = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertNotIn("D1", order)
        self.assertIsNone(d1)
        self.assertEqual(canary_requests, ["N", "NF"])


@unittest.skipUnless(HAVE_LAB, "needs murdoku_lab and KIT_TEST_LAB_PATH (lab suite)")
class AdoptPreflightTest(unittest.TestCase):
    def tearDown(self):
        import vision_bench  # noqa: E402
        vision_bench.reset_preflight()

    def test_adopted_preflight_skips_v1(self):
        import vision_bench  # noqa: E402
        vision_bench.reset_preflight()
        vision_bench.adopt_preflight({"ok": True}, "/x/mpp1_preflight.json", {(884, 1504): 1318, "884x1403": 1214},
                                     "measured")
        self.assertEqual(vision_bench._PREFLIGHT["expected"], {(884, 1504): 1318, (884, 1403): 1214})
        self.assertEqual(vision_bench._predicted((884, 1504)), (1318, "measured"))
        self.assertEqual(vision_bench._predicted((1, 1)), (None, "unknown"))

        async def never(*args, **kwargs):
            raise AssertionError("the v1 preflight ran")

        args = type("A", (), {"out": tempfile.mkdtemp()})()
        with mock.patch.object(vision_bench, "preflight", never):
            asyncio.run(vision_bench._ensure_preflight(args, {"prompt_uid": "u"}))

    def test_failed_adopted_preflight_stops(self):
        import vision_bench  # noqa: E402
        vision_bench.reset_preflight()
        vision_bench.adopt_preflight({"ok": False, "errors": ["g2"]}, "/x/p.json", {}, "measured")
        args = type("A", (), {"out": tempfile.mkdtemp()})()
        with self.assertRaises(SystemExit):
            asyncio.run(vision_bench._ensure_preflight(args, {"prompt_uid": "u"}))


if __name__ == "__main__":
    unittest.main()
