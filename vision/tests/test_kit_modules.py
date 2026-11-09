"""Tests of the kit's support modules: lab_commit, image_tokens, png_util, kit_raster, check_assets
and perception_probe_selftest.

Standard library only (Python 3.9+). Parts need more and skip otherwise:
- the image_tokens processor path runs its helper under a fake vLLM Python (a wrapper around this
  interpreter with stand-in transformers and numpy packages), so the plumbing, the +2 boundary
  tokens and the error handling are tested without transformers; the real processor arithmetic
  was compared with transformers 5.17 (REFERENCE_PROCESSOR below);
- rendering needs KIT_NODE, KIT_RASTER_ROOT (node_modules/@resvg) and KIT_FONTS_MANIFEST;
- the probe selftest needs murdoku_lab (the lab venv) and KIT_TEST_DATA (smoke9 rows and images).
"""

import base64
import contextlib
import hashlib
import io
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zlib
from pathlib import Path
from unittest import mock

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import check_assets  # noqa: E402
import image_tokens  # noqa: E402
import kit_raster  # noqa: E402
import lab_commit  # noqa: E402
import png_util  # noqa: E402

EXPECTED = "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd"
DATA = Path(os.environ.get("KIT_TEST_DATA", "/nonexistent"))
SMOKE9 = DATA / "validation.smoke9.both.jsonl"
HAVE_LAB = importlib.util.find_spec("murdoku_lab") is not None
# Qwen2VLImageProcessor(Fast) of transformers 5.17.0 in env/vllm.txt, configured like the pinned
# Qwen3.5 preprocessor_config.json (patch 16, merge 2, 65536..16777216 pixels), 2026-10-19:
# image_grid_thw.prod() / 4 + 2 for blank images of these sizes.
REFERENCE_PROCESSOR = {(880, 1357): 1178, (680, 1157): 758, (980, 1379): 1335, (1480, 1801): 2578,
                  (2116, 2404): 4952, (4232, 4808): 16322, (1360, 2314): 3026, (100, 50): 74}


def png_bytes(width, height, depth=8, ctype=2, extra=b""):
    header = struct.pack(">IIBBBBB", width, height, depth, ctype, 0, 0, 0)
    chunk = lambda kind, data: (struct.pack(">I", len(data)) + kind + data  # noqa: E731
                                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    bpp = png_util.CHANNELS[ctype] * depth // 8
    body = b"".join(b"\x00" + bytes((x * 7 + y * 3) % 256 for x in range(width * bpp)) for y in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + extra + chunk(b"IDAT", zlib.compress(body)) + chunk(b"IEND", b"")


# ----------------------------------------------------------------------------- lab_commit

@unittest.skipUnless(shutil.which("git"), "needs git")
class LabCommitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "lab"
        (self.repo / "murdoku_lab").mkdir(parents=True)
        (self.repo / "murdoku_lab" / "__init__.py").write_text("")
        (self.repo / "README").write_text("lab\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "x")
        self.head = self.git("rev-parse", "HEAD").strip()
        self.env = mock.patch.dict(os.environ)
        self.env.start()
        os.environ.pop(lab_commit.STAMP_ENV, None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                               *args], capture_output=True, text=True, check=True).stdout

    def stamp(self, commit):
        path = self.root / "stamp.json"
        path.write_text(json.dumps({"commit": commit}))
        return path

    def test_git_clean_and_untracked_outside_the_package(self):
        (self.repo / "jobs").mkdir()
        (self.repo / "jobs" / "x.env").write_text("x")  # a checkout may have an untracked jobs/
        info = lab_commit.lab_commit_info(self.repo)
        self.assertEqual((info["source"], info["commit"], info["dirty"], info["error"]), ("git", self.head, False, None))

    def test_dirty_trees(self):
        (self.repo / "murdoku_lab" / "extra.py").write_text("")  # untracked inside the package
        self.assertTrue(lab_commit.lab_commit_info(self.repo)["dirty"])
        (self.repo / "murdoku_lab" / "extra.py").unlink()
        (self.repo / "README").write_text("changed\n")  # tracked change anywhere
        info = lab_commit.lab_commit_info(self.repo)
        self.assertTrue(info["dirty"])
        self.assertIn("README", " ".join(info["dirty_files"]))
        self.assertIn("dirty", lab_commit.problems(dict(info, commit=EXPECTED))[0])

    def test_stamp_is_ignored_with_git(self):
        os.environ[lab_commit.STAMP_ENV] = str(self.stamp(EXPECTED))
        info = lab_commit.lab_commit_info(self.repo)
        self.assertEqual((info["source"], info["commit"]), ("git", self.head))

    def test_stamp_without_git(self):
        tree = self.root / "extract"
        shutil.copytree(self.repo / "murdoku_lab", tree / "murdoku_lab")
        self.assertIn("KIT_LAB_COMMIT_STAMP is not set", lab_commit.lab_commit_info(tree)["error"])
        os.environ[lab_commit.STAMP_ENV] = str(self.stamp(EXPECTED))
        info = lab_commit.lab_commit_info(tree)
        self.assertEqual((info["source"], info["commit"], info["error"]), ("stamp", EXPECTED, None))
        os.environ[lab_commit.STAMP_ENV] = str(self.stamp("abc"))
        self.assertIn("40 hex", lab_commit.lab_commit_info(tree)["error"])

    def test_assert_exits_1_with_the_expected_commit(self):
        tree = self.root / "extract"
        shutil.copytree(self.repo / "murdoku_lab", tree / "murdoku_lab")
        code = "import lab_commit; info = lab_commit.assert_lab_commit('t'); print(info['source'], info['root'])"
        for commit, status in (("0" * 40, 1), (EXPECTED, 0)):
            env = dict(os.environ, PYTHONPATH=f"{tree}{os.pathsep}{KIT}", KIT_LAB_COMMIT_STAMP=str(self.stamp(commit)))
            proc = subprocess.run([sys.executable, "-c", code], cwd=str(self.root), env=env,
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, status, proc.stderr)
            if status:
                self.assertIn(EXPECTED, proc.stderr)
            else:
                self.assertEqual(proc.stdout.split(), ["stamp", str(tree.resolve())])


# ----------------------------------------------------------------------------- image_tokens

FAKE_TRANSFORMERS = '''
import math
__version__ = "0.fake"

class _Grid:
    def __init__(self, rows):
        self.rows = rows
    def tolist(self):
        return self.rows

class _Processor:
    def __init__(self, merge):
        if merge:
            self.merge_size = merge
    def __call__(self, images, return_tensors=None):
        height, width = images[0].shape[:2]
        f = 32
        h, w = max(f, round(height / f) * f), max(f, round(width / f) * f)
        if h * w > 16777216:
            beta = math.sqrt(height * width / 16777216)
            h, w = math.floor(height / beta / f) * f, math.floor(width / beta / f) * f
        elif h * w < 65536:
            beta = math.sqrt(65536 / (height * width))
            h, w = math.ceil(height * beta / f) * f, math.ceil(width * beta / f) * f
        return {"image_grid_thw": _Grid([[1, h // 16, w // 16]]), "return_tensors": return_tensors}

class _SoftProcessor:
    # Gemma 4: no merge_size; the image fills the budget, in steps of 48 pixels, and the count comes back per image.
    def __call__(self, images, return_tensors=None, max_soft_tokens=280):
        height, width = images[0].shape[:2]
        scale = math.sqrt(max_soft_tokens * 9 * 16 * 16 / (height * width))
        h, w = math.floor(height * scale / 48) * 48, math.floor(width * scale / 48) * 48
        return {"num_soft_tokens_per_image": _Grid([h * w // (48 * 48)]), "return_tensors": return_tensors}

class AutoImageProcessor:
    @staticmethod
    def from_pretrained(model, revision=None):
        if model == "broken":
            raise OSError("no preprocessor_config.json")
        if model == "gemma-like":
            return _SoftProcessor()
        return _Processor(0 if model == "no-merge" else 2)
'''
FAKE_NUMPY = '''
uint8 = "uint8"
class _Array:
    def __init__(self, shape):
        self.shape = shape
def zeros(shape, dtype=None):
    return _Array(tuple(shape))
'''


class ImageTokensTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "fake" / "transformers").mkdir(parents=True)
        (root / "fake" / "numpy").mkdir()
        (root / "fake" / "transformers" / "__init__.py").write_text(FAKE_TRANSFORMERS)
        (root / "fake" / "numpy" / "__init__.py").write_text(FAKE_NUMPY)
        # A "vLLM Python": drops the -I that expected_tokens passes, so the fake packages are found.
        self.python = root / "python"
        self.python.write_text(textwrap.dedent(f"""\
            #!/bin/sh
            [ "$1" = "-I" ] && [ "$2" = "-B" ] || {{ echo "expected -I -B first" >&2; exit 9; }}
            shift 2
            PYTHONPATH={root / 'fake'} exec {sys.executable} "$@"
            """))
        self.python.chmod(0o755)
        self.env = mock.patch.dict(os.environ)
        self.env.start()
        for key in ("KIT_IMAGE_TOKENS_SOURCE", "MODEL", "REVISION", "KIT_VLLM_PYTHON", "VLLM_ARGS"):
            os.environ.pop(key, None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_formula_matches_the_pace_processor(self):
        for (w, h), n in REFERENCE_PROCESSOR.items():
            self.assertEqual(image_tokens.formula_tokens(w, h), n, (w, h))
        self.assertEqual(image_tokens.smart_resize(880, 1357), (896, 1344))  # 27.5 rounds to 28

    def test_processor_path(self):
        os.environ.update(MODEL="Qwen/Qwen3.5-4B", REVISION="851bf6e", KIT_VLLM_PYTHON=str(self.python))
        sizes = [(880, 1357), [680, 1157], (880, 1357)]
        table, source = image_tokens.expected_tokens(sizes)
        self.assertEqual(source, "processor")
        self.assertEqual(table, {(680, 1157): 758, (880, 1357): 1178})
        self.assertEqual((image_tokens.LAST_INFO["model"], image_tokens.LAST_INFO["revision"]),
                         ("Qwen/Qwen3.5-4B", "851bf6e"))
        self.assertEqual(image_tokens.LAST_INFO["grids"]["880x1357"], [1, 84, 56])

    def test_soft_token_processor_uses_the_servers_budget(self):
        # Gemma-4-E4B's numbers at ee0ef60 (transformers 5.17): tokens + 2 boundary tokens, at most the budget.
        os.environ.update(MODEL="gemma-like", KIT_VLLM_PYTHON=str(self.python),
                          VLLM_ARGS='--dtype auto --mm-processor-kwargs {"max_soft_tokens":1120}')
        table, source = image_tokens.expected_tokens([(880, 1357), (980, 1580), (680, 1079)])
        self.assertEqual(source, "processor")
        self.assertEqual(table, {(680, 1079): 1094, (880, 1357): 1068, (980, 1580): 1094})
        self.assertEqual(image_tokens.LAST_INFO["mm_processor_kwargs"], {"max_soft_tokens": 1120})
        self.assertIsNone(image_tokens.LAST_INFO["merge_size"])
        self.assertEqual(image_tokens.LAST_INFO["grids"]["880x1357"], [1066])
        del os.environ["VLLM_ARGS"]  # served without the flag: the processor's default budget
        table, _ = image_tokens.expected_tokens([(980, 1580)])
        self.assertEqual(table, {(980, 1580): 275})
        self.assertIsNone(image_tokens.LAST_INFO["mm_processor_kwargs"])

    def test_serve_flag_parsing(self):
        self.assertEqual(image_tokens.mm_processor_kwargs(""), {})
        self.assertEqual(image_tokens.mm_processor_kwargs("--dtype auto"), {})
        self.assertEqual(image_tokens.mm_processor_kwargs('--a b --mm-processor-kwargs {"x":1} --c d'), {"x": 1})
        self.assertEqual(image_tokens.mm_processor_kwargs('--mm-processor-kwargs={"x":1}'), {"x": 1})
        os.environ["VLLM_ARGS"] = '--mm-processor-kwargs {"y":2}'
        self.assertEqual(image_tokens.mm_processor_kwargs(), {"y": 2})
        for bad in ("--mm-processor-kwargs", "--mm-processor-kwargs {oops", "--mm-processor-kwargs [1]"):
            with self.subTest(bad=bad), self.assertRaises(image_tokens.ImageTokenError):
                image_tokens.mm_processor_kwargs(bad)

    def test_processor_errors(self):
        for model, fragment in (("no-merge", "no merge_size"), ("broken", "no preprocessor_config")):
            with self.subTest(model=model), self.assertRaisesRegex(image_tokens.ImageTokenError, fragment):
                image_tokens.expected_tokens([(10, 10)], model=model, python=str(self.python))
        with self.assertRaisesRegex(image_tokens.ImageTokenError, "KIT_VLLM_PYTHON"):
            image_tokens.expected_tokens([(10, 10)], model="m")
        with self.assertRaisesRegex(image_tokens.ImageTokenError, "MODEL"):
            image_tokens.expected_tokens([(10, 10)], python=str(self.python))
        os.environ["KIT_IMAGE_TOKENS_SOURCE"] = "guess"
        with self.assertRaisesRegex(image_tokens.ImageTokenError, "formula"):
            image_tokens.expected_tokens([(10, 10)])

    def test_formula_source_is_explicit(self):
        os.environ["KIT_IMAGE_TOKENS_SOURCE"] = "formula"
        self.assertEqual(image_tokens.expected_tokens([(880, 1357)]), ({(880, 1357): 1178}, "formula"))

    def test_png_helpers(self):
        data = png_bytes(3, 2)
        self.assertEqual(image_tokens.png_size(data), (3, 2))
        url = "data:image/png;base64," + base64.b64encode(data).decode()
        self.assertEqual(image_tokens.data_url_bytes(url), data)
        for bad in (b"GIF89a", data[:12] + b"IDAT" + data[16:]):
            with self.assertRaises(image_tokens.ImageTokenError):
                image_tokens.png_size(bad)
        with self.assertRaises(image_tokens.ImageTokenError):
            image_tokens.data_url_bytes("images/x.png")


# ----------------------------------------------------------------------------- png_util

def filtered_png(width, height, rows, bpp, ctype):
    """A PNG whose row y uses filter type y % 5, encoded by hand (the decoder must undo each)."""
    out, prev = [], bytes(width * bpp)
    for y, row in enumerate(rows):
        kind = y % 5
        line = bytearray()
        for x in range(len(row)):
            a = row[x - bpp] if x >= bpp else 0
            b, c = prev[x], prev[x - bpp] if x >= bpp else 0
            pred = [0, a, b, (a + b) >> 1, png_util._paeth(a, b, c)][kind]
            line.append((row[x] - pred) & 0xFF)
        out.append(bytes([kind]) + bytes(line))
        prev = row
    header = struct.pack(">IIBBBBB", width, height, 8, ctype, 0, 0, 0)
    return (png_util.SIGNATURE + png_util._chunk(b"IHDR", header)
            + png_util._chunk(b"IDAT", zlib.compress(b"".join(out))) + png_util._chunk(b"IEND", b""))


class PngUtilTest(unittest.TestCase):
    def test_every_filter_type_round_trips(self):
        width, height, bpp = 7, 10, 4
        rows = [bytes((x * 37 + y * 101 + (x * y) % 13) % 256 for x in range(width * bpp)) for y in range(height)]
        data = filtered_png(width, height, rows, bpp, 6)
        w, h, depth, ctype, pixels, kept = png_util.decode(data)
        self.assertEqual((w, h, depth, ctype, bytes(pixels)), (width, height, 8, 6, b"".join(rows)))
        big = png_util.decode(png_util.upscale_nearest(data, 2))
        self.assertEqual(big[:2], (14, 20))
        for y in range(20):
            for x in range(14):
                got = big[4][(y * 14 + x) * 4:(y * 14 + x + 1) * 4]
                self.assertEqual(got, rows[y // 2][(x // 2) * 4:(x // 2 + 1) * 4])

    def test_palette_and_chunks_are_kept(self):
        plte = png_util._chunk(b"PLTE", bytes(range(12)))
        data = png_bytes(5, 3, ctype=3, extra=plte)
        out = png_util.upscale_nearest(data, 3)
        self.assertEqual(png_util.size(out), (15, 9))
        self.assertIn((b"PLTE", bytes(range(12))), png_util.chunks(out))

    def test_rejects(self):
        good = png_bytes(4, 4)
        broken = bytearray(good)
        broken[-20] ^= 1  # inside IDAT: CRC mismatch
        cases = {"interlaced": png_bytes(4, 4)[:28] + b"\x01" + png_bytes(4, 4)[29:],
                 "bit depth": png_bytes(4, 4, depth=1, ctype=0), "CRC": bytes(broken), "signature": b"x" + good[1:]}
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(png_util.PngError):
                png_util.upscale_nearest(data, 2)
        self.assertEqual(png_util.upscale_nearest(good, 1), png_util.encode(*png_util.decode(good)))

    def test_published_image_if_available(self):
        images = sorted((DATA / "images").glob("*-fluent.png"))
        if not images:
            self.skipTest("set KIT_TEST_DATA for a published screenshot")
        data = images[0].read_bytes()
        w, h = image_tokens.png_size(data)
        out = png_util.upscale_nearest(data, 2)
        self.assertEqual(image_tokens.png_size(out), (2 * w, 2 * h))
        self.assertEqual(out, png_util.upscale_nearest(data, 2))  # deterministic


# ----------------------------------------------------------------------------- kit_raster

class KitRasterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def manifest(self, files, directory="fonts"):
        path = self.root / "fonts.json"
        path.write_text(json.dumps({"schema": "kit.fonts/1", "dir": directory, "files": files}))
        os.environ["KIT_FONTS_MANIFEST"] = str(path)
        return path

    def test_shipped_manifest_pins_the_fonts_in_the_repository(self):
        data = json.loads((KIT / "raster" / "fonts.json").read_text())
        self.assertEqual((data["schema"], data["dir"]), ("kit.fonts/1", "fonts"))
        for entry in data["files"]:
            content = (KIT / "raster" / "fonts" / entry["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), entry["sha256"], entry["file"])
        self.assertEqual([f["file"] for f in data["files"]], ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
                                                              "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf"])
        self.assertTrue(all(len(f["sha256"]) == 64 for f in data["files"]))
        self.assertTrue((KIT / "raster" / "rasterize.mjs").is_file())

    def test_fonts_are_checked(self):
        (self.root / "fonts").mkdir()
        (self.root / "fonts" / "A.ttf").write_bytes(b"font")
        good = hashlib.sha256(b"font").hexdigest()
        self.manifest([{"file": "A.ttf", "sha256": good}])  # dir relative to the manifest
        self.assertEqual(kit_raster.fonts()[0]["path"], str((self.root / "fonts" / "A.ttf").resolve()))
        self.manifest([{"file": "A.ttf", "sha256": "0" * 64}])
        os.utime(self.root / "fonts.json", ns=(1, 1))  # a new cache key
        with self.assertRaisesRegex(kit_raster.RasterError, "pins"):
            kit_raster.fonts()
        self.manifest([{"file": "B.ttf", "sha256": good}])
        os.utime(self.root / "fonts.json", ns=(2, 2))
        with self.assertRaisesRegex(kit_raster.RasterError, "missing"):
            kit_raster.fonts()

    def test_resvg_version_is_pinned(self):
        node = os.environ.get("KIT_NODE") or shutil.which("node")
        if not node:
            self.skipTest("no node")
        fake = self.root / "node_modules" / "@resvg" / "resvg-js"
        fake.mkdir(parents=True)
        (fake / "package.json").write_text(json.dumps({"name": "@resvg/resvg-js", "version": "2.6.0", "main": "index.js"}))
        (fake / "index.js").write_text("exports.Resvg = class {};\n")
        os.environ.update(KIT_NODE=node, KIT_RASTER_ROOT=str(self.root))
        with self.assertRaisesRegex(kit_raster.RasterError, "2.6.0"):
            kit_raster.png_from_svg('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>')

    def test_render_is_deterministic(self):
        if not all(os.environ.get(k) for k in ("KIT_NODE", "KIT_RASTER_ROOT", "KIT_FONTS_MANIFEST")):
            self.skipTest("set KIT_NODE, KIT_RASTER_ROOT and KIT_FONTS_MANIFEST")
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40"><style>text{font-family:Arial,'
               'sans-serif}</style><rect width="120" height="40" fill="#fff"/><text x="4" y="28" font-size="20">'
               'Ag b7</text></svg>')
        first, second = kit_raster.png_from_svg(svg), kit_raster.png_from_svg(svg)
        self.assertEqual(first, second)
        self.assertEqual(image_tokens.png_size(first), (120, 40))
        info = kit_raster.raster_info()
        self.assertEqual(info["resvg"], kit_raster.RESVG_VERSION)
        self.assertEqual(len(info["fonts"]), len(json.loads(Path(os.environ["KIT_FONTS_MANIFEST"]).read_text())["files"]))
        blank = kit_raster.png_from_svg(svg.replace("Ag b7", ""))
        self.assertNotEqual(first, blank)  # the text was drawn with the manifest's fonts


# ----------------------------------------------------------------------------- check_assets

class CheckAssetsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.assets = self.root / "hf"
        (self.assets / "images").mkdir(parents=True)
        files = {}
        for case in ("a", "b"):
            data = png_bytes(2, 2) + case.encode()
            (self.assets / "images" / f"{case}-fluent.png").write_bytes(data)
            files[f"images/{case}-fluent.png"] = hashlib.sha256(data).hexdigest()
        (self.assets / "receipt.json").write_text(json.dumps({"revision": "3fc8b232", "files": files}))
        self.files = files

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, *specs):
        path = self.root / "shard.jsonl"
        lines = []
        for uid, image in specs:
            content = [{"type": "text", "text": "x"}] + ([{"type": "image_url", "image_url": {"url": image}}]
                                                          if image else [])
            query = {"prompt_uid": uid, "paired_case_id": uid.split("-")[0],
                     "murdoku_observation": "vision" if "-vision" in uid else "text",
                     "messages": [{"role": "user", "content": content if image else "x"}]}
            lines.append(json.dumps({"query": query}))
        path.write_text("\n".join(lines) + "\n")
        return path

    def run_cli(self, *args):
        """As scripts/run_local.sh runs it: python -I, from another directory."""
        proc = subprocess.run([sys.executable, "-I", "-B", str(KIT / "check_assets.py"), *map(str, args)],
                              cwd=str(self.root), capture_output=True, text=True)
        return proc.returncode, proc.stdout + proc.stderr

    def test_text_shard_passes_without_asset_root(self):
        code, out = self.run_cli("--input", self.rows(("a-vxt", None), ("b", None)))
        self.assertEqual(code, 0, out)
        self.assertIn("no screenshot rows", out)

    def test_vision_rows(self):
        shard = self.rows(("a-vision", "images/a-fluent.png"), ("b-vision-vt", "images/b-fluent.png"),
                          ("c-vision", "data:image/png;base64,AAAA"))
        self.assertEqual(self.run_cli("--input", shard, "--asset-root", self.assets)[0], 0)
        self.assertEqual(self.run_cli("--input", shard)[0], 2)  # vision rows need the asset root
        (self.assets / "images" / "b-fluent.png").write_bytes(b"changed")
        code, out = self.run_cli("--input", shard, "--asset-root", self.assets)
        self.assertEqual(code, 1)
        self.assertIn("b-fluent.png sha256", out)

    def test_unlisted_missing_and_escaping_files(self):
        (self.assets / "images" / "z-fluent.png").write_bytes(b"z")
        (self.root / "outside.png").write_bytes(b"o")
        for image, fragment in (("images/z-fluent.png", "not listed"), ("../outside.png", "outside")):
            with self.subTest(image=image):
                code, out = self.run_cli("--input", self.rows(("z-vision", image)), "--asset-root", self.assets)
                self.assertEqual(code, 1)
                self.assertIn(fragment, out)
        (self.assets / "images" / "a-fluent.png").unlink()
        code, out = self.run_cli("--input", self.rows(("a-vision", "images/a-fluent.png")), "--asset-root", self.assets)
        self.assertEqual(code, 1)
        self.assertIn("does not exist", out)

    def test_permutation_and_full_pages(self):
        shard = self.rows(("a-vision", "images/a-fluent.png"))
        perm = self.root / "perm.json"
        perm.write_text(json.dumps({"pairs": {"a": {"image": "images/b-fluent.png",
                                                    "sha256": self.files["images/b-fluent.png"]}}}))
        self.assertEqual(self.run_cli("--input", shard, "--asset-root", self.assets, "--permutation", perm)[0], 0)
        perm.write_text(json.dumps({"pairs": {"a": {"image": "images/b-fluent.png", "sha256": "0" * 64}}}))
        self.assertEqual(self.run_cli("--input", shard, "--asset-root", self.assets, "--permutation", perm)[0], 1)
        perm.write_text(json.dumps({"pairs": {}, "singletons": []}))
        self.assertEqual(self.run_cli("--input", shard, "--asset-root", self.assets, "--permutation", perm)[0], 1)
        full = self.root / "full"
        (full / "images").mkdir(parents=True)
        (full / "images" / "a-full-fluent.png").write_bytes(b"page")
        (full / "receipt.json").write_text(json.dumps({"files": {"images/a-full-fluent.png":
                                                                 hashlib.sha256(b"page").hexdigest()}}))
        code, out = self.run_cli("--input", shard, "--asset-root", self.assets, "--full-dir", full)
        self.assertEqual(code, 0, out)
        self.assertIn("1 VF pages", out)
        (full / "images" / "a-full-fluent.png").write_bytes(b"other")
        self.assertEqual(self.run_cli("--input", shard, "--asset-root", self.assets, "--full-dir", full)[0], 1)
        (full / "receipt.json").unlink()
        self.assertEqual(self.run_cli("--input", shard, "--asset-root", self.assets, "--full-dir", full)[0], 2)

    def test_self_contained(self):
        imports = [line for line in (KIT / "check_assets.py").read_text().splitlines()
                   if line.startswith(("import ", "from "))]
        self.assertTrue(all(line.split()[1] in ("__future__", "argparse", "hashlib", "json", "sys", "pathlib")
                            for line in imports), imports)
        self.assertEqual(check_assets.main(["--input", str(self.rows(("b", None)))]), 0)


# ----------------------------------------------------------------------------- perception_probe_selftest

@unittest.skipUnless(HAVE_LAB, "murdoku_lab is not importable (run with the lab venv)")
@unittest.skipUnless(SMOKE9.is_file(), "set KIT_TEST_DATA to a directory with validation.smoke9.both.jsonl")
class ProbeSelftestTest(unittest.TestCase):
    def run_selftest(self, out, *extra):
        cmd = [sys.executable, "-I", "-B", str(KIT / "perception_probe_selftest.py"), str(SMOKE9), "--asset-root", str(DATA),
               "--out", str(out), *extra]
        return subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

    def test_smoke9_passes(self):
        lab = Path(importlib.util.find_spec("murdoku_lab").origin).resolve().parents[1]
        if not (lab / ".git").exists() and not os.environ.get("KIT_LAB_COMMIT_STAMP"):
            self.skipTest("a lab tree without .git needs KIT_LAB_COMMIT_STAMP")
        if os.environ.get("PYTHONPATH"):
            # -I ignores PYTHONPATH: the selftest must find this lab through the venv's own install.
            probe = subprocess.run([sys.executable, "-I", "-B", "-c", "import importlib.util as u; "
                                    "print(u.find_spec('murdoku_lab').origin)"],
                                   capture_output=True, text=True)
            if probe.returncode or Path(probe.stdout.strip()).resolve().parents[1] != lab:
                self.skipTest("under -I this venv imports a different murdoku_lab than PYTHONPATH (local extract)")
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.run_selftest(tmp, "--expect", "9")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads((Path(tmp) / "selftest_report.json").read_text())
            self.assertEqual(set(report["checks"].values()), {9})
            self.assertEqual(len(report["expectations"]), 11)
            self.assertEqual(self.run_selftest(tmp, "--expect", "106").returncode, 2)

    def test_in_process(self):
        import perception_probe_selftest as PS
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            try:
                code = PS.main([str(SMOKE9), "--asset-root", str(DATA), "--out", tmp, "--expect", "9",
                                "--cases", "3ab77f3db998dc35,992c206c4bf740b7"])
            except SystemExit as exc:  # assert_lab_commit refused this lab
                self.skipTest(str(exc))
            report = json.loads((Path(tmp) / "selftest_report.json").read_text())
        self.assertEqual(code, 0, report["failures"])
        self.assertEqual(report["per_case"]["992c206c4bf740b7"]["multi_cell_sprites"], 17)  # prototype: 17
        self.assertEqual(report["per_case"]["3ab77f3db998dc35"]["sprites"], 12)


if __name__ == "__main__":
    unittest.main()
