"""Tests of kit_raster's scale support and selftest (benchmark v2, P0) and of rasterize.mjs --zoom.

Standard library only (Python 3.9+). The argv, helper and selftest-logic tests run anywhere (the
subprocess and the renderer are replaced by recorders); rendering needs KIT_NODE, KIT_RASTER_ROOT
(node_modules/@resvg) and KIT_FONTS_MANIFEST, as scripts/self_test.py --track vision sets them. With
KIT_BEFORE_TREE=<copy of the kit before the change> the default command is compared with that copy's
kit_raster.py, and the default render bytes with that copy's rasterize.mjs.
"""

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import kit_raster  # noqa: E402

BEFORE = os.environ.get("KIT_BEFORE_TREE")
RENDER_ENV = ("KIT_NODE", "KIT_RASTER_ROOT", "KIT_FONTS_MANIFEST")
HAVE_RENDER = all(os.environ.get(k) for k in RENDER_ENV)
SELFTEST_SVG = KIT / "raster" / "selftest.svg"
SELFTEST_JSON = KIT / "raster" / "selftest.json"
# Measured on 10-25 with resvg-js 2.6.2 (spec 1.2) and the current dev pool sizes.
MEASURED = {(980, 1457): (1274, 1894), (680, 1079): (884, 1403), (680, 1235): (884, 1606),
            (880, 1357): (1144, 1764), (680, 1157): (884, 1504), (780, 1179): (1014, 1533),
            (780, 1257): (1014, 1634), (880, 1279): (1144, 1663), (980, 1379): (1274, 1793)}
FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + (4).to_bytes(4, "big") + (3).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Recorder:
    """Stands in for subprocess.run: answers --version and renders, records every call."""

    def __init__(self):
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((list(cmd), kwargs))
        if "--version" in cmd:
            out = json.dumps({"node": "v0.0.0", "resvg": kit_raster.RESVG_VERSION, "root": "x"}).encode()
        else:
            out = FAKE_PNG
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")

    def renders(self):
        return [call for call in self.calls if "--version" not in call[0]]


class _FakeEnv(unittest.TestCase):
    """A fonts manifest with one real file and KIT_NODE pointing at an existing file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "fonts").mkdir()
        (self.root / "fonts" / "A.ttf").write_bytes(b"font")
        manifest = self.root / "fonts.json"
        manifest.write_text(json.dumps({"schema": "kit.fonts/1", "dir": "fonts",
                                        "files": [{"file": "A.ttf", "sha256": hashlib.sha256(b"font").hexdigest()}]}))
        self.env = mock.patch.dict(os.environ, {"KIT_NODE": sys.executable, "KIT_RASTER_ROOT": str(self.root),
                                                "KIT_FONTS_MANIFEST": str(manifest)})
        self.env.start()
        self.cache = mock.patch.dict(kit_raster._CACHE, {"fonts": {}, "version": {}})
        self.cache.start()

    def tearDown(self):
        self.cache.stop()
        self.env.stop()
        self.tmp.cleanup()

    def record(self, module, **kwargs):
        recorder = Recorder()
        with mock.patch("subprocess.run", recorder):
            module.png_from_svg("<svg/>", **kwargs)
        (render,) = recorder.renders()
        return render


class ArgvTest(_FakeEnv):
    def test_default_command_is_unchanged(self):
        cmd, kwargs = self.record(kit_raster)
        fonts = [str((self.root / "fonts" / "A.ttf").resolve())]
        self.assertEqual(cmd, [str(Path(sys.executable).resolve()), str(kit_raster.SCRIPT), "--fonts", json.dumps(fonts)])
        self.assertNotIn("--zoom", cmd)
        self.assertEqual(kwargs["env"], dict(os.environ, KIT_RASTER_ROOT=str(self.root.resolve())))
        self.assertEqual(kwargs["input"], b"<svg/>")
        self.assertEqual(kwargs["timeout"], 60)
        if BEFORE:
            before = load_module(Path(BEFORE) / "kit_raster.py", "kit_raster_before")
            with mock.patch.dict(before._CACHE, {"fonts": {}, "version": {}}):
                old_cmd, old_kwargs = self.record(before)
            self.assertEqual(old_cmd[1], str(before.SCRIPT))
            self.assertEqual(cmd[:1] + cmd[2:], old_cmd[:1] + old_cmd[2:])
            self.assertEqual(Path(cmd[1]).name, Path(old_cmd[1]).name)
            self.assertEqual(kwargs, old_kwargs)

    def test_scale_none_is_the_default(self):
        self.assertEqual(self.record(kit_raster, scale=None), self.record(kit_raster))

    def test_scale_adds_zoom(self):
        default_cmd, default_kwargs = self.record(kit_raster)
        for scale, text in ((1.3, "1.3"), (1.30, "1.3"), (2, "2"), (1.25, "1.25"), (0.5, "0.5"), (4, "4"),
                            (1.23456, "1.2346")):
            cmd, kwargs = self.record(kit_raster, scale=scale)
            self.assertEqual(cmd, default_cmd + ["--zoom", text])
            self.assertEqual(kwargs, default_kwargs)

    def test_invalid_scales_raise_before_running_anything(self):
        for bad in (0, 0.0, -1, -0.5, float("nan"), float("inf"), float("-inf"), 4.0001, 5, True, False, "1.3",
                    [1.3], 0.00001):
            recorder = Recorder()
            with mock.patch("subprocess.run", recorder), self.assertRaises(ValueError, msg=repr(bad)):
                kit_raster.png_from_svg("<svg/>", scale=bad)
            self.assertEqual(recorder.calls, [], repr(bad))


class HelperTest(unittest.TestCase):
    def test_canonical_scale(self):
        self.assertEqual([kit_raster.canonical_scale(s) for s in (1.3, 1.30, 1.299999999, 2, 2.0, 0.05, 3.5)],
                         ["1.3", "1.3", "1.3", "2", "2", "0.05", "3.5"])
        for bad in (0, -1, math.nan, math.inf, 4.5, True, "2", None):
            with self.assertRaises(ValueError):
                kit_raster.canonical_scale(bad)

    def test_expected_size_table(self):
        for (w, h), want in MEASURED.items():
            self.assertEqual(kit_raster.expected_size(w, h, 1.3), want, (w, h))
        self.assertEqual(kit_raster.expected_size(400, 300, 1.3), (520, 390))
        self.assertEqual(kit_raster.expected_size(400, 300, 1), (400, 300))
        self.assertEqual(kit_raster.expected_size(3, 5, 0.5), (2, 3))  # 1.5 -> 2, 2.5 -> 3 (half up)
        self.assertEqual(kit_raster.expected_size(1480, 1801, 1.3), (1924, 2341))
        with self.assertRaises(ValueError):
            kit_raster.expected_size(10, 10, 0)

    def test_svg_size(self):
        self.assertEqual(kit_raster.svg_size('<svg xmlns="http://www.w3.org/2000/svg" width="980" height="1457" '
                                             'viewBox="0 0 980 1457"><rect stroke-width="3"/></svg>'), (980, 1457))
        self.assertEqual(kit_raster.svg_size("<?xml version='1.0'?>\n<svg\n  height='30px' width='40.5'>"), (40.5, 30))
        self.assertEqual(kit_raster.svg_size('<svg stroke-width="2" width="7" height="9">'), (7, 9))
        for bad in ("<g/>", '<svg width="50%" height="10">', '<svg width="10">', '<svg height="1" width="2em">'):
            with self.assertRaises(ValueError, msg=bad):
                kit_raster.svg_size(bad)
        self.assertEqual(kit_raster.svg_size(SELFTEST_SVG.read_text(encoding="utf-8")), (400, 300))

    def test_import_has_no_side_effects(self):
        code = ("import os, subprocess, sys, urllib.request\n"
                "def boom(*a, **k): raise AssertionError('subprocess at import')\n"
                "subprocess.run = subprocess.Popen = boom\n"
                "opener = urllib.request.urlopen\n"
                f"sys.path.insert(0, {str(KIT)!r})\n"
                "import kit_raster\n"
                "assert urllib.request.urlopen is opener\n"
                "assert kit_raster._CACHE == {'fonts': {}, 'version': {}}\n"
                "print('ok')\n")
        before = sorted(p.name for p in KIT.iterdir())
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual((proc.returncode, proc.stdout.strip()), (0, "ok"), proc.stderr)
        self.assertEqual(sorted(p.name for p in KIT.iterdir()), before)

    def test_shipped_selftest_pins(self):
        pinned = json.loads(SELFTEST_JSON.read_text(encoding="utf-8"))
        self.assertEqual(pinned["schema"], kit_raster.SELFTEST_SCHEMA)
        self.assertEqual(pinned["svg_sha256"], hashlib.sha256(SELFTEST_SVG.read_bytes()).hexdigest())
        self.assertEqual(pinned["svg_size"], [400, 300])
        self.assertEqual(pinned["resvg"], kit_raster.RESVG_VERSION)
        shipped = json.loads((KIT / "raster" / "fonts.json").read_text(encoding="utf-8"))
        self.assertEqual(pinned["fonts"], [{"file": f["file"], "sha256": f["sha256"]} for f in shipped["files"]])
        self.assertEqual([c["zoom"] for c in pinned["cases"]], [None, 1.3])
        self.assertEqual([(c["width"], c["height"]) for c in pinned["cases"]], [(400, 300), (520, 390)])
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", c["sha256"]) for c in pinned["cases"]))
        self.assertTrue(set(pinned["host"]) >= {"system", "machine"} and pinned["node"])
        svg = SELFTEST_SVG.read_text(encoding="utf-8")
        for face in ('font-size="26">', 'font-weight="bold">', 'font-style="italic">',
                     'font-weight="bold" font-style="italic">'):
            self.assertIn(face, svg)
        text = svg + SELFTEST_JSON.read_text(encoding="utf-8")
        self.assertFalse([c for c in text if 0x3000 <= ord(c) <= 0x9FFF or ord(c) > 0x7F])


class SelftestLogicTest(unittest.TestCase):
    """kit_raster.selftest with the renderer replaced: pass, cross-host, mismatch, unusable, update."""

    FONTS = [{"file": "DejaVuSans.ttf", "sha256": "a" * 64}]
    HOST = {"system": "Linux", "machine": "x86_64", "node": "v20.0.0"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.svg = self.root / "s.svg"
        self.svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300"/>')
        self.pinned = self.root / "pinned.json"
        self.renders = {None: b"A", 1.3: b"B"}
        self.sizes = {None: (400, 300), 1.3: (520, 390)}
        self.flaky = False
        self.host = dict(self.HOST)
        self.info = {"resvg": "2.6.2", "fonts": self.FONTS}
        self.counter = 0
        patches = [mock.patch.object(kit_raster, "raster_info", lambda: dict(self.info)),
                   mock.patch.object(kit_raster, "host_info", lambda: dict(self.host)),
                   mock.patch.object(kit_raster, "png_from_svg", self.fake_render),
                   mock.patch.object(kit_raster, "png_size", lambda data: self.sizes[self.last])]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def fake_render(self, svg, *, timeout=60, scale=None):
        key = None if scale is None else float(kit_raster.canonical_scale(scale))
        self.last = key
        self.counter += 1
        return self.renders[key] + (bytes([self.counter]) if self.flaky else b"")

    def run_selftest(self, **kwargs):
        return kit_raster.selftest(self.svg, self.pinned, **kwargs)

    def pin(self):
        code, report = self.run_selftest(update=True)
        self.assertEqual((code, report["status"]), (0, "updated"))
        return json.loads(self.pinned.read_text())

    def test_update_then_pass(self):
        pinned = self.pin()
        self.assertEqual(pinned["host"], {"system": "Linux", "machine": "x86_64"})
        self.assertEqual(pinned["node"], "v20.0.0")
        self.assertEqual([(c["zoom"], c["width"], c["sha256"]) for c in pinned["cases"]],
                         [(None, 400, hashlib.sha256(b"A").hexdigest()), (1.3, 520, hashlib.sha256(b"B").hexdigest())])
        code, report = self.run_selftest()
        self.assertEqual((code, report["status"], report["ok"]), (0, "pass", True))
        self.assertEqual(self.counter, 8)  # 2 cases x 2 renders, twice

    def test_same_host_sha_mismatch_fails(self):
        self.pin()
        self.renders[1.3] = b"C"
        code, report = self.run_selftest()
        self.assertEqual((code, report["status"]), (1, "mismatch"))
        self.assertTrue(any("zoom 1.3: sha256" in p for p in report["problems"]))

    def test_other_host_sha_mismatch_is_a_warning(self):
        self.pin()
        self.renders = {None: b"X", 1.3: b"Y"}
        for change in ({"system": "Darwin"}, {"machine": "arm64"}, {"node": "v24.0.0"}):
            self.host = dict(self.HOST, **change)
            code, report = self.run_selftest()
            self.assertEqual((code, report["status"]), (0, "cross_host_sha_mismatch"), change)
            self.assertIn("cross_host_sha_mismatch", report["warnings"][0])

    def test_other_host_with_different_fonts_or_resvg_fails(self):
        self.pin()
        self.renders[None] = b"X"
        self.host = dict(self.HOST, system="Darwin")
        self.info = {"resvg": "2.6.2", "fonts": [{"file": "DejaVuSans.ttf", "sha256": "b" * 64}]}
        self.assertEqual(self.run_selftest()[0], 1)
        self.info = {"resvg": "2.6.0", "fonts": self.FONTS}
        self.assertEqual(self.run_selftest()[0], 1)

    def test_size_mismatch_fails_on_any_host(self):
        self.pin()
        self.sizes[1.3] = (521, 390)
        self.host = dict(self.HOST, system="Darwin")
        code, report = self.run_selftest()
        self.assertEqual(code, 1)
        self.assertTrue(any("expected 520x390" in p for p in report["problems"]))

    def test_nondeterministic_render_fails(self):
        self.pin()
        self.flaky = True
        code, report = self.run_selftest()
        self.assertEqual(code, 1)
        self.assertTrue(any("two renders differ" in p for p in report["problems"]))
        self.assertEqual(self.run_selftest(update=True)[0], 1)  # never pinned from a flaky host

    def test_changed_fixture_fails(self):
        self.pin()
        self.svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300"><g/></svg>')
        code, report = self.run_selftest()
        self.assertEqual(code, 1)
        self.assertTrue(any("svg_sha256" in p for p in report["problems"]))

    def test_unusable(self):
        code, report = self.run_selftest()  # nothing pinned yet
        self.assertEqual((code, report["status"]), (2, "unusable"))
        self.pinned.write_text(json.dumps({"schema": "other"}))
        self.assertEqual(self.run_selftest()[0], 2)
        with mock.patch.object(kit_raster, "raster_info", side_effect=kit_raster.RasterError("node not found")):
            self.assertEqual(self.run_selftest()[0], 2)
        self.assertEqual(kit_raster.selftest(self.root / "missing.svg", self.pinned)[0], 2)


@unittest.skipUnless(HAVE_RENDER, "set KIT_NODE, KIT_RASTER_ROOT and KIT_FONTS_MANIFEST")
class RenderTest(unittest.TestCase):
    def setUp(self):
        self.cache = mock.patch.dict(kit_raster._CACHE, {"fonts": {}, "version": {}})
        self.cache.start()
        self.addCleanup(self.cache.stop)

    def test_selftest_cli(self):
        proc = subprocess.run([sys.executable, "-B", str(KIT / "kit_raster.py"), "--selftest"], capture_output=True,
                              text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertIn(report["status"], ("pass", "cross_host_sha_mismatch"))
        self.assertEqual([(c["zoom"], c["width"], c["height"], c["deterministic"]) for c in report["cases"]],
                         [(None, 400, 300, True), (1.3, 520, 390, True)])

    def test_selftest_cli_detects_a_wrong_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            pinned = json.loads(SELFTEST_JSON.read_text(encoding="utf-8"))
            pinned["host"] = {"system": kit_raster.platform.system(), "machine": kit_raster.platform.machine()}
            pinned["node"] = kit_raster.versions()["node"]
            pinned["cases"][1]["sha256"] = "0" * 64
            path = Path(tmp) / "pinned.json"
            path.write_text(json.dumps(pinned))
            proc = subprocess.run([sys.executable, "-B", str(KIT / "kit_raster.py"), "--selftest", "--pinned",
                                   str(path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1, proc.stdout)
            proc = subprocess.run([sys.executable, "-B", str(KIT / "kit_raster.py"), "--selftest", "--pinned",
                                   str(path)], capture_output=True, text=True,
                                  env=dict(os.environ, KIT_NODE=str(Path(tmp) / "no-node")))
            self.assertEqual(proc.returncode, 2, proc.stdout)

    def test_zoom_size_matches_expected_size(self):
        for (w, h) in list(MEASURED)[:5] + [(401, 299), (333, 777)]:
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
                   f'<rect x="5" y="5" width="{w - 10}" height="{h - 10}" fill="#abc"/></svg>')
            for scale in (1.3, 1.25, 2):
                data = kit_raster.png_from_svg(svg, scale=scale)
                self.assertEqual(kit_raster.png_size(data), kit_raster.expected_size(w, h, scale), (w, h, scale))
            self.assertEqual(kit_raster.png_size(kit_raster.png_from_svg(svg)), (w, h))

    def test_all_four_faces_are_drawn(self):
        svg = SELFTEST_SVG.read_text(encoding="utf-8")
        base = kit_raster.png_from_svg(svg)
        for attr in (' font-weight="bold"', ' font-style="italic"'):
            self.assertNotEqual(kit_raster.png_from_svg(svg.replace(attr, "")), base, attr)

    def _node(self, script, extra=(), svg=None):
        paths = [f["path"] for f in kit_raster.fonts()]
        return subprocess.run([kit_raster.node(), str(script), "--fonts", json.dumps(paths), *extra],
                              input=(svg or SELFTEST_SVG.read_text(encoding="utf-8")).encode("utf-8"),
                              capture_output=True, env=dict(os.environ, KIT_RASTER_ROOT=str(kit_raster.raster_root())))

    def test_rasterize_rejects_bad_zoom(self):
        for extra in (["--zoom", "0"], ["--zoom", "4.5"], ["--zoom", "abc"], ["--zoom", "-1"], ["--zoom"],
                      ["--zoom", "1e1"], ["--zoom", ""]):
            proc = self._node(kit_raster.SCRIPT, extra)
            self.assertEqual(proc.returncode, 2, (extra, proc.stderr))
            self.assertIn(b"--zoom", proc.stderr)
        self.assertEqual(self._node(kit_raster.SCRIPT, ["--zoom", "4"]).returncode, 0)

    def test_default_bytes_equal_the_before_script(self):
        if not BEFORE:
            self.skipTest("set KIT_BEFORE_TREE to the kit copy from before the change")
        old_script = Path(BEFORE) / "raster" / "rasterize.mjs"
        svgs = [SELFTEST_SVG.read_text(encoding="utf-8"),
                '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40"><text x="4" y="28" '
                'font-size="20" font-family="Arial">Ag b7</text></svg>']
        for svg in svgs:
            new, old = self._node(kit_raster.SCRIPT, svg=svg), self._node(old_script, svg=svg)
            self.assertEqual((new.returncode, old.returncode), (0, 0), new.stderr + old.stderr)
            self.assertEqual(new.stdout, old.stdout)
            self.assertEqual(new.stdout, kit_raster.png_from_svg(svg))
        self.assertEqual(self._node(old_script, ["--zoom", "1.3"]).stdout, self._node(old_script).stdout)


if __name__ == "__main__":
    unittest.main()
