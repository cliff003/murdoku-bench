"""casebook_frames.py: frame style, the request it sends and the reply it reads (stdlib; no Murdoku Lab).

The renderer itself (casebook_render.py) needs Murdoku Lab at the art commit; here a stub Python stands in for
it. vision_bench's preflight checks the real renderer on every casebook shard: its revision-0 frame must be
the published image byte for byte.
"""

import base64
import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import casebook_frames  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


class FakePad:
    placed = {"B": 7, "A": 3}
    marks = {"C": {9, 2}}


STUB = textwrap.dedent(
    f"""\
    #!{sys.executable}
    import base64, json, os, sys
    request = json.loads(sys.stdin.read())
    if request["case"] == "fail":
        print("no such case", file=sys.stderr)
        sys.exit(1)
    with open(os.environ["STUB_LOG"], "w") as handle:
        json.dump({{"request": request, "argv": sys.argv[1:], "cwd": os.getcwd(),
                    "path": os.environ.get("PATH", "")}}, handle)
    print(json.dumps({{"png_base64": base64.b64encode({PNG!r}).decode(), "svg_sha256": "x",
                      "svg_style": "casebook", "renderer": {{"style": "casebook"}}, "lab": {{}}}}))
    """
)


class FrameStyleTest(unittest.TestCase):
    def test_default_and_choices(self):
        self.assertEqual(casebook_frames.frame_style({}), "fluent")
        self.assertEqual(casebook_frames.frame_style({"KIT_FRAME_STYLE": "casebook"}), "casebook")
        with self.assertRaises(casebook_frames.CasebookError):
            casebook_frames.frame_style({"KIT_FRAME_STYLE": "art"})

    def test_request_carries_the_rows_theme_and_the_scratchpad(self):
        record = {"murdoku_case": {"id": "c"}, "murdoku_theme": {"theme_id": "t", "visual": {"floor": 1}}}
        request = casebook_frames.request_for(record, FakePad(), revision=3, done=True,
                                              terminal={"cells": {1, 2}}, last_event={"index": 3})
        self.assertEqual(request["theme"], {"theme_id": "t", "visual": {"floor": 1}})
        self.assertEqual(request["placed"], {"A": 3, "B": 7})
        self.assertEqual(request["marks"], {"C": [2, 9]})
        self.assertEqual((request["revision"], request["done"], request["scope"], request["palette"]),
                         (3, True, "board", "day"))
        self.assertEqual(request["terminal"], {"cells": [1, 2]})
        empty = casebook_frames.request_for(record)
        self.assertEqual((empty["placed"], empty["marks"], empty["revision"], empty["last_event"]), ({}, {}, 0, None))


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.python = self.root / "python"
        self.python.write_text(STUB)
        self.python.chmod(self.python.stat().st_mode | stat.S_IEXEC)
        self.log = self.root / "log.json"
        self.lab = self.root / "lab"
        self.lab.mkdir()
        self.environ = dict(os.environ, KIT_CASEBOOK_LAB=str(self.lab), KIT_CASEBOOK_PYTHON=str(self.python),
                            KIT_NODE="/opt/node/bin/node", STUB_LOG=str(self.log))

    def tearDown(self):
        self.tmp.cleanup()

    def test_render_returns_the_png_and_runs_in_the_art_checkout(self):
        record = {"prompt_uid": "x-vision", "murdoku_case": {"id": "x"}, "murdoku_theme": {"theme_id": "t"}}
        png, info = casebook_frames.render(record, FakePad(), revision=2, environ=self.environ)
        self.assertEqual(png, PNG)
        self.assertEqual(info["svg_style"], "casebook")
        logged = json.loads(self.log.read_text())
        self.assertEqual(logged["argv"], ["-I", str(casebook_frames.SCRIPT)])
        self.assertEqual(Path(logged["cwd"]).resolve(), self.lab.resolve())
        self.assertTrue(logged["path"].startswith("/opt/node/bin" + os.pathsep))
        self.assertEqual((logged["request"]["revision"], logged["request"]["placed"]), (2, {"A": 3, "B": 7}))

    def test_failures_are_casebook_errors(self):
        with self.assertRaises(casebook_frames.CasebookError):
            casebook_frames.render({"murdoku_case": "fail", "murdoku_theme": {"t": 1}}, environ=self.environ)
        with self.assertRaises(casebook_frames.CasebookError):
            casebook_frames.render({"murdoku_case": {}, "murdoku_theme": {}}, environ=self.environ)
        with self.assertRaises(casebook_frames.CasebookError):
            casebook_frames.render({"murdoku_case": {}, "murdoku_theme": {"t": 1}}, environ={})

    def test_render_script_names_the_art_commit(self):
        source = (KIT / "casebook_render.py").read_text()
        self.assertIn("EXPECTED_ART_COMMIT", source)
        import lab_commit

        self.assertEqual(len(lab_commit.EXPECTED_ART_COMMIT), 40)
        pins = dict(line.split("=", 1) for line in (KIT.parent / "env" / "pins.env").read_text().splitlines()
                    if "=" in line and not line.startswith("#"))
        self.assertEqual(pins["MURDOKU_LAB_ART_COMMIT"], lab_commit.EXPECTED_ART_COMMIT)


if __name__ == "__main__":
    unittest.main()
