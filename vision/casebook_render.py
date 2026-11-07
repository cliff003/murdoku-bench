#!/usr/bin/env python3
"""Draw one casebook board frame with Murdoku Lab's art commit (run in that checkout's Python, not the kit's).

The episode harness imports Murdoku Lab at the generator commit (EXPECTED_LAB_COMMIT in lab_commit.py), whose
renderer has no casebook style; one process cannot import two versions of murdoku_lab. So vision_bench
(through casebook_frames.py) runs this script with the Python of a second checkout at the art commit
(EXPECTED_ART_COMMIT, the commit that drew the published casebook images) for every casebook frame.

Reads one JSON request on stdin:
    {"case": <murdoku_case>, "theme": <murdoku_theme as the row holds it>, "placed": {person: cell index},
     "marks": {person: [cell index, ...]}, "revision": int, "done": bool, "terminal": dict or null,
     "last_event": dict or null, "scope": "board", "palette": "day"}
and writes one JSON line on stdout:
    {"png_base64": ..., "svg_sha256": ..., "svg_style": ..., "renderer": renderer_info("casebook"), "lab": {...}}

The drawing is the published images' recipe (Murdoku Bench's render_images.py):
board_svg(public_observation(Scratchpad(case, theme, placed, marks), revision=..., ...), style="casebook",
theme=palette) rasterized by murdoku_lab.visual.raster.png_for_style, which uses the fonts bundled with the
Lab, so a frame renders to the same bytes on every machine. With no placements and revision 0 it is exactly the
published image. The theme is the row's own JSON: the generator commit drops the setting pack's casebook fields
(setting_id, visual) when it reads a theme, so a theme that went through the harness would draw differently.

Exit 0 with the line on stdout; 1 with a message on stderr.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab_commit import EXPECTED_ART_COMMIT, assert_lab_commit  # noqa: E402

STYLE = re.compile(r'data-style="([^"]*)"')


def render(request):
    from murdoku_lab.core.instance import Case
    from murdoku_lab.core.theme import Theme
    from murdoku_lab.environment.state import Scratchpad
    from murdoku_lab.visual.art import board_svg
    from murdoku_lab.visual.projection import public_observation
    from murdoku_lab.visual.raster import png_for_style, renderer_info

    if request.get("scope", "board") != "board":
        raise ValueError(f"casebook frames are board frames, not scope {request.get('scope')!r}")
    case = Case.from_json(request["case"])
    theme = Theme.from_json(request["theme"])
    theme.validate(case)
    placed = {str(person): int(cell) for person, cell in (request.get("placed") or {}).items()}
    marks = {str(person): {int(cell) for cell in cells} for person, cells in (request.get("marks") or {}).items()}
    pad = Scratchpad(case, theme, placed=placed, marks=marks)
    observation = public_observation(pad, revision=int(request.get("revision", 0)),
                                     done=bool(request.get("done", False)), terminal=request.get("terminal"),
                                     last_event=request.get("last_event"))
    svg = board_svg(observation, style="casebook", theme=request.get("palette", "day"))
    png = png_for_style(svg, "casebook")
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("the casebook rasterizer returned no PNG")
    match = STYLE.search(svg)
    return {"png_base64": base64.b64encode(png).decode("ascii"),
            "svg_sha256": hashlib.sha256(svg.encode("utf-8")).hexdigest(),
            "svg_style": match.group(1) if match else None,
            "renderer": renderer_info("casebook")}


def main():
    try:
        lab = assert_lab_commit("casebook_render", expected=EXPECTED_ART_COMMIT)
        reply = render(json.loads(sys.stdin.read()))
        reply["lab"] = lab
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:  # reported to the caller, which records it as a failed frame
        print(f"casebook_render: {exc!r}", file=sys.stderr)
        return 1
    sys.stdout.write(json.dumps(reply) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
