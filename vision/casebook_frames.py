"""Casebook board frames for vision_bench, drawn in a separate process by Murdoku Lab's art commit.

frame_style() is the style of a shard's in-episode frames: KIT_FRAME_STYLE (fluent or casebook, default
fluent), set by scripts/plan_runs.py --frame-style. A casebook frame is drawn by vision/casebook_render.py
running in the Python of a second Murdoku Lab checkout at the art commit, because the episode harness
imports the generator commit, which has no casebook style. scripts/setup_env.sh builds that checkout and
writes into local.env:

  KIT_CASEBOOK_LAB      the checkout at EXPECTED_ART_COMMIT (lab_commit.py), with node_modules/@resvg/resvg-js
  KIT_CASEBOOK_PYTHON   its Python (default: KIT_CASEBOOK_LAB/.venv/bin/python)
  KIT_NODE              the Node.js binary; its directory goes first on the renderer's PATH

render(record, pad, ...) sends the row's own case and theme (the theme exactly as the row holds it, with the
setting pack's casebook fields) and the scratchpad's placements and marks, and returns (png bytes, info).
Each call is one process of a few seconds; a screenshot episode asks for few frames.

Standard library only (Python 3.9+).
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "casebook_render.py"
STYLES = ("fluent", "casebook")
STYLE_ENV = "KIT_FRAME_STYLE"
TIMEOUT_SECONDS = 120


class CasebookError(RuntimeError):
    pass


def frame_style(environ=None) -> str:
    """The frame style of this process: KIT_FRAME_STYLE, default fluent."""
    environ = os.environ if environ is None else environ
    style = environ.get(STYLE_ENV) or "fluent"
    if style not in STYLES:
        raise CasebookError(f"{STYLE_ENV}={style!r}: use one of {', '.join(STYLES)}")
    return style


def settings(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    lab = environ.get("KIT_CASEBOOK_LAB")
    if not lab:
        raise CasebookError("casebook frames need KIT_CASEBOOK_LAB (a Murdoku Lab checkout at the art commit); "
                            "run scripts/setup_env.sh")
    python = environ.get("KIT_CASEBOOK_PYTHON") or str(Path(lab) / ".venv" / "bin" / "python")
    return {"lab": lab, "python": python, "node": environ.get("KIT_NODE", "")}


def state_of(pad) -> tuple:
    """(placed, marks) of a generator-commit Scratchpad, as JSON values."""
    if pad is None:
        return {}, {}
    placed = {str(person): int(cell) for person, cell in sorted(pad.placed.items())}
    marks = {str(person): sorted(int(cell) for cell in cells) for person, cells in sorted(pad.marks.items())}
    return placed, marks


def _jsonable(value):
    return json.loads(json.dumps(value, default=lambda item: sorted(item) if isinstance(item, set) else str(item)))


def request_for(record, pad=None, *, revision=0, done=False, terminal=None, last_event=None, scope="board"):
    placed, marks = state_of(pad)
    return {"case": record["murdoku_case"], "theme": record["murdoku_theme"], "placed": placed, "marks": marks,
            "revision": int(revision), "done": bool(done), "terminal": _jsonable(terminal),
            "last_event": _jsonable(last_event), "scope": scope, "palette": "day"}


def render(record, pad=None, *, revision=0, done=False, terminal=None, last_event=None, scope="board",
           environ=None):
    """(PNG bytes, info) of one casebook board frame; CasebookError when the renderer fails."""
    config = settings(environ)
    if not record.get("murdoku_theme"):
        raise CasebookError(f"{record.get('prompt_uid')}: a casebook frame needs the row's murdoku_theme")
    payload = request_for(record, pad, revision=revision, done=done, terminal=terminal, last_event=last_event,
                          scope=scope)
    env = dict(os.environ if environ is None else environ)
    if config["node"]:
        env["PATH"] = str(Path(config["node"]).parent) + os.pathsep + env.get("PATH", "")
    start = time.monotonic()
    try:
        process = subprocess.run([config["python"], "-I", str(SCRIPT)], input=json.dumps(payload).encode(),
                                 capture_output=True, cwd=config["lab"], env=env, timeout=TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CasebookError(f"casebook renderer did not run: {exc!r}"[:500]) from exc
    if process.returncode != 0:
        raise CasebookError("casebook renderer failed: " + process.stderr.decode(errors="replace").strip()[-800:])
    try:
        reply = json.loads(process.stdout.decode())
        png = base64.b64decode(reply.pop("png_base64"))
    except (ValueError, KeyError) as exc:
        raise CasebookError(f"casebook renderer returned no frame: {exc!r}") from exc
    reply["seconds"] = round(time.monotonic() - start, 3)
    return png, reply
