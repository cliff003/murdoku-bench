"""The kit's pinned SVG-to-PNG rasterizer: node + @resvg/resvg-js 2.6.2 + sha-checked DejaVu fonts.

vision_bench.py renders every in-episode frame and the preflight's revision-0 frame through
png_from_svg. It replaces Murdoku Lab's png_from_svg, which calls
`node` from the lab checkout with system fonts on (murdoku_lab/visual/raster.py,
rasterize_svg.mjs); a GPU host may have neither node on PATH nor npm packages in the lab tree, and system
fonts would make the bytes depend on the node.

Configuration (environment):
  KIT_NODE            node binary (default: node on PATH; scripts/setup_env.sh installs one
                      and writes it into local.env)
  KIT_RASTER_ROOT     directory whose node_modules holds @resvg/resvg-js (default:
                      vision/raster, after `npm ci` there; scripts/setup_env.sh
                      builds one and writes it into local.env)
  KIT_FONTS_MANIFEST  fonts manifest, schema kit.fonts/1 (default: vision/raster/fonts.json,
                      the DejaVu files in vision/raster/fonts/); "dir" may be absolute or relative to the manifest

png_from_svg refuses to render unless every font file exists with the manifest's sha256 and the
loaded resvg-js is RESVG_VERSION. raster_info() returns the provenance recorded in
vision_preflight.json and every <uid>.vision_audit.json.

Scale (benchmark v2): png_from_svg(svg, scale=s) renders the vector document natively at s times
its size (rasterize.mjs --zoom, resvg fitTo zoom); 0 < s <= 4, sent as canonical_scale(s). With
scale=None (the default) the command and environment are exactly the unscaled ones.
expected_size(w, h, s) is the PNG size resvg 2.6.2 produces for an SVG of w x h at s, and
svg_size(svg) reads the root width/height.

Selftest (pinned fixture raster/selftest.svg, expectations raster/selftest.json):
    python kit_raster.py --selftest [--update] [--pinned FILE] [--svg FILE]
renders the fixture unscaled and at 1.3, twice each, and compares size and sha256 with the pinned
values. Exit 0 pass, 1 mismatch, 2 unusable (no node, wrong resvg, bad fonts or fixture). A sha256
mismatch on another host (system, machine or node version) with the same size, resvg and font
sha256s is reported as cross_host_sha_mismatch and exits 0 with a warning. --update rewrites the
pinned file from this host (after the determinism check).

Standard library only (Python 3.9+).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RESVG_VERSION = "2.6.2"
FONTS_SCHEMA = "kit.fonts/1"
HERE = Path(__file__).resolve().parent
RASTER_DIR = HERE / "raster"
SCRIPT = RASTER_DIR / "rasterize.mjs"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_SCALE = 4
SELFTEST_SCHEMA = "kit.raster-selftest/1"
SELFTEST_SVG = RASTER_DIR / "selftest.svg"
SELFTEST_PINNED = RASTER_DIR / "selftest.json"
SELFTEST_ZOOMS = (None, 1.3)
_CACHE = {"fonts": {}, "version": {}}
_SVG_TAG = re.compile(r"<svg\b[^>]*>", re.S)
_LENGTH = re.compile(r"\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*")


class RasterError(RuntimeError):
    pass


def raster_root() -> Path:
    return Path(os.environ.get("KIT_RASTER_ROOT") or RASTER_DIR).resolve()


def fonts_manifest() -> Path:
    return Path(os.environ.get("KIT_FONTS_MANIFEST") or RASTER_DIR / "fonts.json").resolve()


def node() -> str:
    found = os.environ.get("KIT_NODE") or shutil.which("node")
    if not found or not Path(found).is_file():
        raise RasterError(f"node not found ({found!r}); set KIT_NODE")
    return str(Path(found).resolve())


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fonts():
    """[{"file", "path", "sha256"}] of the manifest, each file checked once per process."""
    manifest = fonts_manifest()
    try:
        stamp = manifest.stat().st_mtime_ns
    except OSError as exc:
        raise RasterError(f"fonts manifest {manifest} is missing (KIT_FONTS_MANIFEST)") from exc
    key = (str(manifest), stamp)
    if key not in _CACHE["fonts"]:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise RasterError(f"fonts manifest {manifest} is not JSON: {exc}") from exc
        if data.get("schema") != FONTS_SCHEMA or not data.get("files"):
            raise RasterError(f"{manifest}: schema {data.get('schema')!r} or no files; expected {FONTS_SCHEMA}")
        base = Path(data["dir"])
        if not base.is_absolute():
            base = manifest.parent / base
        out = []
        for entry in data["files"]:
            path = (base / entry["file"]).resolve()
            if not path.is_file():
                raise RasterError(f"font {path} is missing ({manifest})")
            actual = _sha256(path)
            if actual != entry["sha256"]:
                raise RasterError(f"font {path} has sha256 {actual}, manifest {manifest} pins {entry['sha256']}")
            out.append({"file": entry["file"], "path": str(path), "sha256": actual})
        _CACHE["fonts"][key] = out
    return [dict(entry) for entry in _CACHE["fonts"][key]]


def versions():
    """{"node", "resvg", "root"} as rasterize.mjs reports them; resvg must be RESVG_VERSION."""
    key = (node(), str(raster_root()))
    if key not in _CACHE["version"]:
        try:
            proc = subprocess.run([key[0], str(SCRIPT), "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  timeout=60, env=dict(os.environ, KIT_RASTER_ROOT=key[1]))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RasterError(f"rasterize.mjs --version failed: {exc!r}") from exc
        if proc.returncode:
            raise RasterError(f"rasterize.mjs --version exited {proc.returncode}: "
                              f"{proc.stderr.decode('utf-8', 'replace').strip()[-400:]}")
        info = json.loads(proc.stdout.decode("utf-8"))
        if info.get("resvg") != RESVG_VERSION:
            raise RasterError(f"@resvg/resvg-js {info.get('resvg')} under {key[1]}; the kit pins {RESVG_VERSION}")
        _CACHE["version"][key] = info
    return dict(_CACHE["version"][key])


def canonical_scale(scale) -> str:
    """The --zoom text for a scale: format(s, ".4f") without trailing zeros; 0 < s <= 4 (ValueError)."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"scale must be a number, got {scale!r}")
    value = float(scale)
    if not math.isfinite(value) or not 0 < value <= MAX_SCALE:
        raise ValueError(f"scale must be in (0, {MAX_SCALE}], got {scale!r}")
    text = format(value, ".4f").rstrip("0").rstrip(".")
    if float(text) <= 0:
        raise ValueError(f"scale {scale!r} rounds to 0")
    return text


def expected_size(svg_w, svg_h, scale) -> tuple:
    """(w, h) of the PNG of a svg_w x svg_h document at scale (the canonical value that is sent):
    floor(x * s + 0.5) per side, as measured with resvg-js 2.6.2."""
    s = float(canonical_scale(scale))
    return (int(math.floor(float(svg_w) * s + 0.5)), int(math.floor(float(svg_h) * s + 0.5)))


def svg_size(svg: str) -> tuple:
    """(width, height) from the root <svg> element's width/height attributes (plain or px numbers)."""
    match = _SVG_TAG.search(svg)
    if not match:
        raise ValueError("no <svg> root element")
    out = []
    for name in ("width", "height"):
        found = re.search(r"\s%s\s*=\s*([\"'])(.*?)\1" % name, match.group(0), re.S)
        length = _LENGTH.fullmatch(found.group(2)) if found else None
        if not length:
            raise ValueError(f"root <svg> has no usable {name} attribute ({found.group(2) if found else None!r})")
        value = float(length.group(1))
        out.append(int(value) if value.is_integer() else value)
    return tuple(out)


def png_from_svg(svg: str, *, timeout: float = 60, scale=None) -> bytes:
    """PNG bytes of an SVG document, rendered with the pinned resvg and fonts only.

    scale=None renders at the document size with the unscaled command; a number renders natively
    at that zoom (see canonical_scale)."""
    zoom = None if scale is None else canonical_scale(scale)
    versions()
    paths = [entry["path"] for entry in fonts()]
    cmd = [node(), str(SCRIPT), "--fonts", json.dumps(paths)]
    if zoom is not None:
        cmd += ["--zoom", zoom]
    try:
        proc = subprocess.run(cmd, input=svg.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=timeout, env=dict(os.environ, KIT_RASTER_ROOT=str(raster_root())))
    except subprocess.TimeoutExpired as exc:
        raise RasterError(f"rasterize.mjs timed out after {timeout}s") from exc
    except OSError as exc:
        raise RasterError(f"cannot run node: {exc!r}") from exc
    if proc.returncode or not proc.stdout.startswith(PNG_SIGNATURE):
        raise RasterError(f"rasterize.mjs exited {proc.returncode}: "
                          f"{proc.stderr.decode('utf-8', 'replace').strip()[-500:]}")
    return proc.stdout


def raster_info() -> dict:
    """Provenance of the renderer (raises RasterError when it is not usable)."""
    info = versions()
    return {"node": node(), "node_version": info.get("node"), "resvg": info.get("resvg"),
            "raster_root": str(raster_root()), "script": str(SCRIPT), "script_sha256": _sha256(SCRIPT),
            "fonts_manifest": str(fonts_manifest()),
            "fonts": [{"file": f["file"], "sha256": f["sha256"]} for f in fonts()]}


# ----------------------------------------------------------------------------- selftest

def png_size(data: bytes) -> tuple:
    """(width, height) from a PNG's IHDR."""
    if not data.startswith(PNG_SIGNATURE) or data[12:16] != b"IHDR":
        raise RasterError("not a PNG")
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def host_info() -> dict:
    """What a cross-host comparison keys on: OS, machine and the node version (no host name)."""
    return {"system": platform.system(), "machine": platform.machine(), "node": versions().get("node")}


def _zoom_key(zoom):
    return None if zoom is None else float(canonical_scale(zoom))


def _render_case(svg, zoom):
    first = png_from_svg(svg) if zoom is None else png_from_svg(svg, scale=zoom)
    second = png_from_svg(svg) if zoom is None else png_from_svg(svg, scale=zoom)
    width, height = png_size(first)
    return {"zoom": _zoom_key(zoom), "width": width, "height": height,
            "sha256": hashlib.sha256(first).hexdigest(), "deterministic": first == second}


def selftest(svg_path=SELFTEST_SVG, pinned_path=SELFTEST_PINNED, *, update=False) -> tuple:
    """(exit code, report). Exit 0 pass (or cross-host sha mismatch only), 1 mismatch, 2 unusable."""
    report = {"schema": "kit.raster-selftest-result/1", "status": None, "ok": False, "svg": str(svg_path),
              "pinned": str(pinned_path), "cases": [], "problems": [], "warnings": []}

    def done(code, status):
        report["status"], report["ok"] = status, code == 0
        return code, report

    try:
        svg_bytes = Path(svg_path).read_bytes()
        svg = svg_bytes.decode("utf-8")
        size = svg_size(svg)
        info = raster_info()
        host = host_info()
    except (OSError, UnicodeDecodeError, ValueError, RasterError) as exc:
        report["problems"].append(f"unusable: {exc}")
        return done(2, "unusable")
    fonts_now = info["fonts"]
    report.update(resvg=info["resvg"], fonts=fonts_now, host=host)
    try:
        cases = [_render_case(svg, zoom) for zoom in SELFTEST_ZOOMS]
    except (RasterError, ValueError) as exc:
        report["problems"].append(f"unusable: render failed: {exc}")
        return done(2, "unusable")
    report["cases"] = cases
    for case in cases:
        want = size if case["zoom"] is None else expected_size(size[0], size[1], case["zoom"])
        if (case["width"], case["height"]) != tuple(want):
            report["problems"].append(f"zoom {case['zoom']}: rendered {case['width']}x{case['height']}, "
                                      f"expected {want[0]}x{want[1]}")
        if not case["deterministic"]:
            report["problems"].append(f"zoom {case['zoom']}: two renders differ")
    if report["problems"]:
        return done(1, "mismatch")
    if update:
        pinned = {"schema": SELFTEST_SCHEMA,
                  "comment": "Pinned output of kit_raster.py --selftest for raster/selftest.svg (rewrite with "
                             "--update). A sha256 mismatch on another host with the same size, resvg and font "
                             "sha256s is reported as cross_host_sha_mismatch (information, not a failure).",
                  "svg": Path(svg_path).name, "svg_sha256": hashlib.sha256(svg_bytes).hexdigest(),
                  "svg_size": list(size), "resvg": info["resvg"], "fonts": fonts_now, "node": host["node"],
                  "host": {"system": host["system"], "machine": host["machine"]},
                  "pinned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "cases": [{k: c[k] for k in ("zoom", "width", "height", "sha256")} for c in cases]}
        Path(pinned_path).write_text(json.dumps(pinned, indent=1) + "\n", encoding="utf-8")
        report["warnings"].append(f"pinned file rewritten: {pinned_path}")
        return done(0, "updated")
    try:
        pinned = json.loads(Path(pinned_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report["problems"].append(f"unusable: pinned file {pinned_path}: {exc}")
        return done(2, "unusable")
    if pinned.get("schema") != SELFTEST_SCHEMA or not isinstance(pinned.get("cases"), list):
        report["problems"].append(f"unusable: {pinned_path} is not {SELFTEST_SCHEMA}")
        return done(2, "unusable")
    if pinned.get("svg_sha256") != hashlib.sha256(svg_bytes).hexdigest():
        report["problems"].append(f"{svg_path} sha256 differs from the pinned svg_sha256")
    same_raster = pinned.get("resvg") == info["resvg"] and pinned.get("fonts") == fonts_now
    if pinned.get("resvg") != info["resvg"]:
        report["problems"].append(f"resvg {info['resvg']} != pinned {pinned.get('resvg')}")
    if pinned.get("fonts") != fonts_now:
        report["problems"].append("font sha256s differ from the pinned ones")
    pinned_host = dict(pinned.get("host") or {}, node=pinned.get("node"))
    other_host = pinned_host != host
    by_zoom = {}
    for entry in pinned["cases"]:
        try:
            by_zoom[_zoom_key(entry.get("zoom"))] = entry
        except ValueError:
            report["problems"].append(f"pinned case with an invalid zoom {entry.get('zoom')!r}")
    cross = []
    for case in cases:
        want = by_zoom.get(case["zoom"])
        if want is None:
            report["problems"].append(f"zoom {case['zoom']}: not pinned")
            continue
        size_ok = (case["width"], case["height"]) == (want.get("width"), want.get("height"))
        if not size_ok:
            report["problems"].append(f"zoom {case['zoom']}: size {case['width']}x{case['height']} != pinned "
                                      f"{want.get('width')}x{want.get('height')}")
        if case["sha256"] != want.get("sha256"):
            if size_ok and same_raster and other_host:
                cross.append(case["zoom"])
            else:
                report["problems"].append(f"zoom {case['zoom']}: sha256 {case['sha256']} != pinned {want.get('sha256')}")
    if report["problems"]:
        return done(1, "mismatch")
    if cross:
        report["warnings"].append(f"cross_host_sha_mismatch for zoom {cross}: this host {host} differs from the "
                                  f"pinned host {pinned_host}; sizes, resvg and fonts match, so the bytes differ by "
                                  "platform only (v2 images are fixed by their receipt sha256, not re-rendered)")
        return done(0, "cross_host_sha_mismatch")
    return done(0, "pass")


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="The kit rasterizer's pinned selftest (see the module docstring).")
    parser.add_argument("--selftest", action="store_true", help="render raster/selftest.svg and compare with the pins")
    parser.add_argument("--update", action="store_true", help="rewrite the pinned file from this host")
    parser.add_argument("--pinned", default=str(SELFTEST_PINNED), help="pinned expectations (kit.raster-selftest/1)")
    parser.add_argument("--svg", default=str(SELFTEST_SVG), help="selftest fixture SVG")
    args = parser.parse_args(argv)
    if not args.selftest:
        parser.error("nothing to do: pass --selftest")
    code, report = selftest(args.svg, args.pinned, update=args.update)
    print(json.dumps(report, indent=1))
    for warning in report["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    for problem in report["problems"]:
        print(f"error: {problem}", file=sys.stderr)
    print(f"[kit_raster] selftest {report['status']}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
