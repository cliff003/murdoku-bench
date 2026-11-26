"""Image tokens a picture costs the served model, and the small PNG helpers the vision modules share.

expected_tokens(sizes) -> ({(w, h): tokens}, source) is the source of truth for the token checks
(vision_bench.py preflight and frame audit, perception_probe.py canary, vision_report.py #3/#4/#6):

- source "processor" (the default, and the only one vision_report.py check accepts without
  --allow-formula-tokens): the model's own Hugging Face image processor, run in the vLLM
  environment (KIT_VLLM_PYTHON, exported by run_shard.sh; transformers 5.17 in env/vllm.txt) for MODEL at
  REVISION (also exported by run_shard.sh), with the --mm-processor-kwargs of VLLM_ARGS, the settings the
  server was started with. One subprocess covers all sizes: it loads AutoImageProcessor, feeds one blank
  w x h RGB image per size and reads the count the processor returns:
  * Qwen-VL family: image_grid_thw. Tokens = prod(image_grid_thw) / merge_size**2 + BOUNDARY_TOKENS, where the
    2 boundary tokens are <|vision_start|> and <|vision_end|> (Qwen chat_template.jinja:18). Example (plan
    section 4 A): 880 x 1357 is resized to 896 x 1344, 28 x 42 merged patches = 1176, + 2 = 1178.
  * Gemma 4: num_soft_tokens_per_image. Tokens = that number + BOUNDARY_TOKENS (begin and end of image). The
    image is scaled to fill the budget max_soft_tokens and rounded down to multiples of 48 pixels, so the
    number is at most the budget. Example: 880 x 1357 at budget 1120 becomes 1248 x 1968, 26 x 41 = 1066, + 2 = 1068.
  Any other processor is an error.
- source "formula": only when KIT_IMAGE_TOKENS_SOURCE=formula (local tests against the mock
  server, which counts with the same formula). formula_tokens re-implements Qwen's smart_resize
  (patch 16, merge 2, 65,536..16,777,216 pixels, Python round = banker's rounding: 880/32 = 27.5
  rounds to 28). It is reported next to the processor value for diagnosis, never trusted in a real run.
- source "measured" (benchmark v2 opt-in, only through KIT_IMAGE_TOKENS_TABLE): the table that the
  MPP-1 preflight (onboard.run_live) measured on the served model, the file
  image_tokens_by_size.json ("kit.image-tokens-by-size/1", key "tokens": [[w, h, n], ...] or
  "by_size": {"WxH": n}). A size missing from the table is an error. Unset: nothing changes.

- source "claude" (only through KIT_IMAGE_TOKENS_SOURCE=claude, for SERVE_MODE=api runs): Claude Opus 5.5's own
  rule, ceil(w/28) * ceil(h/28) visual tokens plus 3 for the image block, as count_tokens reports it. An image
  the API would shrink (long edge over 2576 px, or over 4784 visual tokens) is an error, because the rule
  would no longer hold and the model would not see the frame at its published size.

Standard library only (Python 3.9+); the processor helper below runs inside the vLLM Python.

Helper (what expected_tokens runs; sizes as a JSON list of [w, h] in argv):
    $KIT_VLLM_PYTHON -I -B image_tokens.py --processor MODEL [--revision REV] [--mm-kwargs JSON] '[[880, 1357]]'
"""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
BOUNDARY_TOKENS = 2  # around every image's tokens: <|vision_start|> and <|vision_end|> (Qwen), begin and end of image (Gemma 4)
SOURCE_ENV = "KIT_IMAGE_TOKENS_SOURCE"
TABLE_ENV = "KIT_IMAGE_TOKENS_TABLE"
TABLE_SCHEMA = "kit.image-tokens-by-size/1"
PYTHON_ENV = "KIT_VLLM_PYTHON"
VLLM_ARGS_ENV = "VLLM_ARGS"
MM_KWARGS_FLAG = "--mm-processor-kwargs"
HELPER_TIMEOUT = 900
# Qwen3.5 / Qwen3.8 preprocessor_config.json (pinned revisions): patch_size 16, merge_size 2,
# size.shortest_edge 65536 and size.longest_edge 16777216 (pixels).
QWEN_VISION = {"patch_size": 16, "merge_size": 2, "min_pixels": 65536, "max_pixels": 16777216}
CLAUDE_PATCH = 28
CLAUDE_IMAGE_BLOCK_TOKENS = 3  # what count_tokens adds per image beyond the visual tokens
CLAUDE_MAX_EDGE = 2576
CLAUDE_MAX_VISUAL_TOKENS = 4784
# Provenance of the last processor run (model, revision, processor class, transformers version).
LAST_INFO = {}


class ImageTokenError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- PNG helpers

def png_size(data: bytes):
    """(width, height) from a PNG's IHDR chunk."""
    if not isinstance(data, (bytes, bytearray)) or data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ImageTokenError("not a PNG (bad signature or no IHDR)")
    width, height = struct.unpack(">II", data[16:24])
    if not width or not height:
        raise ImageTokenError("PNG with zero width or height")
    return int(width), int(height)


def data_url_bytes(url: str) -> bytes:
    """The bytes of a base64 data:image/... URL."""
    head, sep, payload = str(url).partition(",")
    if not sep or not head.startswith("data:image/") or not head.endswith(";base64"):
        raise ImageTokenError(f"not a base64 image data URL: {str(url)[:60]!r}")
    try:
        return base64.b64decode(payload, validate=True)
    except ValueError as exc:
        raise ImageTokenError(f"bad base64 in image data URL: {exc}") from exc


# ----------------------------------------------------------------------------- token counts

def smart_resize(width, height, config=QWEN_VISION):
    """(resized width, resized height) as Qwen's smart_resize computes them."""
    factor = config["patch_size"] * config["merge_size"]
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > config["max_pixels"]:
        beta = math.sqrt((height * width) / config["max_pixels"])
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < config["min_pixels"]:
        beta = math.sqrt(config["min_pixels"] / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return w_bar, h_bar


def formula_tokens(width, height, config=QWEN_VISION) -> int:
    """Image tokens by the hand-written formula, boundary tokens included (diagnosis and tests only)."""
    w_bar, h_bar = smart_resize(int(width), int(height), config)
    factor = config["patch_size"] * config["merge_size"]
    return (h_bar // factor) * (w_bar // factor) + BOUNDARY_TOKENS


def claude_tokens(width, height) -> int:
    """Tokens of one image for Claude Opus 5.5 (module notes); an image the API would shrink is an error."""
    width, height = int(width), int(height)
    visual = math.ceil(width / CLAUDE_PATCH) * math.ceil(height / CLAUDE_PATCH)
    if max(width, height) > CLAUDE_MAX_EDGE or visual > CLAUDE_MAX_VISUAL_TOKENS:
        raise ImageTokenError(f"{width}x{height}: the API would shrink this image ({visual} visual tokens)")
    return visual + CLAUDE_IMAGE_BLOCK_TOKENS


def _sizes(sizes):
    out = sorted({(int(s[0]), int(s[1])) for s in sizes})
    if any(w <= 0 or h <= 0 for w, h in out):
        raise ImageTokenError(f"bad image size in {out}")
    return out


def source() -> str:
    if os.environ.get(TABLE_ENV):
        value = os.environ.get(SOURCE_ENV)
        if value and value != "measured":
            raise ImageTokenError(f"{TABLE_ENV} is set, so the source is measured; {SOURCE_ENV}={value!r} conflicts")
        return "measured"
    value = os.environ.get(SOURCE_ENV) or "processor"
    if value == "measured":
        raise ImageTokenError(f"{SOURCE_ENV}=measured needs {TABLE_ENV} (the measured image_tokens_by_size.json)")
    if value not in ("processor", "formula", "claude"):
        raise ImageTokenError(f"{SOURCE_ENV}={value!r}: use processor (default), formula (tests) or claude (API runs)")
    return value


def mm_processor_kwargs(vllm_args=None) -> dict:
    """The --mm-processor-kwargs of the serve flags (VLLM_ARGS, split on whitespace as run_shard.sh does); {} without."""
    parts = (os.environ.get(VLLM_ARGS_ENV, "") if vllm_args is None else vllm_args).split()
    value = None
    for index, part in enumerate(parts):
        if part == MM_KWARGS_FLAG:
            if index + 1 == len(parts):
                raise ImageTokenError(f"{MM_KWARGS_FLAG} has no value in {VLLM_ARGS_ENV}")
            value = parts[index + 1]
        elif part.startswith(MM_KWARGS_FLAG + "="):
            value = part.split("=", 1)[1]
    if value is None:
        return {}
    try:
        kwargs = json.loads(value)
    except ValueError as exc:
        raise ImageTokenError(f"{MM_KWARGS_FLAG} is not JSON: {value!r}") from exc
    if not isinstance(kwargs, dict):
        raise ImageTokenError(f"{MM_KWARGS_FLAG} is not a JSON object: {value!r}")
    return kwargs


def expected_tokens(sizes, *, model=None, revision=None, python=None):
    """({(w, h): tokens incl. the 2 boundary tokens}, "processor" | "formula") for every size."""
    sizes = _sizes(sizes)
    if source() == "formula":
        return {size: formula_tokens(*size) for size in sizes}, "formula"
    if source() == "claude":
        return {size: claude_tokens(*size) for size in sizes}, "claude"
    if source() == "measured":
        table = measured_table(os.environ[TABLE_ENV])
        missing = [size for size in sizes if size not in table]
        if missing:
            raise ImageTokenError(f"{TABLE_ENV} {os.environ[TABLE_ENV]} has no measured tokens for sizes {missing}")
        return {size: table[size] for size in sizes}, "measured"
    if not sizes:
        return {}, "processor"
    model = model or os.environ.get("MODEL")
    revision = revision if revision is not None else (os.environ.get("REVISION") or None)
    python = python or os.environ.get(PYTHON_ENV)
    if not model:
        raise ImageTokenError("no model for the processor (set MODEL, as run_shard.sh does)")
    if not python:
        raise ImageTokenError(f"no Python with transformers: set {PYTHON_ENV} (run_shard.sh sets it to the vLLM env)")
    # -I: the vLLM environment's own packages only (no PYTHONPATH, user site or kit directory);
    # -B: no bytecode written anywhere (-I ignores PYTHONDONTWRITEBYTECODE).
    cmd = [python, "-I", "-B", str(HERE), "--processor", model]
    if revision:
        cmd += ["--revision", revision]
    kwargs = mm_processor_kwargs()
    if kwargs:  # the prediction must use the settings the server runs with
        cmd += ["--mm-kwargs", json.dumps(kwargs, sort_keys=True)]
    cmd.append(json.dumps([list(size) for size in sizes]))
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=HELPER_TIMEOUT,
                              cwd=str(HERE.parent))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ImageTokenError(f"processor helper failed to run: {exc!r}"[:500]) from exc
    if proc.returncode:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise ImageTokenError(f"processor helper exited {proc.returncode}: {' | '.join(tail)}"[:800])
    try:
        reply = json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])
        table = {(int(w), int(h)): int(n) for w, h, n in reply["tokens"]}
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ImageTokenError(f"processor helper printed no token table: {exc!r}") from exc
    missing = [size for size in sizes if size not in table]
    if missing:
        raise ImageTokenError(f"processor helper skipped sizes {missing}")
    LAST_INFO.clear()
    LAST_INFO.update({k: reply.get(k) for k in ("model", "revision", "processor_class", "transformers",
                                                  "merge_size", "grids", "mm_processor_kwargs")})
    return {size: table[size] for size in sizes}, "processor"


def measured_table(path) -> dict:
    """{(w, h): tokens} of a measured image_tokens_by_size.json (KIT_IMAGE_TOKENS_TABLE)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ImageTokenError(f"cannot read the measured table {path}: {exc!r}"[:500]) from exc
    if not isinstance(data, dict) or data.get("schema") != TABLE_SCHEMA or data.get("source") != "measured":
        raise ImageTokenError(f"{path} is not a measured {TABLE_SCHEMA} table")
    table = {}
    try:
        for w, h, n in data.get("tokens") or []:
            table[(int(w), int(h))] = int(n)
        for key, n in (data.get("by_size") or {}).items():
            w, h = str(key).lower().split("x")
            size = (int(w), int(h))
            if size in table and table[size] != int(n):
                raise ImageTokenError(f"{path}: tokens and by_size disagree for {key}")
            table[size] = int(n)
    except (TypeError, ValueError) as exc:
        raise ImageTokenError(f"{path}: bad table entry: {exc!r}"[:500]) from exc
    if not table:
        raise ImageTokenError(f"{path}: empty table")
    return table


# ----------------------------------------------------------------------------- helper (vLLM Python)

def _grid_of(batch):
    grid = batch["image_grid_thw"]
    grid = grid.tolist() if hasattr(grid, "tolist") else grid
    if len(grid) != 1 or len(grid[0]) != 3:
        raise ValueError(f"unexpected image_grid_thw {grid!r}")
    return [int(x) for x in grid[0]]


def _soft_tokens_of(batch):
    counts = batch["num_soft_tokens_per_image"]
    counts = counts.tolist() if hasattr(counts, "tolist") else list(counts)
    if len(counts) != 1:
        raise ValueError(f"unexpected num_soft_tokens_per_image {counts!r}")
    return int(counts[0])


def processor_helper(model, revision, sizes, kwargs=None):
    """Run inside the vLLM environment: the processor's token count for each [w, h], with the server's kwargs."""
    import numpy as np
    import transformers
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(model, revision=revision)
    merge = int(getattr(processor, "merge_size", 0) or 0)
    kwargs = kwargs or {}
    rows, grids = [], {}
    for width, height in sizes:
        image = np.zeros((height, width, 3), dtype=np.uint8)
        try:
            batch = processor(images=[image], return_tensors="pt", **kwargs)
        except (ImportError, ValueError, TypeError):  # processors that do not return torch tensors
            batch = processor(images=[image], return_tensors="np", **kwargs)
        if "num_soft_tokens_per_image" in batch:  # Gemma 4
            soft = _soft_tokens_of(batch)
            rows.append([width, height, soft + BOUNDARY_TOKENS])
            grids[f"{width}x{height}"] = [soft]
            continue
        if merge <= 0:
            raise SystemExit(f"{type(processor).__name__} has no merge_size and returned no num_soft_tokens_per_image: "
                             "neither a Qwen-VL nor a Gemma 4 image processor")
        if "image_grid_thw" not in batch:
            raise SystemExit(f"{type(processor).__name__} returned no image_grid_thw")
        grid = _grid_of(batch)
        patches = grid[0] * grid[1] * grid[2]
        if patches % (merge * merge):
            raise SystemExit(f"{width}x{height}: grid {grid} is not a multiple of merge_size**2")
        rows.append([width, height, patches // (merge * merge) + BOUNDARY_TOKENS])
        grids[f"{width}x{height}"] = grid
    return {"model": model, "revision": revision, "processor_class": type(processor).__name__,
            "transformers": transformers.__version__, "merge_size": merge or None, "grids": grids,
            "mm_processor_kwargs": kwargs or None, "tokens": rows}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 3 or argv[0] != "--processor":
        print(__doc__, file=sys.stderr)
        return 2
    model, rest = argv[1], argv[2:]
    revision = None
    if rest[0] == "--revision":
        revision, rest = rest[1], rest[2:]
    kwargs = None
    if rest[0] == "--mm-kwargs":
        kwargs, rest = json.loads(rest[1]), rest[2:]
    sizes = _sizes(json.loads(rest[0]))
    print(json.dumps(processor_helper(model, revision, sizes, kwargs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
