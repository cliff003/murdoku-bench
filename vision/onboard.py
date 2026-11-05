#!/usr/bin/env python3
"""Onboarding gates G1-G6 of the screenshot benchmark v2 (msb-v2) under the MPP-1 protocol.

Three parts (docs/vision.md; the MPP-1 layer is mpp1.py):

- run_live(args, record, config, *, transform, ...): the live transport (G2) and counting (G3)
  checks that the MPP-1 bench runs once per process as its preflight, before any episode, through
  the same urllib.request.urlopen chain an episode uses (mpp1 -> request filter -> vision_bench
  logger -> server; with no episode active every layer passes the request through). From the
  shard's first row it builds four message structures, each passed through `transform` (the
  MPP-1 history rewrite):
      S1  system + user (text, and the board image for screenshot rows)
      S2  S1 + assistant (a native murdoku board call) + its tool result
      S3  S2 + assistant (content only) + the harness's "Tool result: {no native call}" user message
      S4  S3 + assistant (a text fallback literal with its synthetic call) + its tool result
  and sends each to /tokenize twice and to /chat/completions once (max_tokens 1, thinking on, the
  protocol config's sampling, the run's seed). G2 passes when every request returns 200; G3 when
  both counts agree and equal the chat's usage.prompt_tokens. For screenshot rows it then measures
  the image tokens of every image size of the shard's rows plus KIT_ONBOARD_EXTRA_SIZES (JSON
  [[w, h], ...], synthetic white PNGs, the 1x sizes): count(S1 with that image) - count(S1
  without images), twice, after removing the edge whitespace of the image-carrying message
  (vision_bench._trim_image_messages); both measurements must agree. The configured expectation
  of the model (protocol config, models["<model>@<revision>"].image_expect, also looked up under
  sampling.models) decides whether the serve settings took effect: {"kind": "qwen_formula"}
  (measured == image_tokens.formula_tokens), {"kind": "fixed", "tokens": N} (every size N),
  {"kind": "min_tokens", "tokens": N[, "max_tokens": M]} (every size at least N, at most M; for a
  token-budget processor such as Gemma 4, where N = default budget + 1 catches a budget setting that
  did not take effect), or absent (measured only). A mismatch fails G3. Saturation: a size whose tokens per megapixel are
  more than 3% below the model's own tokens per megapixel at its 1x counterpart is flagged
  "saturated" (recorded; not for fixed-token processors, which report effective_scale instead).
  Writes <shard>/attempts/image_tokens_by_size.json (kit.image-tokens-by-size/1) and a copy into
  KIT_ONBOARD_EXPORT when set. Returns (report "kit.onboard-live/1", {(w, h): tokens}).
- snapshot_info(model, revision, hf_home=None): chat template sha, processor class, pixel limits
  and generation config read from the local Hugging Face cache snapshot (no download).
- python onboard.py check <MPP-1 shard dirs...> --config ... --out DIR: the offline G1-G6
  evaluation of finished shards (standard library only; never imports Murdoku Lab). It reuses
  vision_report.py checks #1, #2, #5 and #7 (and #4 for the D1 probe shards of --probe), replaces
  #3 by the MPP-1 measured preflight above, records #6 as N/A (static frames) and #8 as report
  only. Writes DIR/onboard_report.json (kit.onboard/1), DIR/onboard_report.md and
  DIR/throughput_baseline.json. Exit 0 when harness_valid, 1 when a gate failed, 2 on unusable input.

Gates (per run; harness_valid = G1 and ... and G6):
  G1 static card    protocol_card.json in every shard, every field present, revision 40 hex,
                    adapter declared, sampling equal to the config, template and serve shas set,
                    one card (minus server_shared) and one comparability key per run.
  G2 transport      mpp1_preflight.json: S1-S4 returned 200 on both endpoints, thinking on.
  G3 counting       preflight repeat-equal and /tokenize == prompt_tokens; an image-token value
                    for every image size of the rows; settings effective; per-turn counts
                    (vision_report #5 for screenshot shards, the MPP-1 sidecar for text shards).
  G4 receipt        first image of every episode == the render receipt; row image_assets ==
                    receipt; lab commit pinned; rasterizer and font shas == receipt.
  G5 grader         --gold and --parser-selftest report ok: true.
  G6 smoke          vision_report #1 (no failures, nothing missing, job finished), no HTTP 400
                    in the logs, every per-episode file present, #2 and #7 pass, no frames.
Recorded, never gated: call kinds per turn, call_in_reasoning, empty content with reasoning,
truncation, think-split kinds, observed thinking mode, unknown tools, terminations (episode
timeouts as wall_cap), submits, solves, throughput, and the pause-audit triggers of the config.

Standard library only (Python 3.9+).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import urllib.error
import urllib.request
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import image_tokens  # noqa: E402  (standard library)
import png_util  # noqa: E402  (standard library)

LIVE_SCHEMA = "kit.onboard-live/1"
TABLE_SCHEMA = "kit.image-tokens-by-size/1"
REPORT_SCHEMA = "kit.onboard/1"
THROUGHPUT_SCHEMA = "kit.onboard-throughput/1"
SNAPSHOT_SCHEMA = "kit.model-snapshot/1"
TABLE_FILE = "image_tokens_by_size.json"
PREFLIGHT_FILE = "mpp1_preflight.json"
CARD_FILE = "protocol_card.json"
EXTRA_SIZES_ENV = "KIT_ONBOARD_EXTRA_SIZES"
EXPORT_ENV = "KIT_ONBOARD_EXPORT"
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
NEUTRAL_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "min_p": 0, "presence_penalty": 0,
                    "repetition_penalty": 1, "source": "neutral default"}
SATURATION_DROP = 0.03  # tokens/MP more than 3% below the model's own 1x value -> saturated
D1_TRUNCATION_LIMIT = 0.25
D1_BASE_TOKENS = 32768
D1_LONG_TOKENS = 81920
THROUGHPUT_RERUN_FRACTION = 0.5
EXPECTED_LAB_PREFIX = "52f85f1"
GATES = ("G1", "G2", "G3", "G4", "G5", "G6")
GATE_NAMES = OrderedDict([
    ("G1", "static protocol card"), ("G2", "transport (S1-S4, thinking on)"),
    ("G3", "token counting and image tokens"), ("G4", "image and lab receipt"),
    ("G5", "grader and parser self-tests"), ("G6", "smoke episodes complete")])
# Every field of the protocol card.
CARD_FIELDS = (
    "model", "revision", "served_by", "vllm_version", "served_args_sha256", "chat_template_sha256",
    "reasoning_parser", "tool_parser", "adapter", "dropped_fields", "length_oracle", "ref_tokenizer_sha",
    "thinking_mode_declared", "thinking_mode_observed", "history_reasoning_exception", "processor_class",
    "pixel_limits", "mm_processor_kwargs", "sampling", "effort", "gpu_class", "tp", "max_concurrency",
    "server_shared", "cpu_pinning", "protocol", "bench_version", "prompt_version", "config_sha256",
    "budgets", "frames", "render_scale", "dataset_sha256", "receipt_sha256", "seed", "comparability_key",
    "card_sha256")
RECEIPT_CONTENT_SCHEMA = "msb.receipt-content/1"
CARD_NONNULL = ("chat_template_sha256", "served_args_sha256", "comparability_key", "config_sha256")
CARD_NONNULL_VISION = ("processor_class", "pixel_limits", "receipt_sha256")
CARD_PER_SHARD = ("server_shared", "card_sha256")  # may differ between the shards of one run
NO_CALL_TEXT = {"error": "No native tool call provided",
                "hint": "Use the provided function tools with their required arguments."}  # tools.py:269-271
STATIC_BOARD_TEXT = ("Board image unchanged; it does not show placements or marks.\n"
                     "Placed: nobody yet\nMarks: none")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
MAX_LISTED = 30


class OnboardError(Exception):
    """Unusable input for check (exit 2)."""


# ----------------------------------------------------------------------------- small helpers

def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    return _sha_bytes(Path(path).read_bytes())


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def _size_key(size):
    return f"{int(size[0])}x{int(size[1])}"


def _parse_size_key(key):
    w, h = str(key).lower().split("x")
    return int(w), int(h)


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _rate(k, n):
    return round(k / n, 4) if n else None


def _quantile(values, q):
    """Linear interpolation between order statistics (numpy's default); None for no values."""
    values = sorted(v for v in values if _is_number(v))
    if not values:
        return None
    pos = (len(values) - 1) * q
    low = math.floor(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)


def _query_of(row):
    return row["query"] if isinstance(row, dict) and isinstance(row.get("query"), dict) else row


def sampling_for(config, model, revision):
    """The six sampling values (+ source) of model@revision in the protocol config, else its default
    (the contract of mpp1.sampling_for, re-implemented so that this module needs no mpp1)."""
    sampling = (config or {}).get("sampling") or {}
    entry = (sampling.get("models") or {}).get(f"{model}@{revision}")
    if not isinstance(entry, dict):
        entry = sampling.get("default") or NEUTRAL_SAMPLING
    out = {key: entry.get(key) for key in SAMPLING_KEYS}
    out["source"] = entry.get("source")
    return out


def image_expectation(config, model, revision):
    """The configured image-token expectation of model@revision, or None (measured only)."""
    key = f"{model}@{revision}"
    for table in ((config or {}).get("models") or {}, ((config or {}).get("sampling") or {}).get("models") or {}):
        entry = table.get(key)
        if isinstance(entry, dict) and isinstance(entry.get("image_expect"), dict):
            return entry["image_expect"]
    return None


def _image_parts(messages):
    return [part for message in messages if isinstance(message.get("content"), list)
            for part in message["content"] if isinstance(part, dict) and part.get("type") == "image_url"]


def _strip_images(messages):
    stripped = copy.deepcopy(messages)
    for message in stripped:
        if isinstance(message.get("content"), list):
            message["content"] = [part for part in message["content"] if part.get("type") != "image_url"]
    return stripped


def _with_image(messages, url):
    """A copy whose first image part shows `url` (the row's own image replaced)."""
    out = copy.deepcopy(messages)
    for message in out:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == "image_url":
                    part["image_url"] = {"url": url}
                    return out
    raise ValueError("the first row has no image part")


def white_png(width, height):
    """A white RGB PNG of the given size (synthetic 1x images)."""
    return png_util.encode(int(width), int(height), 8, 2, b"\xff" * (int(width) * int(height) * 3))


def _data_url(data):
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def expected_size(width, height, scale):
    """kit_raster.expected_size: floor(x * s + 0.5) per side (re-stated here; no rasterizer import)."""
    return int(math.floor(width * scale + 0.5)), int(math.floor(height * scale + 0.5))


def _post(url, payload, timeout):
    """(status, JSON body, error) of one POST through the current urllib.request.urlopen chain."""
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.getcode(), json.load(reply), None
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read()[:300].decode("utf-8", "replace")
        except Exception:
            detail = ""
        return exc.code, None, f"HTTP {exc.code}: {detail}"
    except Exception as exc:  # unreachable server, timeout, bad JSON
        return None, None, repr(exc)[:500]


def _lab_model_inputs(record, asset_root):
    """murdoku_lab's model_inputs (imported lazily: only screenshot rows with file images need it)."""
    from murdoku_lab.evaluation import tools as base  # noqa: WPS433 (lazy on purpose)

    return base.model_inputs(record, asset_root=asset_root)


def _vision_trim(messages):
    """vision_bench._trim_image_messages (imported lazily; the MPP-1 vision bench has loaded it)."""
    module = sys.modules.get("vision_bench")
    if module is None:
        import vision_bench as module  # noqa: WPS433
    return module._trim_image_messages(messages)


def _lab_info():
    try:
        import lab_commit

        info = lab_commit.lab_commit_info()
        return {key: info.get(key) for key in ("commit", "source", "dirty", "error")}
    except Exception as exc:  # recorded only
        return {"commit": None, "source": None, "dirty": None, "error": repr(exc)[:300]}


# ----------------------------------------------------------------------------- snapshot info

def _hub_dir(hf_home=None):
    if hf_home:
        return Path(hf_home) / "hub"
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(home) / "hub"


def _json_file(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


PIXEL_KEYS = ("min_pixels", "max_pixels", "size", "patch_size", "merge_size", "temporal_patch_size",
              "pooling_kernel_size", "max_soft_tokens", "image_seq_length", "max_image_tiles",
              "longest_edge", "shortest_edge", "do_resize", "resample")


def receipt_content_sha256(receipt):
    """The comparability key's receipt component: sha256 of the receipt's content fields only.

    It covers what decides the image bytes a model sees (style, scale, resvg version, font shas, lab
    commit, and per item its id, PNG sha256 and size). created_at, host, node version, the kit source
    shas and svg_sha256 are provenance and stay out, so re-rendering identical images (or editing a
    comment in the rasterizer) keeps the key. The sha256 of the receipt file stays in the card as
    render_receipt_file_sha256."""
    items = sorted(({"item_id": item["item_id"], "png_sha256": item["png_sha256"], "png_w": item["png_w"],
                     "png_h": item["png_h"]} for item in receipt["items"]), key=lambda item: item["item_id"])
    content = {"schema": RECEIPT_CONTENT_SCHEMA, "style": receipt["style"], "scale_s": receipt["scale_s"],
               "resvg_version": receipt["resvg_version"], "font_sha256": receipt["font_sha256"],
               "lab_commit": receipt["lab_commit"], "items": items}
    return _sha_bytes(canonical_json(content).encode("utf-8"))


def snapshot_info(model, revision, hf_home=None) -> dict:
    """What the local Hugging Face snapshot of model@revision says (no download, standard library):
    {"schema", "snapshot_dir", "chat_template_sha256", "chat_template_source", "processor_class",
     "preprocessor_config_sha256", "pixel_limits", "patch_px", "generation_config", "error"}.

    Chat template: chat_template.jinja, else chat_template.json ("chat_template"), else
    tokenizer_config.json ("chat_template", a string or a list of named templates, hashed as
    canonical JSON). Processor class: preprocessor_config.json image_processor_type or
    processor_class, else processor_config.json / tokenizer_config.json processor_class. Pixel
    limits: the resize keys of preprocessor_config.json; a repository without that file (Gemma 4,
    Pixtral/Ministral) keeps its image processor under processor_config.json "image_processor",
    which is read the same way (preprocessor_config_sha256 is then that file's sha256 and
    preprocessor_config_source says so). Missing values are None."""
    out = OrderedDict([("schema", SNAPSHOT_SCHEMA), ("model", model), ("revision", revision),
                       ("snapshot_dir", None), ("chat_template_sha256", None), ("chat_template_source", None),
                       ("processor_class", None), ("preprocessor_config_sha256", None), ("pixel_limits", None),
                       ("patch_px", None), ("preprocessor_config_source", None), ("generation_config", None),
                       ("error", None)])
    if not model or not revision:
        out["error"] = "model and revision are required"
        return out
    snap = _hub_dir(hf_home) / ("models--" + str(model).replace("/", "--")) / "snapshots" / str(revision)
    if not snap.is_dir():
        out["error"] = f"no snapshot at {snap}"
        return out
    out["snapshot_dir"] = str(snap)
    tokenizer_config = _json_file(snap / "tokenizer_config.json") or {}
    if (snap / "chat_template.jinja").is_file():
        out["chat_template_sha256"] = _sha_file(snap / "chat_template.jinja")
        out["chat_template_source"] = "chat_template.jinja"
    else:
        template = (_json_file(snap / "chat_template.json") or {}).get("chat_template")
        source = "chat_template.json"
        if template is None:
            template, source = tokenizer_config.get("chat_template"), "tokenizer_config.json"
        if isinstance(template, str):
            out["chat_template_sha256"] = _sha_bytes(template.encode("utf-8"))
            out["chat_template_source"] = source
        elif template is not None:
            out["chat_template_sha256"] = _sha_bytes(canonical_json(template).encode("utf-8"))
            out["chat_template_source"] = source + " (list)"
    pre_path = snap / "preprocessor_config.json"
    pre = _json_file(pre_path)
    processor_config = _json_file(snap / "processor_config.json") or {}
    top = {}
    if pre is not None:
        out["preprocessor_config_source"] = "preprocessor_config.json"
    elif isinstance(processor_config.get("image_processor"), dict):
        pre, pre_path, top = processor_config["image_processor"], snap / "processor_config.json", processor_config
        out["preprocessor_config_source"] = "processor_config.json:image_processor"
    if pre is not None:
        out["preprocessor_config_sha256"] = _sha_file(pre_path)
        limits = OrderedDict((key, pre[key]) for key in PIXEL_KEYS if key in pre)
        out["pixel_limits"] = dict(limits) or None
        patch = pre.get("patch_size") or top.get("patch_size")
        if isinstance(patch, dict):
            patch = patch.get("height")
        factor = (pre.get("merge_size") or pre.get("pooling_kernel_size") or top.get("spatial_merge_size")
                  or pre.get("spatial_merge_size") or 1)
        if isinstance(factor, (list, tuple)):
            factor = factor[0] if factor else 1
        if _is_number(patch) and _is_number(factor):
            out["patch_px"] = patch * factor
    processor = None
    for value in ((pre or {}).get("image_processor_type"), (pre or {}).get("processor_class"),
                  processor_config.get("processor_class"),
                  tokenizer_config.get("processor_class")):
        if isinstance(value, str) and value:
            processor = value
            break
    out["processor_class"] = processor
    out["generation_config"] = _json_file(snap / "generation_config.json")
    return out


# ----------------------------------------------------------------------------- live checks (G2, G3)

def build_structures(messages, *, view):
    """[(name, description, messages)] of S1-S4 from the first row's model inputs."""
    s1 = copy.deepcopy(messages)
    board = {"id": "onboard_s2_0", "type": "function",
             "function": {"name": "murdoku", "arguments": json.dumps({"action": "board"})}}
    result = json.dumps({"done": False, "observations": [STATIC_BOARD_TEXT]})
    s2 = s1 + [{"role": "assistant", "content": "", "reasoning": "Look at the board first.",
                "tool_calls": [board]},
               {"role": "tool", "tool_call_id": "onboard_s2_0", "content": result}]
    s3 = s2 + [{"role": "assistant", "content": "I will check the board again.", "reasoning": "No call."},
               {"role": "user", "content": "Tool result: " + json.dumps(NO_CALL_TEXT)}]
    fallback = {"id": "mpp1fb_3_0", "type": "function",
                "function": {"name": "murdoku", "arguments": json.dumps({"action": "board"})}}
    s4 = s3 + [{"role": "assistant", "content": 'murdoku(action="board")', "reasoning": "Write it as text.",
                "tool_calls": [fallback], "_mpp1": {"turn": 3, "fallback_ids": ["mpp1fb_3_0"], "feedback": None}},
               {"role": "tool", "tool_call_id": "mpp1fb_3_0", "content": result}]
    what = "user text and the board image" if view == "vision" else "user text"
    return [("S1", f"system + user ({what})", s1),
            ("S2", "S1 + assistant native murdoku board call + tool result", s2),
            ("S3", "S2 + assistant content only + harness no-call user message", s3),
            ("S4", "S3 + assistant text fallback literal (synthetic call) + its result", s4)]


def _row_images(path, asset_root, inputs, errors):
    """{(w, h): (data URL, prompt_uid)} of the first image of every screenshot row of a shard input."""
    found = OrderedDict()
    for number, row in enumerate(_read_jsonl(path), 1):
        record = _query_of(row)
        if record.get("murdoku_observation", "text") != "vision":
            continue
        try:
            parts = _image_parts(inputs(record, asset_root)["messages"])
            if not parts:
                raise ValueError("no image part")
            url = parts[0]["image_url"]["url"]
            size = image_tokens.png_size(image_tokens.data_url_bytes(url))
        except Exception as exc:
            errors.append(f"{Path(path).name}:{number} {record.get('prompt_uid')}: image: {exc!r}"[:500])
            continue
        found.setdefault((int(size[0]), int(size[1])), (url, record.get("prompt_uid")))
    return found


def _extra_sizes(extra_sizes, environ, errors):
    if extra_sizes is None:
        raw = environ.get(EXTRA_SIZES_ENV)
        if not raw:
            return []
        try:
            extra_sizes = json.loads(raw)
        except ValueError as exc:
            errors.append(f"{EXTRA_SIZES_ENV} is not JSON: {exc}")
            return []
    out = []
    for item in extra_sizes or []:
        try:
            w, h = int(item[0]), int(item[1])
            if w <= 0 or h <= 0:
                raise ValueError
            out.append((w, h))
        except (TypeError, ValueError, IndexError):
            errors.append(f"bad extra size {item!r} (want [w, h])")
    return sorted(set(out))


def judge_images(rows, expectation, scale, patch_px=None):
    """Settings effectiveness and saturation over measured rows ({"size", "w", "h", "tokens", "origin"}).

    Returns (problems, info). rows get "formula_tokens", "tokens_per_mp", "reference_1x",
    "ratio_to_1x", "saturated" and, for fixed-token processors, "effective_scale"."""
    problems = []
    kind = (expectation or {}).get("kind") if expectation else None
    if expectation and kind not in ("qwen_formula", "fixed", "min_tokens"):
        problems.append(f"unknown image_expect kind {kind!r}")
    if kind == "min_tokens" and not _is_count(expectation.get("tokens")):
        problems.append("image_expect min_tokens needs an integer tokens")
    for row in rows:
        w, h, tokens = row["w"], row["h"], row.get("tokens")
        row["formula_tokens"] = image_tokens.formula_tokens(w, h)
        row["tokens_per_mp"] = round(tokens / (w * h / 1e6), 3) if _is_count(tokens) else None
        if not _is_count(tokens):
            continue
        if kind == "qwen_formula" and tokens != row["formula_tokens"]:
            problems.append(f"{row['size']}: measured {tokens} image tokens, the Qwen formula gives "
                            f"{row['formula_tokens']} (serve settings not effective)")
        elif kind == "fixed" and tokens != expectation.get("tokens"):
            problems.append(f"{row['size']}: measured {tokens} image tokens, the configured fixed count is "
                            f"{expectation.get('tokens')} (serve settings not effective)")
        elif kind == "min_tokens" and _is_count(expectation.get("tokens")) and tokens < expectation["tokens"]:
            problems.append(f"{row['size']}: measured {tokens} image tokens, fewer than the configured minimum "
                            f"{expectation['tokens']} (serve settings not effective)")
        elif kind == "min_tokens" and _is_count(expectation.get("max_tokens")) and tokens > expectation["max_tokens"]:
            problems.append(f"{row['size']}: measured {tokens} image tokens, more than the configured maximum "
                            f"{expectation['max_tokens']}")
        if kind in ("fixed", "min_tokens") and _is_number(patch_px):
            row["effective_scale"] = round(math.sqrt(tokens * patch_px * patch_px / (w * h)), 4)
    ones = [r for r in rows if r.get("origin") == "extra" and _is_number(r.get("tokens_per_mp"))]
    for row in rows:
        row.setdefault("reference_1x", None)
        row.setdefault("ratio_to_1x", None)
        row.setdefault("saturated", None)
        if kind == "fixed" or row.get("origin") == "extra" or not ones or not _is_number(row.get("tokens_per_mp")):
            continue
        match = [r for r in ones if _is_number(scale) and expected_size(r["w"], r["h"], scale) == (row["w"], row["h"])]
        if match:
            reference, ref_label = match[0]["tokens_per_mp"], match[0]["size"]
        else:
            reference = statistics.mean(r["tokens_per_mp"] for r in ones)
            ref_label = "mean of " + ",".join(r["size"] for r in ones)
        ratio = row["tokens_per_mp"] / reference if reference else None
        row["reference_1x"] = ref_label
        row["ratio_to_1x"] = round(ratio, 4) if ratio is not None else None
        row["saturated"] = bool(ratio is not None and ratio < 1 - SATURATION_DROP)
    info = {"kind": kind or "measured_only", "expectation": expectation,
            "settings_effective": not problems if kind else None,
            "saturated_sizes": [r["size"] for r in rows if r.get("saturated")]}
    return problems, info


async def run_live(args, record, config, *, transform, sizes=None, extra_sizes=None, inputs=None, trim=None,
                   environ=None, snapshot=None):
    """Live G2/G3 before the first episode; returns (report "kit.onboard-live/1", {(w, h): tokens}).

    transform(messages) -> messages is the MPP-1 history rewrite (mpp1.rewrite_messages with a probe
    state). sizes: image sizes to measure instead of the shard's rows (tests); extra_sizes: overrides
    KIT_ONBOARD_EXTRA_SIZES. inputs(record, asset_root) defaults to murdoku_lab's model_inputs, trim
    to vision_bench._trim_image_messages, environ to os.environ (MODEL, REVISION, INPUT,
    KIT_ONBOARD_EXTRA_SIZES, KIT_ONBOARD_EXPORT); snapshot: snapshot_info's result (else read)."""
    environ = os.environ if environ is None else environ
    inputs = inputs or _lab_model_inputs
    view = "vision" if record.get("murdoku_observation", "text") == "vision" else "text"
    model, revision = environ.get("MODEL") or None, environ.get("REVISION") or None
    sampling = sampling_for(config, model, revision)
    kwargs = {"enable_thinking": True, "preserve_thinking": False}
    report = OrderedDict([
        ("schema", LIVE_SCHEMA), ("ok", False), ("view", view), ("uid", record.get("prompt_uid")),
        ("started_at", _now()), ("finished_at", None), ("model", model), ("revision", revision),
        ("served_model", None), ("sampling", sampling), ("chat_template_kwargs", kwargs),
        ("seed", getattr(args, "seed", None)), ("lab", _lab_info()), ("structures", []),
        ("g2", {"ok": False, "problems": []}), ("g3", {"ok": False, "problems": []}),
        ("image_tokens", None), ("errors", [])])
    errors, g2, g3 = report["errors"], report["g2"]["problems"], report["g3"]["problems"]
    timeout = getattr(args, "request_timeout", None) or 600
    try:
        endpoint = json.loads(Path(args.endpoint).read_text(encoding="utf-8"))
        report["served_model"] = endpoint["model"]
        tokenize_url = endpoint["base_url"].removesuffix("/v1") + "/tokenize"
        chat_url = endpoint["base_url"] + "/chat/completions"
    except Exception as exc:
        errors.append(f"endpoint: {exc!r}"[:500])
        g2.append("no endpoint")
        return _finish_live(report), {}
    asset_root = Path(getattr(args, "asset_root", None) or Path(args.input).parent)
    try:
        model_in = inputs(record, asset_root)
        messages = model_in["messages"]
        tools = [{"type": "function", "function": schema} for schema in record["tool_schemas"]]
    except Exception as exc:
        errors.append(f"model inputs of {record.get('prompt_uid')}: {exc!r}"[:500])
        g2.append("the first row cannot be turned into model inputs")
        return _finish_live(report), {}

    def tokenize_body(trial):
        return {"model": endpoint["model"], "messages": trial, "tools": tools,
                "add_generation_prompt": True, "chat_template_kwargs": kwargs}

    async def count(trial):
        status, body, error = await asyncio.to_thread(_post, tokenize_url, tokenize_body(trial), timeout)
        value = body.get("count") if isinstance(body, dict) else None
        return {"status": status, "count": value if _is_count(value) else None, "error": error}

    for name, description, structure in build_structures(messages, view=view):
        sent = transform(copy.deepcopy(structure))
        entry = OrderedDict([("name", name), ("description", description), ("n_messages", len(sent)),
                             ("roles", [m.get("role") for m in sent]), ("n_images", len(_image_parts(sent))),
                             ("payload_sha256", _sha_bytes(canonical_json(sent).encode("utf-8"))),
                             ("tokenize", []), ("chat", None), ("repeat_equal", None),
                             ("tokenize_equals_prompt", None)])
        for _ in range(2):
            entry["tokenize"].append(await count(sent))
        chat = dict({"model": endpoint["model"], "messages": sent, "tools": tools, "tool_choice": "auto",
                     "max_tokens": 1, "seed": getattr(args, "seed", None), "chat_template_kwargs": kwargs},
                    **{key: sampling[key] for key in SAMPLING_KEYS if sampling.get(key) is not None})
        status, body, error = await asyncio.to_thread(_post, chat_url, chat, timeout)
        usage = (body or {}).get("usage") or {} if isinstance(body, dict) else {}
        choices = (body or {}).get("choices") or [{}] if isinstance(body, dict) else [{}]
        prompt = usage.get("prompt_tokens")
        entry["chat"] = {"status": status, "prompt_tokens": prompt if _is_count(prompt) else None,
                         "finish_reason": (choices[0] or {}).get("finish_reason"), "error": error}
        for label, item in (("/tokenize #1", entry["tokenize"][0]), ("/tokenize #2", entry["tokenize"][1]),
                            ("chat", entry["chat"])):
            if item["status"] != 200 or item["error"]:
                g2.append(f"{name} {label}: status {item['status']}: {item['error']}"[:500])
        counts = [item["count"] for item in entry["tokenize"]]
        entry["repeat_equal"] = counts[0] is not None and counts[0] == counts[1]
        entry["tokenize_equals_prompt"] = entry["repeat_equal"] and counts[0] == entry["chat"]["prompt_tokens"]
        if not entry["repeat_equal"]:
            g3.append(f"{name}: /tokenize repeated {counts}")
        elif not entry["tokenize_equals_prompt"]:
            g3.append(f"{name}: /tokenize {counts[0]} != chat prompt_tokens {entry['chat']['prompt_tokens']}")
        report["structures"].append(entry)

    expected = {}
    if view == "vision":
        expected = await _measure_images(args, record, config, report, messages, transform, count,
                                         sizes, extra_sizes, inputs, trim or _vision_trim, environ, snapshot,
                                         asset_root, model, revision)
    return _finish_live(report), expected


async def _measure_images(args, record, config, report, messages, transform, count, sizes, extra_sizes,
                          inputs, trim, environ, snapshot, asset_root, model, revision):
    errors, g3 = report["errors"], report["g3"]["problems"]
    images = OrderedDict()  # (w, h) -> (url, origin, uid)
    if sizes is None:
        path = environ.get("INPUT") or args.input
        try:
            for size, (url, uid) in _row_images(path, asset_root, inputs, errors).items():
                images[size] = (url, "shard", uid)
        except OSError as exc:
            errors.append(f"shard input {path}: {exc!r}"[:500])
        for message_part in _image_parts(messages)[:1]:  # the first row's own image, always measured
            try:
                data = image_tokens.data_url_bytes(message_part["image_url"]["url"])
                images.setdefault(image_tokens.png_size(data), (message_part["image_url"]["url"], "shard",
                                                                record.get("prompt_uid")))
            except Exception as exc:
                errors.append(f"first row image: {exc!r}"[:500])
    else:
        for size in sizes:
            size = (int(size[0]), int(size[1]))
            images[size] = (_data_url(white_png(*size)), "requested", None)
    for size in _extra_sizes(extra_sizes, environ, errors):
        if size not in images:
            images[size] = (_data_url(white_png(*size)), "extra", None)
    if not images:
        g3.append("no image size to measure")
    rows = []
    for size, (url, origin, uid) in images.items():
        row = OrderedDict([("size", _size_key(size)), ("w", size[0]), ("h", size[1]), ("origin", origin),
                           ("uid", uid), ("measurements", []), ("tokens", None)])
        try:
            with_image, trimmed = trim(_with_image(messages, url))
        except Exception as exc:
            g3.append(f"{row['size']}: cannot build the image request: {exc!r}"[:500])
            rows.append(row)
            continue
        without = _strip_images(with_image)
        row["text_trimmed"] = trimmed
        for _ in range(2):
            a = await count(transform(copy.deepcopy(with_image)))
            b = await count(transform(copy.deepcopy(without)))
            for label, item in (("with the image", a), ("without images", b)):
                if item["status"] != 200 or item["error"]:
                    report["g2"]["problems"].append(f"image {row['size']} /tokenize {label}: status "
                                                    f"{item['status']}: {item['error']}"[:500])
            value = a["count"] - b["count"] if a["count"] is not None and b["count"] is not None else None
            row["measurements"].append({"with": a["count"], "without": b["count"], "tokens": value})
        values = [m["tokens"] for m in row["measurements"]]
        if None in values or values[0] != values[1]:
            g3.append(f"{row['size']}: image tokens measured {values} (not repeat-equal)")
        else:
            row["tokens"] = values[0]
        rows.append(row)
    expectation = image_expectation(config, model, revision)
    if snapshot is None and (expectation or {}).get("kind") in ("fixed", "min_tokens"):
        snapshot = snapshot_info(model, revision)  # the patch size for effective_scale
    patch_px = (snapshot or {}).get("patch_px")
    scale = ((config or {}).get("render") or {}).get("scale_s")
    problems, info = judge_images(rows, expectation, scale, patch_px)
    g3.extend(problems)
    missing = [row["size"] for row in rows if row["tokens"] is None]
    if missing:
        g3.append(f"no image-token value for {missing}")
    table = OrderedDict([
        ("schema", TABLE_SCHEMA), ("source", "measured"), ("model", model), ("revision", revision),
        ("created_at", _now()), ("scale_s", scale), ("method", "count(S1 with one image) - count(S1 without "
                                                               "images), edge whitespace trimmed, twice"),
        ("expectation", info), ("tokens", [[r["w"], r["h"], r["tokens"]] for r in rows if r["tokens"] is not None]),
        ("by_size", OrderedDict((r["size"], r["tokens"]) for r in rows if r["tokens"] is not None)),
        ("sizes", rows)])
    report["image_tokens"] = table
    try:
        path = Path(args.out).parent / TABLE_FILE
        _write_json(path, table)
        report["image_tokens_path"] = str(path)
        export = environ.get(EXPORT_ENV)
        if export:
            Path(export).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, Path(export) / TABLE_FILE)
            report["image_tokens_export"] = str(Path(export) / TABLE_FILE)
    except OSError as exc:
        errors.append(f"cannot write {TABLE_FILE}: {exc!r}"[:500])
    return {(r["w"], r["h"]): r["tokens"] for r in rows if r["tokens"] is not None}


def _finish_live(report):
    for gate in ("g2", "g3"):
        report[gate]["ok"] = not report[gate]["problems"]
    report["ok"] = report["g2"]["ok"] and report["g3"]["ok"] and not report["errors"]
    report["finished_at"] = _now()
    return report


# ----------------------------------------------------------------------------- offline check

def _vision_report():
    import vision_report  # standard library core; imported here so that `import onboard` stays small

    return vision_report


def _gate(problems, details=None, status=None):
    out = OrderedDict([("status", status or ("FAIL" if problems else "PASS")),
                       ("problems", list(problems)[:MAX_LISTED]), ("problem_count", len(problems))])
    out["details"] = details or {}
    return out


def _check_status(check):
    return {"id": check.get("id"), "name": check.get("name"), "status": check.get("status"),
            "problems": ((check.get("details") or {}).get("problems") or [])[:5],
            "reason": (check.get("details") or {}).get("reason")}


def _gpu_class(value):
    text = str(value or "")
    for name in ("H200", "H100", "A100", "L40S", "V100"):
        if name in text:
            return name
    return text or None


def _view_of(shard):
    bench = shard["manifest"].get("bench_module") or ""
    if bench.endswith("vision_bench"):
        return "vision"
    if bench.endswith("text_bench"):
        return "text"
    return "vision" if shard["kind"] in ("vision", "harness-vision") else "text"


def _sidecars(shard):
    """{uid: {"json": path, "mpp1": path, "mpp1l": path}} of the MPP-1 per-episode files."""
    out = {}
    attempts = Path(shard["dir"]) / "attempts"
    if not attempts.is_dir():
        return out
    for path in sorted(attempts.rglob("*.mpp1.json")):
        out.setdefault(path.name[:-len(".mpp1.json")], {})["mpp1"] = path
    for path in sorted(attempts.rglob("*.mpp1.jsonl")):
        out.setdefault(path.name[:-len(".mpp1.jsonl")], {})["mpp1l"] = path
    return out


def _load_inputs(args):
    config_path = Path(args.config)
    try:
        config = _read_json(config_path)
    except (OSError, ValueError) as exc:
        raise OnboardError(f"--config {config_path}: {exc}")
    if config.get("protocol") != "mpp1":
        raise OnboardError(f"--config {config_path}: protocol {config.get('protocol')!r}, expected 'mpp1'")
    receipt = None
    if args.render_receipt:
        try:
            receipt = _read_json(args.render_receipt)
        except (OSError, ValueError) as exc:
            raise OnboardError(f"--render-receipt {args.render_receipt}: {exc}")
        receipt["_sha256"] = _sha_file(args.render_receipt)
        try:
            receipt["_content_sha256"] = receipt_content_sha256(receipt)
        except (KeyError, TypeError) as exc:
            raise OnboardError(f"--render-receipt {args.render_receipt}: not a complete render receipt ({exc!r})")
    return config, _sha_file(config_path), receipt


def _self_test_file(path, label):
    if not path:
        return [f"{label}: not given"], None
    try:
        data = _read_json(path)
    except (OSError, ValueError) as exc:
        return [f"{label} {path}: unreadable ({exc})"], None
    if data.get("ok") is not True:
        return [f"{label} {path}: ok is {data.get('ok')!r}"], data
    return [], data


def gate_g1(shards, config, config_sha):
    problems, cards = [], []
    for shard in shards:
        path = Path(shard["dir"]) / CARD_FILE
        if not path.is_file():
            problems.append(f"{shard['dir']}: no {CARD_FILE}")
            continue
        try:
            card = _read_json(path)
        except ValueError as exc:
            problems.append(f"{path}: not JSON ({exc})")
            continue
        cards.append((shard, card))
        who = str(path)
        missing = [field for field in CARD_FIELDS if field not in card]
        if missing:
            problems.append(f"{who}: missing fields {missing}")
        if not isinstance(card.get("revision"), str) or not HEX40.match(card.get("revision") or ""):
            problems.append(f"{who}: revision {card.get('revision')!r} is not 40 hex")
        if not isinstance(card.get("adapter"), str) or not card.get("adapter").strip():
            problems.append(f"{who}: adapter {card.get('adapter')!r} is not declared")
        nonnull = CARD_NONNULL + (CARD_NONNULL_VISION if _view_of(shard) == "vision" else ())
        for field in nonnull:
            if field in card and card.get(field) is None:
                problems.append(f"{who}: {field} is null")
        expected = sampling_for(config, card.get("model"), card.get("revision"))
        sampling = card.get("sampling") if isinstance(card.get("sampling"), dict) else {}
        absent = [key for key in SAMPLING_KEYS if not _is_number(sampling.get(key))]
        if absent:
            problems.append(f"{who}: sampling incomplete, missing {absent}")
        differ = [f"{key} {sampling.get(key)} != {expected.get(key)}" for key in SAMPLING_KEYS
                  if key not in absent and (not _is_number(expected.get(key))
                                            or float(sampling[key]) != float(expected[key]))]
        if differ:
            problems.append(f"{who}: sampling differs from the config ({'; '.join(differ)})")
        if card.get("protocol") != "mpp1":
            problems.append(f"{who}: protocol {card.get('protocol')!r}")
        for field in ("bench_version", "prompt_version", "frames"):
            if field in card and card.get(field) != config.get(field):
                problems.append(f"{who}: {field} {card.get(field)!r} != config {config.get(field)!r}")
        if card.get("config_sha256") not in (None, config_sha):
            problems.append(f"{who}: config_sha256 {card.get('config_sha256')} != sha256 of --config {config_sha}")
        if "card_sha256" in card:
            body = {k: v for k, v in card.items() if k != "card_sha256"}
            if card["card_sha256"] != _sha_bytes(canonical_json(body).encode("utf-8")):
                problems.append(f"{who}: card_sha256 does not match the card")
    if len(cards) > 1:
        first = {k: v for k, v in cards[0][1].items() if k not in CARD_PER_SHARD}
        for shard, card in cards[1:]:
            other = {k: v for k, v in card.items() if k not in CARD_PER_SHARD}
            if other != first:
                fields = sorted(k for k in set(first) | set(other) if first.get(k) != other.get(k))
                problems.append(f"{shard['dir']}: card differs from {cards[0][0]['dir']} in {fields}")
        keys = {card.get("comparability_key") for _, card in cards}
        if len(keys) != 1:
            problems.append(f"comparability keys differ between shards: {sorted(map(str, keys))}")
    details = {"cards": len(cards), "comparability_key": cards[0][1].get("comparability_key") if cards else None}
    return _gate(problems, details), [card for _, card in cards]


def _preflights(shards):
    out = []
    for shard in shards:
        path = Path(shard["dir"]) / "attempts" / PREFLIGHT_FILE
        if not path.is_file():
            out.append((shard, path, None, f"{path}: missing"))
            continue
        try:
            data = _read_json(path)
        except ValueError as exc:
            out.append((shard, path, None, f"{path}: not JSON ({exc})"))
            continue
        if isinstance(data, dict) and data.get("schema") != LIVE_SCHEMA and isinstance(data.get("live"), dict):
            data = data["live"]
        if not isinstance(data, dict) or data.get("schema") != LIVE_SCHEMA:
            out.append((shard, path, None, f"{path}: schema {data.get('schema') if isinstance(data, dict) else None!r}, "
                                           f"expected {LIVE_SCHEMA}"))
            continue
        out.append((shard, path, data, None))
    return out


def gate_g2(preflights):
    problems = []
    for shard, path, pre, error in preflights:
        if error:
            problems.append(error)
            continue
        names = [s.get("name") for s in pre.get("structures") or []]
        if names != ["S1", "S2", "S3", "S4"]:
            problems.append(f"{path}: structures {names}, expected S1-S4")
        for entry in pre.get("structures") or []:
            calls = list(entry.get("tokenize") or []) + [entry.get("chat") or {}]
            if len(calls) != 3:
                problems.append(f"{path}: {entry.get('name')}: {len(calls)} requests, expected 2 /tokenize + 1 chat")
            for item in calls:
                if item.get("status") != 200 or item.get("error"):
                    problems.append(f"{path}: {entry.get('name')}: status {item.get('status')}: {item.get('error')}")
        kwargs = pre.get("chat_template_kwargs") or {}
        if kwargs.get("enable_thinking") is not True:
            problems.append(f"{path}: thinking was not requested ({kwargs})")
        problems += [f"{path}: {p}" for p in (pre.get("g2") or {}).get("problems") or []]
    return _gate(problems, {"preflights": len(preflights)})


def _row_sizes(shard, problems):
    """{(w, h)} of the images of the shard's input rows (asset files, manifest asset_root)."""
    sizes = set()
    root = shard["manifest"].get("asset_root") or (str(Path(shard["manifest"]["input"]).parent)
                                                   if shard["manifest"].get("input") else None)
    for uid, row in shard["rows"].items():
        query = _query_of(row)
        if query.get("murdoku_observation") != "vision":
            continue
        for part in _image_parts(query.get("messages") or []):
            url = part["image_url"]["url"]
            try:
                data = image_tokens.data_url_bytes(url) if url.startswith("data:") else (Path(root) / url).read_bytes()
                sizes.add(image_tokens.png_size(data))
            except Exception as exc:
                problems.append(f"{uid}: cannot read image {url[:80]}: {exc!r}"[:300])
    return sizes


def _text_turn_counts(shard, sidecars, problems):
    """G3 for text shards: the model's own count of every sent request == usage.prompt_tokens."""
    compared = 0
    for uid, (path, record) in shard["results"].items():
        files = sidecars.get(uid) or {}
        if "mpp1l" not in files:
            continue
        chats = [e for e in _read_jsonl(files["mpp1l"]) if e.get("kind") == "chat" and e.get("status", 200) == 200]
        usage = [e.get("usage") or {} for e in record.get("events") or [] if "usage" in e]
        for chat, used in zip(chats, usage):
            compared += 1
            if chat.get("model_count") != used.get("prompt_tokens"):
                problems.append(f"{uid} turn {chat.get('turn')}: model count {chat.get('model_count')} "
                                f"!= prompt_tokens {used.get('prompt_tokens')}")
    return compared


def gate_g3(shards, preflights, sidecars, R):
    problems, details = [], {"preflights": len(preflights), "image_sizes": {}}
    for shard, path, pre, error in preflights:
        if error:
            problems.append(error)
            continue
        for entry in pre.get("structures") or []:
            counts = [item.get("count") for item in entry.get("tokenize") or []]
            prompt = (entry.get("chat") or {}).get("prompt_tokens")
            if len(counts) != 2 or not all(_is_count(c) for c in counts) or counts[0] != counts[1]:
                problems.append(f"{path}: {entry.get('name')}: /tokenize repeated {counts}")
            elif counts[0] != prompt:
                problems.append(f"{path}: {entry.get('name')}: /tokenize {counts[0]} != prompt_tokens {prompt}")
        problems += [f"{path}: {p}" for p in (pre.get("g3") or {}).get("problems") or []]
        if _view_of(shard) != "vision":
            continue
        table = pre.get("image_tokens") or {}
        measured = {}
        for row in table.get("sizes") or []:
            values = [m.get("tokens") for m in row.get("measurements") or []]
            if len(values) != 2 or not all(_is_count(v) for v in values) or values[0] != values[1]:
                problems.append(f"{path}: image {row.get('size')}: measurements {values} not repeat-equal")
            elif row.get("tokens") == values[0]:
                measured[(row.get("w"), row.get("h"))] = values[0]
        info = table.get("expectation") or {}
        if info.get("settings_effective") is False:
            problems.append(f"{path}: image settings not effective ({info.get('kind')})")
        wanted = _row_sizes(shard, problems)
        uncovered = sorted(_size_key(s) for s in wanted if tuple(s) not in measured)
        if uncovered:
            problems.append(f"{path}: no measured image tokens for row sizes {uncovered}")
        details["image_sizes"][shard["dir"]] = {_size_key(k): v for k, v in sorted(measured.items())}
        if info.get("saturated_sizes"):
            details.setdefault("saturated", {})[shard["dir"]] = info["saturated_sizes"]
    vision = [s for s in shards if _view_of(s) == "vision"]
    text = [s for s in shards if _view_of(s) != "vision"]
    if vision:
        check5 = R.check_5(vision)
        details["check_5"] = _check_status(check5)
        if check5["status"] != "PASS":
            problems.append(f"vision_report #5 {check5['status']}: "
                            f"{((check5['details'] or {}).get('problems') or [check5['details'].get('reason')])[0]}")
    if text:
        compared = sum(_text_turn_counts(s, sidecars[s["dir"]], problems) for s in text)
        details["text_turns_compared"] = compared
    return _gate(problems, details)


def gate_g4(shards, receipt, preflights, flags, cards):
    problems, details = [], {"episodes": 0, "rows": 0}
    vision = [s for s in shards if _view_of(s) == "vision"]
    if vision and receipt is None:
        problems.append("--render-receipt is required for screenshot shards")
    items = {}
    if receipt is not None:
        items = {item.get("item_id"): item for item in receipt.get("items") or []}
        details["receipt_sha256"] = receipt["_sha256"]
        details["receipt_content_sha256"] = receipt.get("_content_sha256")
    for shard in vision if receipt is not None else []:
        sidecars = _sidecars(shard)
        for uid, row in shard["rows"].items():
            query = _query_of(row)
            details["rows"] += 1
            msb = query.get("msb") or {}
            item = items.get(msb.get("item_id"))
            if item is None:
                problems.append(f"{uid}: item {msb.get('item_id')!r} is not in the render receipt")
                continue
            if receipt is not None and msb.get("render_receipt_sha256") not in (None, receipt["_sha256"]):
                problems.append(f"{uid}: msb.render_receipt_sha256 {msb.get('render_receipt_sha256')} != "
                                f"sha256 of the receipt {receipt['_sha256']}")
            if receipt is not None and msb.get("receipt_content_sha256") != receipt.get("_content_sha256"):
                problems.append(f"{uid}: msb.receipt_content_sha256 {msb.get('receipt_content_sha256')} != "
                                f"the receipt's content sha256 {receipt.get('_content_sha256')}")
            assets = query.get("image_assets") or []
            if [(a.get("path"), a.get("sha256")) for a in assets] != [(item.get("path"), item.get("png_sha256"))]:
                problems.append(f"{uid}: image_assets {[(a.get('path'), a.get('sha256')) for a in assets]} != "
                                f"receipt {(item.get('path'), item.get('png_sha256'))}")
            if uid not in shard["results"]:
                continue
            details["episodes"] += 1
            first = _first_image(sidecars.get(uid) or {})
            if first != item.get("png_sha256"):
                problems.append(f"{uid}: first image sha256 {first} != receipt {item.get('png_sha256')}")
            audit = shard["audits"].get(uid)
            raster = (audit or {}).get("raster") or {}
            if audit is None:
                problems.append(f"{uid}: no {uid}.vision_audit.json")
            else:
                if raster.get("resvg") != receipt.get("resvg_version"):
                    problems.append(f"{uid}: resvg {raster.get('resvg')!r} != receipt {receipt.get('resvg_version')!r}")
                fonts = {Path(str(f.get("file"))).name: f.get("sha256") for f in raster.get("fonts") or []}
                if fonts != (receipt.get("font_sha256") or {}):
                    problems.append(f"{uid}: font shas {fonts} != receipt {receipt.get('font_sha256')}")
    if vision and receipt is not None:
        for card in cards:
            if card.get("receipt_sha256") != receipt.get("_content_sha256"):
                problems.append(f"card receipt_sha256 {card.get('receipt_sha256')} != the receipt's content "
                                f"sha256 {receipt.get('_content_sha256')}")
                break
            if card.get("render_receipt_file_sha256") not in (None, receipt["_sha256"]):
                problems.append(f"card render_receipt_file_sha256 {card.get('render_receipt_file_sha256')} != "
                                f"sha256 of the receipt file {receipt['_sha256']}")
                break
    expected = _expected_commit()
    labs = {}
    for shard, path, pre, _ in preflights:
        labs[shard["dir"]] = [audit.get("lab") for audit in shard["audits"].values() if audit.get("lab")]
        if pre and pre.get("lab"):
            labs[shard["dir"]].append(pre["lab"])
    for shard in shards:
        recorded = str((shard["manifest"].get("versions") or {}).get("murdoku_lab") or "")
        if recorded.startswith(EXPECTED_LAB_PREFIX):
            if recorded.endswith("-dirty"):
                problems.append(f"{shard['dir']}: lab checkout is dirty ({recorded})")
            continue
        stamped = [lab for lab in labs.get(shard["dir"], []) if lab.get("commit") == expected and not lab.get("dirty")]
        if flags["allow_test_stamp"] and stamped:
            details.setdefault("lab_from_stamp", []).append(shard["dir"])
            continue
        problems.append(f"{shard['dir']}: manifest murdoku_lab {recorded!r} does not start with {EXPECTED_LAB_PREFIX}"
                        + ("" if flags["allow_test_stamp"] else " (--allow-test-stamp accepts a stamped lab record)"))
    return _gate(problems, details)


def _first_image(files):
    """first_image_sha256 of an episode: <uid>.mpp1.json, else the first chat event of <uid>.mpp1.jsonl
    that records it (an episode stopped by the wall cap has no .mpp1.json)."""
    if "mpp1" in files:
        value = _read_json(files["mpp1"]).get("first_image_sha256")
        if value:
            return value
    if "mpp1l" in files:
        for event in _read_jsonl(files["mpp1l"]):
            if event.get("kind") == "chat" and event.get("first_image_sha256"):
                return event["first_image_sha256"]
    return None


def _expected_commit():
    try:
        from lab_commit import EXPECTED_LAB_COMMIT
    except ImportError:
        return None
    return EXPECTED_LAB_COMMIT


def gate_g5(args):
    gold_problems, gold = _self_test_file(args.gold, "--gold")
    parser_problems, parser = _self_test_file(args.parser_selftest, "--parser-selftest")
    details = {"gold": {"path": args.gold, "ok": (gold or {}).get("ok"), "rows": (gold or {}).get("rows"),
                        "view": (gold or {}).get("view")},
               "parser_selftest": {"path": args.parser_selftest, "ok": (parser or {}).get("ok")}}
    return _gate(gold_problems + parser_problems, details)


def gate_g6(shards, sidecars, R, statuses=()):
    problems, details = [], {}
    relabeled = [dict(s, kind="mpp1-text") if s["kind"] == "text" else s for s in shards]
    check1 = R.check_1(relabeled)
    details["check_1"] = _check_status(check1)
    if check1["status"] != "PASS":
        problems.append(f"vision_report #1 {check1['status']}: "
                        f"{((check1['details'] or {}).get('problems') or [(check1['details'] or {}).get('reason')])[0]}")
    vision = [s for s in shards if _view_of(s) == "vision"]
    for number, check in ((2, R.check_2), (7, None), (6, R.check_6)):
        if number == 7:
            result = R.check_7(vision, list(statuses), R.LazyLab())
        else:
            result = check(vision)
        details[f"check_{number}"] = _check_status(result)
        if number == 6:
            if result["status"] != "N/A":
                problems.append(f"vision_report #6 is {result['status']}: frames appeared under static frames")
            continue
        if vision and result["status"] != "PASS":
            problems.append(f"vision_report #{number} {result['status']}: "
                            f"{((result['details'] or {}).get('problems') or [(result['details'] or {}).get('reason')])[0]}")
    http = Counter()
    for shard in shards:
        view = _view_of(shard)
        files = sidecars[shard["dir"]]
        for uid in shard["planned"]:
            entry = shard["results"].get(uid)
            if entry is None:
                continue  # check_1 reports it
            result = entry[1].get("result") or {}
            need = ["mpp1l"] + ([] if result.get("termination") == "episode_timeout" else ["mpp1"])
            for key in need:
                if key not in (files.get(uid) or {}):
                    problems.append(f"{uid}: no {uid}.{'mpp1.jsonl' if key == 'mpp1l' else 'mpp1.json'}")
            if view == "vision":
                if uid not in shard["tokenize"]:
                    problems.append(f"{uid}: no {uid}.tokenize.jsonl")
                if uid not in shard["audits"]:
                    problems.append(f"{uid}: no {uid}.vision_audit.json")
            logs = [("tokenize.jsonl", shard["tokenize"].get(uid, (None, []))[1])]
            if "mpp1l" in (files.get(uid) or {}):
                logs.append(("mpp1.jsonl", _read_jsonl(files[uid]["mpp1l"])))
            for name, lines in logs:
                for line in lines:
                    status = line.get("status")
                    if _is_count(status) and status != 200:
                        http[f"{name} {status}"] += 1
                        if status == 400:
                            problems.append(f"{uid}: HTTP 400 in {name} (turn {line.get('turn')}, {line.get('kind')})")
    details["non_200"] = dict(http)
    return _gate(problems, details)


# ----------------------------------------------------------------------------- recorded statistics

def recorded_stats(shards, sidecars, config):
    turns = Counter()
    think = Counter()
    terminations = Counter()
    episodes = submitted = solved = 0
    tool_calls = unknown = reasoning_turns = event_turns = 0
    fallback_rejected = Counter()
    near = Counter()
    wall_cap = 0
    for shard in shards:
        files = sidecars[shard["dir"]]
        for uid, (path, record) in shard["results"].items():
            result = record.get("result") or {}
            row = _query_of(shard["rows"].get(uid) or {})
            names = {s.get("name") for s in row.get("tool_schemas") or []}
            episodes += 1
            termination = result.get("termination")
            if termination == "episode_timeout":
                termination, wall_cap = "wall_cap", wall_cap + 1
            terminations[str(termination)] += 1
            submitted += result.get("submit_turn") is not None
            solved += bool((result.get("score") or {}).get("solved"))
            for event in record.get("events") or []:
                if "turn" not in event:
                    continue
                event_turns += 1
                reasoning_turns += bool(str(event.get("reasoning") or "").strip())
                for call in event.get("tool_calls") or []:
                    tool_calls += 1
                    if names and (call.get("function") or {}).get("name") not in names:
                        unknown += 1
            if "mpp1l" not in (files.get(uid) or {}):
                continue
            for chat in _read_jsonl(files[uid]["mpp1l"]):
                if chat.get("kind") != "chat" or chat.get("status", 200) != 200:
                    continue
                turns["turns"] += 1
                if (chat.get("native_calls") or 0) > 0:
                    turns["native"] += 1
                elif (chat.get("fallback_calls") or 0) > 0:
                    turns["fallback"] += 1
                else:
                    turns["no_call"] += 1
                turns["call_in_reasoning"] += bool(chat.get("call_in_reasoning"))
                turns["empty_content_with_reasoning"] += bool(chat.get("empty_content_with_reasoning"))
                turns["truncated"] += chat.get("finish_reason") == "length"
                turns["fallback_ignored_native_present"] += bool(chat.get("fallback_ignored_native_present"))
                turns["dropped_action_budget"] += chat.get("dropped_action_budget") or 0
                think[str(chat.get("think_kind"))] += 1
                for item in chat.get("fallback_rejected") or []:
                    fallback_rejected[str((item or {}).get("reason")).split(":")[0]] += 1
                for key, value in (chat.get("near_misses") or {}).items():
                    near[key] += value if _is_count(value) else 0
    n = turns["turns"]
    rate = _rate(reasoning_turns, event_turns)
    observed = None if rate is None else ("on" if rate >= 0.5 else ("off" if rate == 0 else "mixed"))
    stats = OrderedDict([
        ("episodes", episodes), ("turns", n),
        ("native_turn_rate", _rate(turns["native"], n)), ("fallback_turn_rate", _rate(turns["fallback"], n)),
        ("no_call_turn_rate", _rate(turns["no_call"], n)),
        ("call_in_reasoning_rate", _rate(turns["call_in_reasoning"], n)),
        ("empty_content_with_reasoning_rate", _rate(turns["empty_content_with_reasoning"], n)),
        ("truncated_turn_rate", _rate(turns["truncated"], n)),
        ("think_kinds", dict(think)), ("thinking_mode_observed", observed), ("reasoning_turn_rate", rate),
        ("tool_calls", tool_calls), ("unknown_tool_rate", _rate(unknown, tool_calls)),
        ("fallback_rejected", dict(fallback_rejected)), ("near_misses", dict(near)),
        ("fallback_ignored_native_present", turns["fallback_ignored_native_present"]),
        ("dropped_action_budget", turns["dropped_action_budget"]),
        ("terminations", dict(terminations)), ("wall_cap", wall_cap),
        ("submit_rate", _rate(submitted, episodes)), ("solved", solved), ("solve_rate", _rate(solved, episodes)),
    ])
    thresholds = (config or {}).get("pause_audit") or {}
    values = {"call_in_reasoning": stats["call_in_reasoning_rate"],
              "empty_content_with_reasoning": stats["empty_content_with_reasoning_rate"],
              "unknown_tool": stats["unknown_tool_rate"], "wall_cap": wall_cap}
    audit = OrderedDict()
    for key, limit in thresholds.items():
        value = values.get(key)
        audit[key] = {"value": value, "threshold": limit,
                      "triggered": bool(_is_number(value) and _is_number(limit) and value > limit)}
    stats["pause_audit"] = audit
    stats["pause_audit_triggered"] = [key for key, entry in audit.items() if entry["triggered"]]
    return stats


def throughput(shards):
    per_shard, values, gpus = OrderedDict(), [], set()
    for shard in shards:
        gpus.add(_gpu_class(shard["manifest"].get("gpu")))
        rates = []
        for uid, (path, record) in shard["results"].items():
            result = record.get("result") or {}
            seconds, tokens = result.get("seconds"), result.get("generated_tokens")
            if result.get("reward") is None or not _is_number(seconds) or seconds <= 0 or not _is_number(tokens):
                continue
            rates.append(tokens / seconds)
        values += rates
        per_shard[shard["dir"]] = {"n": len(rates), "median": _quantile(rates, 0.5)}
    return OrderedDict([("gpu_class", sorted(str(g) for g in gpus)), ("n", len(values)),
                        ("median", _quantile(values, 0.5)), ("p10", _quantile(values, 0.1)),
                        ("p90", _quantile(values, 0.9)), ("shard_medians", per_shard),
                        ("rerun_below", None if _quantile(values, 0.5) is None
                         else _quantile(values, 0.5) * THROUGHPUT_RERUN_FRACTION)])


def d1_summary(probe_shards, flags, R):
    """D1 truncation per probe run and the 25% rule; the canary through vision_report #4."""
    runs, _ = R.probe_records(probe_shards)
    out = OrderedDict()
    for run, table in runs.items():
        stats = R.probe_group_stats([entry[2] for entry in table.values()], "D1")
        caps = stats["sampling"]["max_tokens"]
        cap = caps[0] if isinstance(caps, list) and len(caps) == 1 else caps
        rate = round(stats["truncated"] / stats["n"], 4) if stats["n"] else None
        if not stats["requested"]:
            decision = None
        elif cap == D1_BASE_TOKENS and _is_number(rate) and rate > D1_TRUNCATION_LIMIT:
            decision = D1_LONG_TOKENS
        else:
            decision = cap if _is_count(cap) else None
        out[run] = OrderedDict([("model", R.model_of(run)), ("requested", stats["requested"]), ("n", stats["n"]),
                                ("truncated", stats["truncated"]), ("truncation_rate", rate), ("max_tokens", cap),
                                ("parsed", stats["parsed"]), ("d1_max_tokens", decision),
                                ("rule", f"truncated > {int(D1_TRUNCATION_LIMIT * 100)}% at {D1_BASE_TOKENS} -> "
                                         f"D1 for this model uses {D1_LONG_TOKENS}")])
    canary = R.check_4(probe_shards, {"allow_formula_tokens": True, "allow_test_stamp": flags["allow_test_stamp"]})
    problems = list((canary.get("details") or {}).get("problems") or [])
    allowed = {"processor", "measured"} | ({"formula"} if flags["allow_formula_tokens"] else set())
    for shard in probe_shards:
        for uid, (path, probe) in shard["probes"].items():
            source = (probe.get("canary") or {}).get("expected_source")
            if (probe.get("canary") or {}).get("checks") and source not in allowed:
                problems.append(f"{uid}: canary expected tokens from {source!r}, not {sorted(allowed)}")
    status = canary["status"] if canary["status"] == "N/A" else ("FAIL" if problems else "PASS")
    check8 = R.check_8(probe_shards)
    return OrderedDict([("runs", out), ("canary", {"status": status, "problems": problems[:MAX_LISTED]}),
                        ("check_8_report_only", _check_status(check8))])


# ----------------------------------------------------------------------------- check entry point

def run_check(args):
    R = _vision_report()
    config, config_sha, receipt = _load_inputs(args)
    flags = {"allow_test_stamp": bool(args.allow_test_stamp), "allow_formula_tokens": bool(args.allow_formula_tokens)}
    shards = R.load_shards(args.dirs, {})
    if not shards:
        raise OnboardError("no shard directories (manifest.json or attempts/) among the arguments")
    runs = OrderedDict()
    for shard in shards:
        runs.setdefault(shard["run"], []).append(shard)
    g5 = gate_g5(args)
    report = OrderedDict([
        ("schema", REPORT_SCHEMA), ("created_at", _now()), ("harness_valid", None),
        ("inputs", OrderedDict([("config", str(args.config)), ("config_sha256", config_sha),
                                ("render_receipt", args.render_receipt),
                                ("render_receipt_sha256", (receipt or {}).get("_sha256")),
                                ("render_receipt_content_sha256", (receipt or {}).get("_content_sha256")),
                                ("gold", args.gold), ("parser_selftest", args.parser_selftest),
                                ("dirs", [str(d) for d in args.dirs]), ("probe", [str(d) for d in args.probe or []])])),
        ("runs", []), ("probe", None),
        ("notes", ["vision_report #3 is replaced by the MPP-1 measured preflight (G2, G3)",
                   "vision_report #6 is N/A under static frames (a frame fails G6)",
                   "vision_report #8 is report only (model behaviour)"])])
    throughput_runs = OrderedDict()
    for run, members in runs.items():
        sidecars = {s["dir"]: _sidecars(s) for s in members}
        preflights = _preflights(members)
        g1, cards = gate_g1(members, config, config_sha)
        gates = OrderedDict([
            ("G1", g1), ("G2", gate_g2(preflights)), ("G3", gate_g3(members, preflights, sidecars, R)),
            ("G4", gate_g4(members, receipt, preflights, flags, cards)), ("G5", g5),
            ("G6", gate_g6(members, sidecars, R))])
        valid = all(g["status"] == "PASS" for g in gates.values())
        stats = recorded_stats(members, sidecars, config)
        rate = throughput(members)
        throughput_runs[run] = dict(rate, model=R.model_of(run))
        views = sorted({_view_of(s) for s in members})
        report["runs"].append(OrderedDict([
            ("run", run), ("model", (cards[0] if cards else {}).get("model") or R.model_of(run)),
            ("view", views[0] if len(views) == 1 else views), ("shards", [s["dir"] for s in members]),
            ("harness_valid", valid), ("gates", gates), ("recorded", stats),
            ("throughput", {k: rate[k] for k in ("gpu_class", "n", "median", "p10", "p90")})]))
    if args.probe:
        probe_shards = [s for s in R.load_shards(args.probe, {}) if s["kind"] == "probe"]
        if not probe_shards:
            raise OnboardError("--probe: no perception_probe shard directories")
        report["probe"] = d1_summary(probe_shards, flags, R)
    report["harness_valid"] = all(entry["harness_valid"] for entry in report["runs"])
    out = Path(args.out)
    _write_json(out / "onboard_report.json", report)
    (out / "onboard_report.md").write_text(render_markdown(report), encoding="utf-8")
    _write_json(out / "throughput_baseline.json", OrderedDict([
        ("schema", THROUGHPUT_SCHEMA), ("created_at", report["created_at"]),
        ("metric", "per-episode generated_tokens / seconds (scored episodes)"),
        ("rule", f"rerun a shard whose median is below {THROUGHPUT_RERUN_FRACTION:.0%} of its model's median"),
        ("runs", throughput_runs)]))
    return report


def _fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def render_markdown(report):
    lines = ["# MPP-1 onboarding report", "",
             f"Created {report['created_at']} (UTC). harness_valid: **{str(report['harness_valid']).lower()}**.", ""]
    for entry in report["runs"]:
        lines += [f"## {entry['run']}", "",
                  f"Model `{entry['model']}`, view {entry['view']}, {len(entry['shards'])} shard(s); "
                  f"harness_valid: **{str(entry['harness_valid']).lower()}**.", "",
                  "| Gate | What | Status | First problem |", "|---|---|---|---|"]
        for gate, result in entry["gates"].items():
            first = (result["problems"] or [""])[0].replace("|", "/")[:160]
            lines.append(f"| {gate} | {GATE_NAMES[gate]} | {result['status']} | {first} |")
        stats = entry["recorded"]
        lines += ["", "Recorded (not gated):", ""]
        for key in ("episodes", "turns", "native_turn_rate", "fallback_turn_rate", "no_call_turn_rate",
                    "call_in_reasoning_rate", "empty_content_with_reasoning_rate", "truncated_turn_rate",
                    "thinking_mode_observed", "unknown_tool_rate", "submit_rate", "solved", "wall_cap"):
            lines.append(f"- {key}: {_fmt(stats.get(key))}")
        lines.append(f"- terminations: {json.dumps(stats['terminations'], sort_keys=True)}")
        lines.append(f"- think kinds: {json.dumps(stats['think_kinds'], sort_keys=True)}")
        lines.append(f"- pause audit triggered: {', '.join(stats['pause_audit_triggered']) or 'none'}")
        rate = entry["throughput"]
        lines.append(f"- throughput (generated tokens/s per episode): median {_fmt(rate['median'])}, "
                     f"p10 {_fmt(rate['p10'])}, p90 {_fmt(rate['p90'])}, n {rate['n']}, GPU {rate['gpu_class']}")
        lines.append("")
    if report.get("probe"):
        lines += ["## D1 probe", "", "| Run | n | truncated | rate | max_tokens | D1 max_tokens |", "|---|---|---|---|---|---|"]
        for run, d1 in report["probe"]["runs"].items():
            lines.append(f"| {run} | {d1['n']} | {d1['truncated']} | {_fmt(d1['truncation_rate'])} | "
                         f"{_fmt(d1['max_tokens'])} | {_fmt(d1['d1_max_tokens'])} |")
        lines += ["", f"Canary (vision_report #4): {report['probe']['canary']['status']}.", ""]
    lines += ["Notes:", ""] + [f"- {note}" for note in report["notes"]] + [""]
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(prog="onboard.py", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    check = sub.add_parser("check", help="offline G1-G6 evaluation of finished MPP-1 shards")
    check.add_argument("dirs", nargs="+", help="MPP-1 shard directories (or run directories holding them)")
    check.add_argument("--config", required=True, help="protocols/mpp1.json used by the run")
    check.add_argument("--render-receipt", help="render_receipt.json of the screenshot rows (required for them)")
    check.add_argument("--gold", help="gold_selftest.json of the rows (G5)")
    check.add_argument("--parser-selftest", help="parser_selftest.json of the text fallback parser (G5)")
    check.add_argument("--probe", nargs="*", default=[], help="D1 perception_probe shard directories")
    check.add_argument("--out", required=True, help="output directory")
    check.add_argument("--allow-test-stamp", action="store_true",
                       help="accept a lab commit from KIT_LAB_COMMIT_STAMP records (local tests only)")
    check.add_argument("--allow-formula-tokens", action="store_true",
                       help="accept formula image tokens in the D1 canary (local tests only)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command != "check":
        parser.print_help(sys.stderr)
        return 2
    try:
        report = run_check(args)
    except OnboardError as exc:
        print(f"onboard: {exc}", file=sys.stderr)
        return 2
    for entry in report["runs"]:
        print(f"run {entry['run']}: harness_valid {str(entry['harness_valid']).lower()}")
        for gate, result in entry["gates"].items():
            first = (result["problems"] or [""])[0]
            print(f"  {gate} {result['status']:<4} {GATE_NAMES[gate]}  {first}"[:220].rstrip())
    print(f"harness_valid: {str(report['harness_valid']).lower()}; wrote {Path(args.out) / 'onboard_report.json'}")
    return 0 if report["harness_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
