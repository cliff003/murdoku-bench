"""Screenshot episodes: Murdoku Lab's native harness with fluent frames, a frame audit and a token audit.

run_episodes.py loads this module with --bench-module vision_bench. It exports the harness parser
p (murdoku_lab.evaluation.tools.p, which already has --asset-root) and a coroutine main(args) that
runs one screenshot puzzle through murdoku_lab.evaluation.tools.main. The harness itself is not
copied or changed; this module patches three names inside this process only:

- IllustratedMurdokuEnvironment.render_png renders every in-episode frame in the style of the rows'
  published screenshots (casebook_frames.frame_style(): KIT_FRAME_STYLE, default fluent). Fluent frames go
  through the kit's own pinned rasterizer (kit_raster: resvg-js 2.6.2, system fonts off, a sha-pinned DejaVu
  manifest). Casebook frames (Murdoku Bench v2) are drawn by Murdoku Lab's art commit in a separate process
  (casebook_frames.py, casebook_render.py) from the row's own case and theme and the scratchpad's placements
  and marks, with the Lab's bundled fonts; the preflight then requires the revision-0 frame to be the
  published image byte for byte. Text episodes never render images.
- tools.frame_message (imported by name at tools.py:7, so the patch goes on the tools module)
  stores each frame as OUT/<uid>.frame-NNN.png and logs it in OUT/<uid>.frames.jsonl.
- urllib.request.urlopen logs every /tokenize and /chat/completions call of an episode in
  OUT/<uid>.tokenize.jsonl. The harness counts tokens before every request (tools.py:154) but only
  warning events keep the count, so the log is the only per-turn record. When a /tokenize payload
  carries an image that no earlier audit covered, an extra /tokenize without any image part
  measures the image tokens exactly (a "tokenize_audit" line): image_tokens_measured =
  count_with_images - count_without_images. Chat templates such as Qwen3.5's |trim each message's
  rendered content, so whitespace at the edge of a message's text survives only next to an image;
  the audit therefore removes the edge whitespace of every image-carrying message from both counts
  (then a second extra /tokenize gives count_with_images; whitespace_tokens records the difference
  to the harness's count). The image-free and the image-carrying requests then render the same text.

Before the first episode, a preflight (once per process) sends the first puzzle's prompt with 0,
1, 2 and 4 images (published image and a fresh revision-0 render) to /tokenize and to
/chat/completions (max_tokens 1). It requires the two counts to agree, every request to return 200,
the revision-0 render to have the published image's size, and each step k_prev -> k (0->1, 1->2,
2->4) to add exactly the expected tokens of the added images (image_tokens.expected_tokens: the
model's own processor). The 0->1 step may also add the template whitespace offset s: the
tokens of the text's trailing whitespace that the template keeps before an image but drops from
text-only content (measured by _template_whitespace through /tokenize; s = 0 when the text has no
trailing whitespace, otherwise 0 or the tokens of that whitespace, never negative; recorded as
"whitespace" in the report). There is no other tolerance. The same
single expected_tokens call also covers the published size of every screenshot row of the shard
(INPUT, exported by run_shard.sh), the sizes all frames of the shard will have, so frames.jsonl and
the tokenize audits predict from the processor too. A frame of a size the preflight did not cover
is logged with predicted_tokens null and predicted_source "unknown" (vision_report.py #6 then
fails); the formula is recorded next to it for diagnosis only. The result goes to
OUT/../vision_preflight.json (= <shard>/attempts/vision_preflight.json); a failure ends the process
with exit status 1 before any episode runs.

At import, the module asserts that murdoku_lab is the pinned commit (lab_commit.py) and exits 1
otherwise: the patches rely on that commit's harness and renderer. A checkout without .git (local
tests) needs KIT_LAB_COMMIT_STAMP; see lab_commit.py.

Each call runs exactly one row (run_episodes.py gives every puzzle its own call). Rows whose
murdoku_view is not "board" (the S2 full-page screenshots) are not supported and are rejected here.

Opt-ins for the benchmark v2 pilot (msb-v2, MPP-1; see README.md). Each is inert when unset, and
then this module behaves exactly as before:
    KIT_RENDER_SCALE=S          frames and the revision-0 render use kit_raster.png_from_svg(svg, scale=S)
    KIT_VISION_IMAGE_AUDIT=0    no per-episode image-token audit (the extra image-free /tokenize);
                                the MPP-1 preflight (onboard.run_live) measures image tokens instead
    adopt_preflight(...)        called by mpp1_vision_bench only: hands in that preflight's result,
                                so the v1 preflight below does not run
    SERVE_MODE=api              a model behind a paid API (the Claude path): the preflight sends no
                                /chat/completions and only counts tokens, which is free (chat_requests: false
                                in its report; the API's usage is checked per request in requests.jsonl)

Files per episode, next to the harness outputs (summarize.py ignores them: their stem is not the
case id):
    <uid>.frames.jsonl        one "kit.frame/1" line per frame
    <uid>.frame-NNN.png       the frames, as sent to the model
    <uid>.tokenize.jsonl      one "kit.tokenize/1" line per HTTP call
    <uid>.vision_audit.json   "kit.vision-audit/1" totals
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import hashlib
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import casebook_frames
import image_tokens
import kit_raster
from lab_commit import assert_lab_commit

LAB = assert_lab_commit("vision_bench")

import murdoku_lab.environment.vision as lab_vision  # noqa: E402
from murdoku_lab.core.instance import Case  # noqa: E402
from murdoku_lab.core.theme import Theme, canonical_theme  # noqa: E402
from murdoku_lab.environment.state import Scratchpad  # noqa: E402
from murdoku_lab.evaluation import tools as base  # noqa: E402
from murdoku_lab.visual.art import board_svg  # noqa: E402
from murdoku_lab.visual.projection import public_observation  # noqa: E402

p = base.p
FRAME_STYLE = "fluent"
PREFLIGHT_IMAGES = (0, 1, 2, 4)
PREFLIGHT_FILE = "vision_preflight.json"
SLOW_TOKENIZE_SECONDS = 10.0

_AUDIT: contextvars.ContextVar = contextvars.ContextVar("vision_bench_audit", default=None)
_ORIGINAL = {}
_PREFLIGHT = {"done": False, "ok": False, "report": None, "path": None, "expected": {}, "source": None}
_PREFLIGHT_LOCK = {"loop": None, "lock": None}
_STYLE = re.compile(r'data-style="([^"]*)"')


# ----------------------------------------------------------------------------- helpers

def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _size_key(size):
    return f"{size[0]}x{size[1]}"


def _lookup(table, size):
    """Tokens for (w, h) in a table keyed by (w, h) tuples, [w, h] lists or "WxH" strings."""
    size = (int(size[0]), int(size[1]))
    for key in (size, _size_key(size)):
        if key in table:
            return int(table[key])
    return None


def _image_parts(messages):
    return [part for message in messages if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") == "image_url"]


def _strip_images(messages):
    stripped = copy.deepcopy(messages)
    for message in stripped:
        if isinstance(message.get("content"), list):
            message["content"] = [part for part in message["content"] if part.get("type") != "image_url"]
    return stripped


def _strip_text_edges(content, leading=True, trailing=True):
    """(copy of list content, characters removed) with the whitespace at the start and/or the end of
    the concatenation of its text parts removed. Image parts are untouched; a text part that the strip
    empties (whitespace only, e.g. a trailing "\\n" sent as its own part) is dropped rather than sent
    as "": an empty text part renders nothing in a template that iterates the parts (Qwen3.5, Gemma 3),
    so dropping it changes nothing there, and no empty part reaches the server.

    Why: chat templates such as Qwen3.5's render a message's parts and then |trim the result
    (Python str.strip). Whitespace next to an image placeholder survives that trim, while the same
    whitespace at an edge of text-only content does not, so "text\\n" + image and "text\\n" alone
    differ by the image tokens plus the tokens of "\\n". Without edge whitespace the two renderings
    differ by the image tokens only, whatever the template does with whitespace.
    """
    parts = copy.deepcopy(content)
    texts = [part for part in parts if part.get("type") == "text" and isinstance(part.get("text"), str)]
    removed, emptied = 0, set()
    for enabled, order, strip in ((leading, texts, str.lstrip), (trailing, texts[::-1], str.rstrip)):
        if not enabled:
            continue
        for part in order:
            kept = strip(part["text"])
            removed += len(part["text"]) - len(kept)
            if part["text"] and not kept:
                emptied.add(id(part))
            part["text"] = kept
            if kept:
                break
    return [part for part in parts if id(part) not in emptied], removed


def _trim_image_messages(messages):
    """(copy of messages, trimmed) where every message that carries an image has the edge whitespace of
    its text removed (_strip_text_edges); trimmed lists {"message": index, "chars": n} per changed
    message. The image-free copy of the result renders exactly like the result minus its images."""
    trimmed_messages, trimmed = copy.deepcopy(messages), []
    for index, message in enumerate(trimmed_messages):
        content = message.get("content")
        if not isinstance(content, list) or not any(part.get("type") == "image_url" for part in content):
            continue
        message["content"], removed = _strip_text_edges(content)
        if removed:
            trimmed.append({"message": index, "chars": removed})
    return trimmed_messages, trimmed


def _predicted(size):
    """(tokens, source) of one image from the preflight's table; (None, "unknown") when it is not there.

    The formula is used only when the token source itself is the formula (local tests,
    KIT_IMAGE_TOKENS_SOURCE=formula); with the processor a size outside the preflight's table is
    unknown rather than guessed.
    """
    source = _PREFLIGHT["source"]
    if source is None:  # no preflight in this process (unit tests): the configured source
        try:
            source = image_tokens.source()
        except image_tokens.ImageTokenError:
            source = "processor"
    if source == "formula":
        return image_tokens.formula_tokens(int(size[0]), int(size[1])), "formula"
    value = _lookup(_PREFLIGHT["expected"], size)
    if value is None:
        return None, "unknown"
    return value, source


def _raster_info():
    try:
        return kit_raster.raster_info()
    except Exception as exc:  # recorded, never fatal for the audit itself
        return {"error": repr(exc)[:500]}


RENDER_SCALE_ENV = "KIT_RENDER_SCALE"
IMAGE_AUDIT_ENV = "KIT_VISION_IMAGE_AUDIT"


def _render_scale():
    """The KIT_RENDER_SCALE zoom as a float, or None when unset (the default, unscaled render)."""
    value = os.environ.get(RENDER_SCALE_ENV, "")
    if not value.strip():
        return None
    return float(value)


def _png(svg):
    """kit_raster.png_from_svg(svg), with scale= only when KIT_RENDER_SCALE is set."""
    scale = _render_scale()
    if scale is None:
        return kit_raster.png_from_svg(svg)
    return kit_raster.png_from_svg(svg, scale=scale)


def _preflight_chat():
    """False for a model behind a paid API (SERVE_MODE=api): the preflight then only counts tokens."""
    return os.environ.get("SERVE_MODE") != "api"


def _image_audit_enabled():
    """False only with KIT_VISION_IMAGE_AUDIT=0 (MPP-1); any other value or unset keeps the audit."""
    return os.environ.get(IMAGE_AUDIT_ENV, "1") != "0"


# ----------------------------------------------------------------------------- per-episode audit

class _Audit:
    """Everything one episode logs. Calls within an episode are sequential; the lock is a guard."""

    def __init__(self, uid, out):
        self.uid = uid
        self.out = Path(out)
        self.lock = threading.Lock()
        self.seq = 0
        self.chat_calls = 0
        self.frames = 0
        self.tokenize_calls = 0
        self.tokenize_audits = 0
        self.tokenize_latencies = []
        self.render_seconds = 0.0
        self.covered = set()
        self.sizes = {}

    def path(self, suffix):
        return self.out / f"{self.uid}{suffix}"

    def _append(self, suffix, entry):
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.path(suffix), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def log_call(self, entry):
        with self.lock:
            self.seq += 1
            entry = {"schema": "kit.tokenize/1", "seq": self.seq, **entry}
            if entry["kind"] == "tokenize":
                self.tokenize_calls += 1
                self.tokenize_latencies.append(entry["latency_s"])
            elif entry["kind"] == "tokenize_audit":
                self.tokenize_audits += 1
            self._append(".tokenize.jsonl", entry)

    def image_size(self, url, digest):
        if digest not in self.sizes:
            self.sizes[digest] = image_tokens.png_size(image_tokens.data_url_bytes(url))
        return self.sizes[digest]

    def record_frame(self, environment, image_request, message):
        url = next(part["image_url"]["url"] for part in message["content"] if part.get("type") == "image_url")
        data = image_tokens.data_url_bytes(url)
        width, height = image_tokens.png_size(data)
        render = getattr(environment, "_kit_last_render", None) or {}
        with self.lock:
            self.frames += 1
            index = self.frames
            name = f"{self.uid}.frame-{index:03d}.png"
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / name).write_bytes(data)
            predicted, source = _predicted((width, height))
            self.render_seconds += render.get("seconds") or 0.0
            self._append(".frames.jsonl", {
                "schema": "kit.frame/1",
                "uid": self.uid,
                "index": index,
                "turn": self.chat_calls - 1,
                "revision": image_request.get("revision", 0),
                "scope": image_request.get("scope", "board"),
                "style": render.get("style") or casebook_frames.frame_style(),
                "svg_style": render.get("svg_style"),
                "png": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "width": width,
                "height": height,
                "predicted_tokens": predicted,
                "predicted_source": source,
                "formula_tokens": image_tokens.formula_tokens(width, height),
                "render_seconds": render.get("seconds"),
            })

    def summary(self):
        latencies = self.tokenize_latencies
        return {
            "schema": "kit.vision-audit/1",
            "uid": self.uid,
            "frames": self.frames,
            "chat_calls": self.chat_calls,
            "tokenize_calls": self.tokenize_calls,
            "tokenize_audits": self.tokenize_audits,
            "tokenize_max_latency_s": max(latencies) if latencies else None,
            "tokenize_over_10s": sum(value > SLOW_TOKENIZE_SECONDS for value in latencies),
            "render_seconds_total": round(self.render_seconds, 3),
            "lab": LAB,
            "raster": _raster_info(),
        }


# ----------------------------------------------------------------------------- patches

def _render_png(self, *, scope="full", style="art"):
    """Every frame in the shard's frame style; the harness's style is ignored.

    Fluent frames: the generator commit's SVG through the kit rasterizer. Casebook frames: the art commit's
    renderer in its own process, from the row's case and theme and this environment's scratchpad, with the
    arguments the environment's own observe() passes (revision, done, terminal, last event).
    """
    del style
    start = time.monotonic()
    if casebook_frames.frame_style() == "casebook":
        data, info = casebook_frames.render(self.record, self.pad, revision=len(self.events), done=self.done,
                                            terminal=self.visual_terminal,
                                            last_event=self.events[-1] if self.events else None, scope=scope)
        self._kit_last_render = {"style": "casebook", "svg_style": info.get("svg_style"),
                                 "seconds": round(time.monotonic() - start, 3)}
        return data
    svg = self.render_svg(scope=scope, style=FRAME_STYLE)
    data = _png(svg)
    match = _STYLE.search(svg)
    self._kit_last_render = {"style": FRAME_STYLE, "svg_style": match.group(1) if match else None,
                             "seconds": round(time.monotonic() - start, 3)}
    return data


def _audited_frame_message(environment, image_request):
    message = _ORIGINAL["frame_message"](environment, image_request)
    audit = _AUDIT.get()
    if audit is not None:
        audit.record_frame(environment, image_request, message)
    return message


class _Reply:
    """A fully read HTTP response that behaves like urlopen's for json.load and `with`."""

    def __init__(self, body, status, headers):
        self._buffer = io.BytesIO(body)
        self.status = status
        self.code = status
        self.headers = headers

    def read(self, *args):
        return self._buffer.read(*args)

    def getcode(self):
        return self.status

    def info(self):
        return self.headers

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _call_kind(url):
    path = url.split("?", 1)[0].rstrip("/")
    if path.endswith("/tokenize"):
        return "tokenize"
    if path.endswith("/chat/completions"):
        return "chat"
    return None


def _request_parts(url, args, kwargs):
    if isinstance(url, urllib.request.Request):
        full_url, data = url.full_url, url.data
    else:
        full_url, data = str(url), kwargs.get("data", args[0] if args else None)
    timeout = kwargs.get("timeout", args[1] if len(args) > 1 else None)
    return full_url, data, timeout


def _audit_count(full_url, body, timeout):
    """(status, count) of one /tokenize through the unpatched urlopen; raises on failure."""
    request = urllib.request.Request(full_url, data=body, headers={"Content-Type": "application/json"})
    with _ORIGINAL["urlopen"](request, timeout=timeout or 30) as reply:
        return reply.getcode(), json.load(reply)["count"]


def _image_audit(audit, full_url, payload, timeout, turn, count):
    """Measure the image tokens of a payload that carries an image not yet measured.

    image_tokens_measured = count_with_images - count_without_images, two /tokenize counts of the
    same messages with and without their image parts. The edge whitespace of every message that
    carries an image is removed from both first (_trim_image_messages): the chat template trims
    text-only content, so "text\\n" + image minus "text\\n" alone would count the "\\n" as image
    tokens. When no message has such whitespace, count_with_images is the harness's own /tokenize
    count (`count`) and only the image-free call is made; otherwise both calls are made and
    whitespace_tokens = count - count_with_images records the tokens of the removed whitespace (what
    the plain difference would have counted as image tokens under a trimming template).

    Returns (log entry, digests of the payload's images) or None when every image is covered.
    """
    images = []
    for part in _image_parts(payload.get("messages") or []):
        url = part.get("image_url", {}).get("url", "")
        images.append((url, hashlib.sha256(url.encode()).hexdigest()))
    if not images or all(digest in audit.covered for _, digest in images):
        return None
    digests = [digest for _, digest in images]
    trimmed_messages, trimmed = _trim_image_messages(payload["messages"])
    stripped = dict(payload, messages=_strip_images(trimmed_messages))
    body = json.dumps(stripped).encode()
    entry = {"kind": "tokenize_audit", "turn": turn, "status": None, "latency_s": None,
             "payload_bytes": len(body), "n_messages": len(stripped["messages"]), "n_images": 0,
             "error": None, "image_text_trimmed": trimmed, "count_with_images": None,
             "status_with_images": None, "count_without_images": None, "whitespace_tokens": None,
             "image_tokens_measured": None, "image_tokens_predicted": None, "image_sizes": None}
    try:
        sizes = [audit.image_size(url, digest) for url, digest in images]
        entry["image_sizes"] = [list(size) for size in sizes]
        predicted = [_predicted(size)[0] for size in sizes]
        if None in predicted:
            unknown = sorted({_size_key(size) for size, n in zip(sizes, predicted) if n is None})
            entry["error"] = f"no expected token count for {unknown} (not covered by the preflight)"
        else:
            entry["image_tokens_predicted"] = sum(predicted)
    except Exception as exc:
        entry["error"] = f"cannot read images: {exc!r}"[:500]
        return entry, digests
    start = time.monotonic()
    try:  # logged, never raised: the episode's own call already succeeded
        if trimmed:
            with_body = json.dumps(dict(payload, messages=trimmed_messages)).encode()
            entry["status_with_images"], entry["count_with_images"] = _audit_count(full_url, with_body, timeout)
        else:
            entry["status_with_images"], entry["count_with_images"] = 200, count
        entry["status"], entry["count_without_images"] = _audit_count(full_url, body, timeout)
    except Exception as exc:
        entry["status"] = getattr(exc, "code", None)
        entry["error"] = repr(exc)[:500]
    entry["latency_s"] = round(time.monotonic() - start, 4)
    if entry["count_with_images"] is not None and entry["count_without_images"] is not None:
        entry["image_tokens_measured"] = entry["count_with_images"] - entry["count_without_images"]
        entry["whitespace_tokens"] = count - entry["count_with_images"]
    return entry, digests


def _logged_urlopen(url, *args, **kwargs):
    audit = _AUDIT.get()
    full_url, data, timeout = _request_parts(url, args, kwargs)
    kind = _call_kind(full_url)
    if audit is None or kind is None:
        return _ORIGINAL["urlopen"](url, *args, **kwargs)
    try:
        payload = json.loads(data) if data else {}
    except ValueError:
        payload = {}
    messages = payload.get("messages") or []
    turn = audit.chat_calls
    entry = {"kind": kind, "turn": turn, "status": None, "latency_s": None,
             "payload_bytes": len(data or b""), "n_messages": len(messages),
             "n_images": len(_image_parts(messages)), "error": None}
    start = time.monotonic()
    try:
        reply = _ORIGINAL["urlopen"](url, *args, **kwargs)
        try:
            body = reply.read()
            status = reply.getcode()
            headers = getattr(reply, "headers", None)
        finally:
            reply.close()
    except Exception as exc:
        entry["latency_s"] = round(time.monotonic() - start, 4)
        entry["status"] = getattr(exc, "code", None)
        entry["error"] = repr(exc)[:500]
        if kind == "chat":
            audit.chat_calls += 1
        audit.log_call(entry)
        raise
    entry["latency_s"] = round(time.monotonic() - start, 4)
    entry["status"] = status
    try:
        parsed = json.loads(body)
    except ValueError as exc:
        parsed = None
        entry["error"] = f"response is not JSON: {exc}"[:500]
    if kind == "tokenize":
        entry["count"] = parsed.get("count") if isinstance(parsed, dict) else None
        audit.log_call(entry)
        if status == 200 and entry["count"] is not None and _image_audit_enabled():
            extra = _image_audit(audit, full_url, payload, timeout, turn, entry["count"])
            if extra is not None:
                extra, digests = extra
                if extra["image_tokens_measured"] is not None:
                    audit.covered.update(digests)
                audit.log_call(extra)
    else:
        parsed = parsed if isinstance(parsed, dict) else {}
        usage = parsed.get("usage") or {}
        choices = parsed.get("choices") or [{}]
        entry["prompt_tokens"] = usage.get("prompt_tokens")
        entry["completion_tokens"] = usage.get("completion_tokens")
        entry["finish_reason"] = choices[0].get("finish_reason")
        audit.chat_calls += 1
        audit.log_call(entry)
    return _Reply(body, status, headers)


def _unwrap(function):
    while hasattr(function, "_kit_vision_original"):
        function = function._kit_vision_original
    return function


def install():
    """Apply the three patches (idempotent; also safe if an earlier copy of this module patched)."""
    _ORIGINAL["frame_message"] = _unwrap(base.frame_message)
    _ORIGINAL["urlopen"] = _unwrap(urllib.request.urlopen)
    _ORIGINAL["render_png"] = _unwrap(lab_vision.IllustratedMurdokuEnvironment.render_png)
    _audited_frame_message._kit_vision_original = _ORIGINAL["frame_message"]
    _logged_urlopen._kit_vision_original = _ORIGINAL["urlopen"]
    _render_png._kit_vision_original = _ORIGINAL["render_png"]
    base.frame_message = _audited_frame_message
    urllib.request.urlopen = _logged_urlopen
    lab_vision.IllustratedMurdokuEnvironment.render_png = _render_png


def uninstall():
    """Restore the original names (tests)."""
    if _ORIGINAL:
        base.frame_message = _ORIGINAL["frame_message"]
        urllib.request.urlopen = _ORIGINAL["urlopen"]
        lab_vision.IllustratedMurdokuEnvironment.render_png = _ORIGINAL["render_png"]


install()


# ----------------------------------------------------------------------------- preflight

def _published_png(record, args):
    root = Path(args.asset_root or Path(args.input).parent)
    messages = base.model_inputs(record, asset_root=root)["messages"]
    parts = _image_parts(messages)
    if not parts:
        raise ValueError(f"{record['prompt_uid']}: a screenshot row needs an image")
    return parts[0]["image_url"]["url"], image_tokens.data_url_bytes(parts[0]["image_url"]["url"]), messages


def reference_size(record, args, published=None):
    """The size a revision-0 render must have. The published PNG's size. A full-page view would override it for
    S2 rows, whose published PNG is a full page while frames show only the board."""
    if published is None:
        published = _published_png(record, args)[1]
    return image_tokens.png_size(published)


def shard_sizes(args, errors):
    """Reference sizes of every screenshot row of the shard (INPUT, else this call's input)."""
    path = Path(os.environ.get("INPUT") or args.input)
    sizes = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = base.query_from_row(json.loads(line))
        if record.get("murdoku_observation", "text") != "vision" or record.get("murdoku_view", "board") != "board":
            continue
        try:
            sizes.add(tuple(int(x) for x in reference_size(record, args)))
        except Exception as exc:
            errors.append(f"{path.name}:{number} {record.get('prompt_uid')}: published image: {exc!r}"[:500])
    return sizes


def _revision0_png(record):
    if casebook_frames.frame_style() == "casebook":
        return casebook_frames.render(record)[0]
    case = Case.from_json(record["murdoku_case"])
    theme = Theme.from_json(record["murdoku_theme"]) if record.get("murdoku_theme") else canonical_theme(case)
    return _png(board_svg(public_observation(Scratchpad(case, theme)), style=FRAME_STYLE))


def _post(url, payload, timeout):
    """(status, JSON body, error) of one POST; errors are returned, not raised."""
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


async def _template_whitespace(endpoint, tokenize_url, args, texts, counts, image, trial_messages,
                               tokenize_body, errors):
    """The template whitespace offset s of the preflight's 0 -> 1 image step, measured by the server.

    The preflight appends its images after the text parts of the first user message. When that text
    ends with whitespace W, a template that trims text-only content (Qwen3.5: render_content(...)|trim)
    keeps W only when an image follows it, so the 0 -> 1 increase is the image tokens plus the tokens
    of W (for example 759 = 758 + 1 for "...label.\\n"). With core = the text without W:
        kept_without_images = count(text, 0 images) - count(core, 0 images)
        kept_with_images    = count(text, 1 image)  - count(core, 1 image)  (same image: its tokens cancel)
        trailing_tokens     = count(text) - count(core) by /tokenize in completion form
                              ({"model", "prompt", "add_special_tokens": false}, vLLM 0.31's
                              TokenizeCompletionRequest), the tokens of W itself
        offset s            = kept_with_images - kept_without_images
    Each "kept" must be 0 or trailing_tokens (the template keeps none or all of W), and the image may
    not make the template keep less of W (kept_with_images >= kept_without_images), so s is 0 or
    trailing_tokens: (0, 0) trims W everywhere (Gemma 3 trims every text part), (t, t) keeps it
    everywhere, (0, t) is the Qwen3.5 |trim. Anything else (a negative s included) is not explained by
    whitespace and fails the preflight. A text without trailing whitespace has s = 0 and needs
    no request. The core copy drops a text part that held only W (_strip_text_edges). The check of the 0 -> 1 step is then delta == image tokens + s, which is the same as
    count(core, 1 image) - count(core, 0 images) == image tokens: exact, no tolerance.
    """
    joined = "".join(part.get("text", "") for part in texts)
    core_joined = joined.rstrip()
    result = {"trailing": joined[len(core_joined):], "trailing_tokens": 0, "kept_without_images": 0,
              "kept_with_images": 0, "offset": 0, "measured": False, "counts": {}}
    if not result["trailing"]:
        return result
    result["measured"] = True
    core, _ = _strip_text_edges(texts, leading=False)
    requests = (
        ("core_0_images", tokenize_body(trial_messages(core, []))),
        ("core_1_image", tokenize_body(trial_messages(core, [image]))),
        ("text_prompt", {"model": endpoint["model"], "prompt": joined, "add_special_tokens": False}),
        ("core_prompt", {"model": endpoint["model"], "prompt": core_joined, "add_special_tokens": False}),
    )
    for name, body in requests:
        status, reply, error = await asyncio.to_thread(_post, tokenize_url, body, args.request_timeout)
        count = reply.get("count") if isinstance(reply, dict) else None
        result["counts"][name] = count
        if status != 200 or error or not isinstance(count, int):
            errors.append(f"template whitespace: /tokenize {name} status {status}: {error}"[:500])
    measured = result["counts"]
    if not all(isinstance(n, int) for n in measured.values()) or counts.get(0) is None or counts.get(1) is None:
        result.update(trailing_tokens=None, kept_without_images=None, kept_with_images=None, offset=None)
        return result
    raw = measured["text_prompt"] - measured["core_prompt"]
    without = counts[0] - measured["core_0_images"]
    with_image = counts[1] - measured["core_1_image"]
    result.update(trailing_tokens=raw, kept_without_images=without, kept_with_images=with_image,
                  offset=with_image - without)
    if without not in (0, raw) or with_image not in (0, raw) or with_image < without:
        errors.append(f"template whitespace {result['trailing']!r} is {raw} tokens, but the template keeps "
                      f"{without} of them without images and {with_image} with one image (expected 0 or {raw}, "
                      f"and no fewer with the image: offset 0 or {raw})")
        result["offset"] = None
    return result


async def preflight(args, record):
    """Check image token accounting and the frame renderer once, before any episode."""
    report = {"schema": "kit.vision-preflight/1", "ok": False, "uid": record["prompt_uid"],
              "started_at": _now(), "lab": LAB, "raster": _raster_info(), "expected_source": None,
              "expected_tokens": {}, "formula_tokens": {}, "formula_matches_processor": None,
              "rows": [], "whitespace": None, "render": {}, "errors": [], "chat_requests": _preflight_chat()}
    errors = report["errors"]
    endpoint = json.loads(Path(args.endpoint).read_text())
    try:
        pub_url, pub_png, messages = _published_png(record, args)
    except Exception as exc:
        errors.append(f"published image: {exc!r}"[:500])
        return report
    pub_size = image_tokens.png_size(pub_png)
    start = time.monotonic()
    try:
        r0_png = await asyncio.to_thread(_revision0_png, record)
    except Exception as exc:
        errors.append(f"revision-0 render failed: {exc!r}"[:500])
        return report
    r0_size = image_tokens.png_size(r0_png)
    reference = tuple(reference_size(record, args, pub_png))
    report["render"] = {"published_size": list(pub_size), "revision0_size": list(r0_size),
                        "reference_size": list(reference),
                        "published_sha256": hashlib.sha256(pub_png).hexdigest(),
                        "revision0_sha256": hashlib.sha256(r0_png).hexdigest(),
                        "seconds": round(time.monotonic() - start, 3)}
    if tuple(r0_size) != reference:
        errors.append(f"revision-0 render is {_size_key(r0_size)}, expected {_size_key(reference)}")
    report["render"]["frame_style"] = casebook_frames.frame_style()
    # A casebook frame comes from the commit and fonts that drew the published image, so revision 0 must be that
    # image exactly; a difference means another renderer, font set or theme, and frames would not match the row.
    if casebook_frames.frame_style() == "casebook":
        report["render"]["revision0_is_published"] = r0_png == pub_png
        if r0_png != pub_png:
            errors.append("casebook revision-0 render differs from the published image "
                          f"(sha256 {report['render']['revision0_sha256'][:12]} vs "
                          f"{report['render']['published_sha256'][:12]})")
    r0_url = "data:image/png;base64," + base64.b64encode(r0_png).decode("ascii")

    shard = await asyncio.to_thread(shard_sizes, args, errors)
    sizes = sorted({tuple(pub_size), tuple(r0_size)} | shard)
    report["shard_sizes"] = [_size_key(size) for size in sorted(shard)]
    expected = {}
    try:
        table, source = await asyncio.to_thread(image_tokens.expected_tokens, sizes)
        report["expected_source"] = source
        for size in sizes:
            value = _lookup(table, size)
            if value is None:
                errors.append(f"no expected token count for {_size_key(size)}")
            else:
                expected[size] = value
    except Exception as exc:
        errors.append(f"expected image tokens: {exc!r}"[:500])
    formula = {size: image_tokens.formula_tokens(*size) for size in sizes}
    report["expected_tokens"] = {_size_key(size): n for size, n in expected.items()}
    report["formula_tokens"] = {_size_key(size): n for size, n in formula.items()}
    report["expected_info"] = dict(image_tokens.LAST_INFO) if report["expected_source"] == "processor" else None
    if report["expected_source"] == "processor" and len(expected) == len(sizes):
        # Reported only: the processor is the source of truth, the formula a diagnostic.
        report["formula_mismatch"] = [_size_key(size) for size in sizes if expected[size] != formula[size]]
        report["formula_matches_processor"] = not report["formula_mismatch"]

    users = [i for i, m in enumerate(messages) if m.get("role") == "user" and isinstance(m.get("content"), list)]
    if not users:
        errors.append("no user message with content parts")
        return report
    texts = [part for part in messages[users[0]]["content"] if part.get("type") == "text"]
    tools = [{"type": "function", "function": schema} for schema in record["tool_schemas"]]
    kwargs = {"enable_thinking": args.thinking, "preserve_thinking": args.preserve_thinking}
    tokenize_url = endpoint["base_url"].removesuffix("/v1") + "/tokenize"
    chat_url = endpoint["base_url"] + "/chat/completions"
    cycle = [(pub_url, tuple(pub_size)), (r0_url, tuple(r0_size))]

    def trial_messages(text_parts, images):
        trial = copy.deepcopy(messages)
        trial[users[0]]["content"] = copy.deepcopy(text_parts) + [
            {"type": "image_url", "image_url": {"url": url}} for url, _ in images]
        return trial

    def tokenize_body(trial):
        return {"model": endpoint["model"], "messages": trial, "tools": tools,
                "add_generation_prompt": True, "chat_template_kwargs": kwargs}

    counts = {}
    for k in PREFLIGHT_IMAGES:
        images = [cycle[i % 2] for i in range(k)]
        trial = trial_messages(texts, images)
        chat = {"model": endpoint["model"], "messages": trial, "tools": tools, "tool_choice": "auto",
                "max_tokens": 1, "temperature": 0, "seed": args.seed, "chat_template_kwargs": kwargs}
        t_status, t_body, t_error = await asyncio.to_thread(_post, tokenize_url, tokenize_body(trial),
                                                            args.request_timeout)
        if _preflight_chat():
            c_status, c_body, c_error = await asyncio.to_thread(_post, chat_url, chat, args.request_timeout)
        else:
            c_status, c_body, c_error = t_status, None, None
        count = (t_body or {}).get("count") if isinstance(t_body, dict) else None
        prompt = ((c_body or {}).get("usage") or {}).get("prompt_tokens") if isinstance(c_body, dict) else None
        counts[k] = count
        report["rows"].append({"images": k, "image_sizes": [list(size) for _, size in images],
                               "tokenize_count": count, "prompt_tokens": prompt, "tokenize_status": t_status,
                               "status": c_status})
        for name, status, error in (("/tokenize", t_status, t_error), ("chat", c_status, c_error)):
            if status != 200 or error:
                errors.append(f"{k} images: {name} status {status}: {error}"[:500])
        if count is not None and prompt is not None and count != prompt:
            errors.append(f"{k} images: /tokenize count {count} != chat prompt_tokens {prompt}")

    whitespace = await _template_whitespace(endpoint, tokenize_url, args, texts, counts, cycle[0],
                                            trial_messages, tokenize_body, errors)
    report["whitespace"] = whitespace
    offset = whitespace["offset"]
    previous = None
    for row in report["rows"]:
        k = row["images"]
        if previous is None:  # the 0-image row: the base of the first step
            row.update(step_from=None, delta=None, image_tokens_added=None, whitespace_offset=None,
                       expected_delta=None)
            previous = k
            continue
        added = [tuple(size) for size in row["image_sizes"][previous:]]
        need = [expected.get(size) for size in added]
        image_added = sum(need) if None not in need else None
        step_offset = offset if previous == 0 else 0
        expected_delta = (image_added + step_offset
                          if image_added is not None and step_offset is not None else None)
        delta = (counts[k] - counts[previous]
                 if counts[k] is not None and counts[previous] is not None else None)
        row.update(step_from=previous, delta=delta, image_tokens_added=image_added,
                   whitespace_offset=step_offset, expected_delta=expected_delta)
        if delta is None or expected_delta is None or delta != expected_delta:
            errors.append(f"{previous} -> {k} images: token increase {delta} != expected {expected_delta} "
                          f"({image_added} image tokens + {step_offset} template whitespace)")
        previous = k
    if not errors:
        _PREFLIGHT["expected"] = dict(expected)
        _PREFLIGHT["source"] = report["expected_source"]
    report["ok"] = not errors
    return report


def _preflight_lock():
    loop = asyncio.get_running_loop()
    if _PREFLIGHT_LOCK["loop"] is not loop:
        _PREFLIGHT_LOCK.update(loop=loop, lock=asyncio.Lock())
    return _PREFLIGHT_LOCK["lock"]


def reset_preflight():
    """Forget the preflight result (tests; a process runs it once)."""
    _PREFLIGHT.update(done=False, ok=False, report=None, path=None, expected={}, source=None)


def adopt_preflight(report, path, expected, source):
    """Use another preflight's result (the MPP-1 one, onboard.run_live) instead of running preflight().

    expected: {(w, h): tokens} measured by that preflight; source: its token source ("measured").
    Called only by mpp1_vision_bench, never on the default path. _ensure_preflight then skips the
    v1 preflight, and a report whose "ok" is not True stops every episode as a failed v1 preflight would.
    """
    table = {}
    for size, n in dict(expected or {}).items():
        if isinstance(size, str):
            size = size.lower().split("x")
        table[(int(size[0]), int(size[1]))] = int(n)
    _PREFLIGHT.update(done=True, ok=bool((report or {}).get("ok")), report=report,
                      path=str(path) if path is not None else None, expected=table, source=source)


async def _ensure_preflight(args, record):
    async with _preflight_lock():
        if not _PREFLIGHT["done"]:
            path = Path(args.out).parent / PREFLIGHT_FILE
            try:
                report = await preflight(args, record)
            except Exception as exc:  # a bug or an unreadable endpoint file: still fatal
                report = {"schema": "kit.vision-preflight/1", "ok": False, "uid": record.get("prompt_uid"),
                          "lab": LAB, "errors": [f"preflight crashed: {exc!r}"[:500]]}
            report["finished_at"] = _now()
            _write_json(path, report)
            _PREFLIGHT.update(done=True, ok=bool(report["ok"]), report=report, path=str(path))
        if not _PREFLIGHT["ok"]:
            errors = (_PREFLIGHT["report"] or {}).get("errors") or ["unknown"]
            raise SystemExit(f"vision_bench: preflight failed ({len(errors)} problems, first: {errors[0]}); "
                             f"see {_PREFLIGHT['path']}")


# ----------------------------------------------------------------------------- entry point

async def main(args):
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("vision_bench runs one puzzle per call; use run_episodes.py")
    record = base.query_from_row(rows[0])
    if record.get("murdoku_observation", "text") != "vision":
        raise ValueError(f"{record.get('prompt_uid')}: vision_bench runs screenshot rows only "
                         "(murdoku_observation == 'vision'); text rows use the default harness")
    if record.get("murdoku_view", "board") != "board":
        raise ValueError("S2 rows are not supported")
    await _ensure_preflight(args, record)
    audit = _Audit(record["prompt_uid"], Path(args.out))
    token = _AUDIT.set(audit)
    try:
        await base.main(args)
    finally:
        _AUDIT.reset(token)
        _write_json(audit.path(".vision_audit.json"), audit.summary())
