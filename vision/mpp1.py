"""MPP-1: the request/response layer of the Murdoku screenshot benchmark v2 (msb-v2).

MPP-1 is opt-in. Nothing here runs unless a bench entry module (mpp1_vision_bench, mpp1_text_bench)
calls make_bench(...) and the job sets KIT_PROTOCOL=mpp1 and KIT_PROTOCOL_CONFIG=<protocols/mpp1.json>.
Importing this module has no side effect: it does not touch urllib, the lab or agent-horizon.
Standard library only (Python 3.9+); lab and agent-horizon names are imported inside install().

What the layer does for every episode (an EpisodeState in a context variable marks the episode):

- History: every earlier assistant message loses its reasoning (all models, no exceptions).
  Text tool calls the kit executed (fallback calls) are sent back as the text the model wrote, and
  their results as one user message "Tool result: ...". Feedback for a rejected text call or for a
  call that appeared only in the reasoning replaces the harness's "No native tool call" message.
  The prompt_v2 addendum is inserted once into the system message, right after the row's own text.
- Responses: the kit splits think tags itself (text_calls.split_think_text). Native tool calls win;
  without them, calls written in the answer in the schema-call-literal/1 grammar
  (text_calls.extract_calls) become synthetic native calls (ids mpp1fb_<turn>_<k>). A call found
  only in the reasoning is counted (call_in_reasoning) and never executed.
- Budgets: an action budget (action_factor x turns tool calls per episode, native and fallback).
  When it is used up, the next /tokenize answers STOP_COUNT, so the harness's own clearing path
  ends the episode with env.finalize (scored like a turn limit); finalize_record relabels it
  "action_limit".
- Context clearing in reference units (msb-ref/1, a tokenizer-independent byte count plus the Qwen
  image formula): /tokenize returns the reference count, unless the model's own count passes
  context - tokens_per_turn, then the larger of the two (a physical clear). max_tokens is clamped
  to what the model's own context still holds.
- Sampling and chat_template_kwargs are verified on every chat request against the config.
- Environment: for screenshot rows with static frames, murdoku(action="board") returns the
  model's placements and marks as text and never a new image. Text rows get the format precheck
  (validate_tool_action) before every murdoku call, as screenshot rows already have.
- CPU pinning: each concurrent episode's Python tool subprocesses run on one CPU when the machine
  has enough CPUs: the subprocess argv is prefixed with "taskset -c <cpu>" (no preexec_fn, which is
  unsafe in a process with threads); without taskset, os.sched_setaffinity(pid) right after the
  spawn ("sched_setaffinity_after_spawn"). The method is recorded in the protocol card.

Request chain while installed: harness -> mpp1 -> request filter -> vision_bench logger -> network.
Without an EpisodeState every request passes through untouched (preflights, probes).

Files per episode, next to the harness outputs (their stems are not the case id, so summarize.py
and vision_report.py skip them):
    <uid>.mpp1.jsonl   one "kit.mpp1-event/1" line per /tokenize and per chat request
    <uid>.mpp1.json    "kit.mpp1-episode/1" totals
and per shard: OUT/protocol_card.json ("kit.protocol-card/1") and OUT/attempts/mpp1_preflight.json.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import copy
import hashlib
import importlib
import inspect
import io
import json
import math
import os
import platform
import re
import struct
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL = "mpp1"
CARD_SCHEMA = "kit.protocol-card/1"
CONFIG_SCHEMA = "kit.protocol/1"
EVENT_SCHEMA = "kit.mpp1-event/1"
EPISODE_SCHEMA = "kit.mpp1-episode/1"
PREFLIGHT_SCHEMA = "kit.mpp1-preflight/1"
REF_NAME = "msb-ref/1"
STOP_COUNT = 10 ** 9
CHAT_MARGIN = 512  # the harness keeps 512 tokens of headroom (evaluation/tools.py:217)
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
SAMPLING_ENV = {"temperature": "TEMPERATURE", "top_p": "TOP_P", "top_k": "TOP_K", "min_p": "MIN_P",
                "presence_penalty": "PRESENCE_PENALTY", "repetition_penalty": "REPETITION_PENALTY"}
IMAGE_KEYS = ("patch_size", "merge_size", "min_pixels", "max_pixels", "boundary_tokens")
BUDGET_KEYS = ("turns_allowed", "action_factor", "tokens_per_turn", "generation_limit", "context",
               "clear_trigger", "clear_target", "wall_cap_seconds", "request_timeout", "max_parallel")
FALLBACK_ID = "mpp1fb_{turn}_{k}"
PREFLIGHT_FILE = "mpp1_preflight.json"
CARD_FILE = "protocol_card.json"
HEX40 = re.compile(r"[0-9a-f]{40}")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
NO_CALL_ERROR = "No native tool call provided"
PINNING_METHODS = ("taskset",)


class ProtocolError(RuntimeError):
    """A protocol or configuration fault (never a model failure)."""


_STATE: contextvars.ContextVar = contextvars.ContextVar("mpp1_episode", default=None)
_CPU: contextvars.ContextVar = contextvars.ContextVar("mpp1_cpu", default=None)
_INSTALLED = {}
_CPU_POOL = {"method": None, "slots": [], "free": [], "reason": None, "model": None, "taskset": None,
             "lock": threading.Lock()}
_SETUP = {"done": False, "error": None, "config": None, "loop": None, "lock": None}
_TC = None  # the text_calls module; tests may set a stand-in


# ----------------------------------------------------------------------------- small helpers

def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)



def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path, payload, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=indent) + "\n", encoding="utf-8")
    tmp.replace(path)


def _text_calls():
    """The kit's text_calls module (imported on first use)."""
    global _TC
    if _TC is None:
        _TC = importlib.import_module("text_calls")
    return _TC


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _png_size(data):
    if data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ProtocolError("image part is not a PNG")
    return struct.unpack(">II", data[16:24])


def _data_url_bytes(url):
    head, sep, payload = str(url).partition(",")
    if not sep or not head.startswith("data:image/") or not head.endswith(";base64"):
        raise ProtocolError(f"image part is not a base64 data URL: {str(url)[:60]!r}")
    return base64.b64decode(payload)


def _image_parts(messages):
    return [part for message in messages if isinstance(message.get("content"), list)
            for part in message["content"] if isinstance(part, dict) and part.get("type") == "image_url"]


def _query(row):
    return row.get("query", row) if isinstance(row, dict) else {}


def _msb(row):
    """The row's msb field (the row's own, else its query's)."""
    if not isinstance(row, dict):
        return {}
    value = row.get("msb")
    if value is None:
        value = _query(row).get("msb")
    return value if isinstance(value, dict) else {}


# ----------------------------------------------------------------------------- config

def _require(condition, problems, message):
    if not condition:
        problems.append(message)


def validate_config(config, *, allow_unfrozen=False):
    """Problems of a protocol config (list of strings; [] = valid)."""
    problems = []
    if not isinstance(config, dict):
        return ["config is not a JSON object"]
    _require(config.get("schema") == CONFIG_SCHEMA, problems, f"schema must be {CONFIG_SCHEMA}")
    _require(config.get("protocol") == PROTOCOL, problems, f"protocol must be {PROTOCOL}")
    for key in ("bench_version", "prompt_version"):
        _require(isinstance(config.get(key), str) and config.get(key), problems, f"{key} must be a non-empty string")
    _require(config.get("frames") == "static", problems, "frames must be static (the only frame policy MPP-1 implements)")
    budgets = config.get("budgets")
    if not isinstance(budgets, dict):
        problems.append("budgets must be an object")
    else:
        for key in BUDGET_KEYS:
            if key not in budgets:
                problems.append(f"budgets.{key} missing")
        turns = budgets.get("turns_allowed")
        _require(isinstance(turns, list) and turns and all(type(t) is int and t > 0 for t in turns), problems,
                 "budgets.turns_allowed must be a non-empty list of positive integers")
        for key in BUDGET_KEYS[1:]:
            if key in budgets:
                _require(type(budgets[key]) is int and budgets[key] > 0, problems, f"budgets.{key} must be a positive integer")
        if all(type(budgets.get(k)) is int for k in ("clear_target", "clear_trigger", "context", "tokens_per_turn")):
            _require(0 < budgets["clear_target"] < budgets["clear_trigger"] < budgets["context"], problems,
                     "budgets need clear_target < clear_trigger < context")
            _require(budgets["tokens_per_turn"] < budgets["context"], problems, "budgets need tokens_per_turn < context")
    _require(isinstance(config.get("context_feedback"), bool), problems, "context_feedback must be a boolean")
    _require(_number(config.get("python_timeout")) and 0 < config.get("python_timeout") <= 300, problems,
             "python_timeout must be a number in (0, 300]")
    unit = config.get("reference_unit")
    if not isinstance(unit, dict):
        problems.append("reference_unit must be an object")
    else:
        _require(unit.get("name") == REF_NAME, problems, f"reference_unit.name must be {REF_NAME}")
        bpu = unit.get("bytes_per_unit")
        if bpu is None:
            _require(allow_unfrozen, problems, "reference_unit.bytes_per_unit is null (not calibrated yet); "
                                               "MPP-1 refuses to run until it is frozen")
        else:
            _require(_number(bpu) and bpu > 0, problems, "reference_unit.bytes_per_unit must be a positive number")
        image = unit.get("image")
        _require(isinstance(image, dict) and all(type(image.get(k)) is int and image.get(k) >= 0 for k in IMAGE_KEYS)
                 and image.get("patch_size", 0) > 0 and image.get("merge_size", 0) > 0, problems,
                 f"reference_unit.image must give integers {', '.join(IMAGE_KEYS)}")
    history = config.get("history")
    _require(isinstance(history, dict) and history.get("strip_reasoning") is True
             and history.get("exceptions") == [], problems,
             "history must be {strip_reasoning: true, exceptions: []} (no exceptions in this protocol)")
    tags = config.get("think_tags")
    _require(isinstance(tags, list) and tags and all(isinstance(t, list) and len(t) == 2 and all(
        isinstance(x, str) and x for x in t) for t in tags), problems, "think_tags must be a list of [open, close] pairs")
    _require(isinstance(config.get("fallback"), dict) and config["fallback"].get("grammar") == "schema-call-literal/1",
             problems, "fallback.grammar must be schema-call-literal/1")
    render = config.get("render")
    _require(isinstance(render, dict) and isinstance(render.get("style"), str) and _number(render.get("scale_s"))
             and 0 < render["scale_s"] <= 4, problems, "render must give style and scale_s in (0, 4]")
    seeds = config.get("seeds")
    _require(isinstance(seeds, list) and seeds and all(type(s) is int for s in seeds), problems,
             "seeds must be a non-empty list of integers")
    pinning = config.get("cpu_pinning")
    _require(isinstance(pinning, dict) and isinstance(pinning.get("enabled"), bool)
             and pinning.get("method") in PINNING_METHODS and type(pinning.get("reserve_cpus")) is int
             and pinning["reserve_cpus"] >= 0, problems,
             "cpu_pinning must be {enabled: bool, method: taskset, reserve_cpus: int >= 0}")
    sampling = config.get("sampling")
    if not isinstance(sampling, dict) or not isinstance(sampling.get("default"), dict) \
            or not isinstance(sampling.get("models"), dict):
        problems.append("sampling must hold default and models")
    else:
        entries = [("sampling.default", sampling["default"])]
        entries += [(f"sampling.models[{key!r}]", value) for key, value in sampling["models"].items()]
        for name, entry in entries:
            if not isinstance(entry, dict):
                problems.append(f"{name} must be an object")
                continue
            for key in SAMPLING_KEYS:
                _require(_number(entry.get(key)), problems, f"{name}.{key} must be a number")
            _require(type(entry.get("top_k")) is int, problems, f"{name}.top_k must be an integer")
            _require(isinstance(entry.get("source"), str) and entry.get("source"), problems,
                     f"{name}.source must say where the values come from")
        for key in sampling["models"]:
            model, sep, revision = str(key).rpartition("@")
            _require(sep and model and HEX40.fullmatch(revision), problems,
                     f"sampling.models key {key!r} must be model@<40-hex revision>")
    prompt = config.get("prompt_v2")
    if not isinstance(prompt, dict):
        problems.append("prompt_v2 must be an object")
    else:
        addendum = prompt.get("system_addendum")
        _require(isinstance(addendum, str) and "{turns}" in addendum and "{actions}" in addendum, problems,
                 "prompt_v2.system_addendum must be text with {turns} and {actions}")
        feedback = prompt.get("feedback")
        for key in ("fallback_rejected", "call_in_reasoning"):
            entry = feedback.get(key) if isinstance(feedback, dict) else None
            _require(isinstance(entry, dict) and isinstance(entry.get("error"), str) and isinstance(entry.get("hint"), str),
                     problems, f"prompt_v2.feedback.{key} must give error and hint")
        if isinstance(feedback, dict) and isinstance(feedback.get("fallback_rejected"), dict):
            _require("{reason}" in str(feedback["fallback_rejected"].get("error")), problems,
                     "prompt_v2.feedback.fallback_rejected.error must contain {reason}")
    audit = config.get("pause_audit")
    _require(isinstance(audit, dict) and all(_number(v) for v in audit.values()), problems,
             "pause_audit must map names to numbers")
    return problems


def load_config(path, *, allow_unfrozen=False):
    """The protocol config at path, validated, with "_sha256" (sha256 of the file's bytes) added."""
    data = Path(path).read_bytes()
    try:
        config = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise ProtocolError(f"{path}: not JSON: {exc}") from exc
    problems = validate_config(config, allow_unfrozen=allow_unfrozen)
    if problems:
        raise ProtocolError(f"{path}: {len(problems)} problems: " + "; ".join(problems))
    config["_sha256"] = hashlib.sha256(data).hexdigest()
    return config


def sampling_for(config, model, revision):
    """The six sampling values and their source: the entry "model@revision", else the default."""
    models = config["sampling"]["models"]
    entry = models.get(f"{model}@{revision}")
    if entry is None:
        entry = config["sampling"]["default"]
    out = {key: entry[key] for key in SAMPLING_KEYS}
    out["source"] = entry["source"]
    return out


def _env_value(key, value):
    return str(int(value)) if key == "top_k" else str(float(value))


def sampling_env(config, model, revision):
    """The run_shard.sh sampling variables for this model (strings)."""
    values = sampling_for(config, model, revision)
    return {SAMPLING_ENV[key]: _env_value(key, values[key]) for key in SAMPLING_KEYS}


def actual_budgets(config, turns):
    """The config budgets with the run's turns and its action budget."""
    budgets = config["budgets"]
    if turns not in budgets["turns_allowed"]:
        raise ProtocolError(f"turns {turns} not in {budgets['turns_allowed']}")
    out = {key: value for key, value in budgets.items() if key != "turns_allowed"}
    out["turns"] = int(turns)
    out["actions"] = int(budgets["action_factor"]) * int(turns)
    return out


# ----------------------------------------------------------------------------- check_args

def _float_equal(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def _rows_of(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check_args(config, args, environ, *, view):
    """Every reason this job may not run under MPP-1 (fatal before the first episode); [] = ok."""
    problems = []
    environ = os.environ if environ is None else environ
    budgets = config["budgets"]
    if environ.get("KIT_PROTOCOL") != PROTOCOL:
        problems.append(f"KIT_PROTOCOL is {environ.get('KIT_PROTOCOL')!r}, not {PROTOCOL!r}")
    if config.get("protocol") != PROTOCOL:
        problems.append(f"config protocol is {config.get('protocol')!r}, not {PROTOCOL!r}")
    if view not in ("vision", "text"):
        problems.append(f"view {view!r} is not vision or text")
    if getattr(args, "turns", None) not in budgets["turns_allowed"]:
        problems.append(f"--turns {getattr(args, 'turns', None)} not in {budgets['turns_allowed']}")
    for arg, key in (("tokens", "tokens_per_turn"), ("context", "context"), ("clear_trigger", "clear_trigger"),
                     ("clear_target", "clear_target"), ("generation_limit", "generation_limit"),
                     ("request_timeout", "request_timeout")):
        if getattr(args, arg, None) != budgets[key]:
            problems.append(f"--{arg.replace('_', '-')} {getattr(args, arg, None)} != config {key} {budgets[key]}")
    if not _float_equal(getattr(args, "python_timeout", None), config["python_timeout"]):
        problems.append(f"--python-timeout {getattr(args, 'python_timeout', None)} != config {config['python_timeout']}")
    for flag, wanted in (("context_clear", True), ("thinking", True), ("preserve_thinking", False),
                         ("workspace", True), ("keep_input_protocol", True)):
        if bool(getattr(args, flag, None)) is not wanted:
            problems.append(f"--{flag.replace('_', '-')} must be {'on' if wanted else 'off'}")
    if bool(getattr(args, "context_feedback", None)) is not config["context_feedback"]:
        problems.append(f"--context-feedback must be {'on' if config['context_feedback'] else 'off'}")
    model, revision = environ.get("MODEL", ""), environ.get("REVISION", "")
    if not model:
        problems.append("MODEL is empty")
    if not HEX40.fullmatch(revision or ""):
        problems.append(f"REVISION {revision!r} is not a 40-hex commit")
    wanted = sampling_for(config, model, revision)
    for key in SAMPLING_KEYS:
        if not _float_equal(getattr(args, key, None), wanted[key]):
            problems.append(f"--{key.replace('_', '-')} {getattr(args, key, None)} != {wanted[key]} ({wanted['source']})")
    if getattr(args, "seed", None) not in config["seeds"]:
        problems.append(f"--seed {getattr(args, 'seed', None)} not in {config['seeds']}")
    if not _float_equal(environ.get("EPISODE_TIMEOUT"), budgets["wall_cap_seconds"]):
        problems.append(f"EPISODE_TIMEOUT {environ.get('EPISODE_TIMEOUT')!r} != wall cap {budgets['wall_cap_seconds']}")
    try:
        parallel = int(environ.get("PARALLEL", ""))
        if parallel < 1 or parallel > budgets["max_parallel"]:
            problems.append(f"PARALLEL {parallel} not in 1..{budgets['max_parallel']}")
    except ValueError:
        problems.append(f"PARALLEL {environ.get('PARALLEL')!r} is not an integer")
    if environ.get("REQUEST_FILTER") is None:
        problems.append("REQUEST_FILTER is unset; MPP-1 needs the adapter named explicitly (none, mistral_think, ...)")
    if view == "vision":
        scale = config["render"]["scale_s"]
        if not _float_equal(environ.get("KIT_RENDER_SCALE"), scale):
            problems.append(f"KIT_RENDER_SCALE {environ.get('KIT_RENDER_SCALE')!r} != config scale {scale}")
        if environ.get("KIT_VISION_IMAGE_AUDIT") != "0":
            problems.append("KIT_VISION_IMAGE_AUDIT must be 0 (the MPP-1 preflight measures image tokens)")
        source = environ.get("INPUT") or getattr(args, "input", None)
        try:
            rows = _rows_of(source)
            bad = [_query(r).get("prompt_uid") for r in rows if not _float_equal(_msb(r).get("scale_s"), scale)]
            if bad:
                problems.append(f"{len(bad)} rows do not carry msb.scale_s == {scale} (first: {bad[0]})")
            content = {_msb(r).get("receipt_content_sha256") for r in rows}
            if None in content or len(content) != 1:
                problems.append("rows must carry one msb.receipt_content_sha256 (re-render with render_pool.py); "
                                f"found {sorted(str(c) for c in content)[:3]}")
        except (OSError, TypeError, ValueError) as exc:
            problems.append(f"cannot read the rows of {source!r}: {exc!r}"[:300])
    return problems


# ----------------------------------------------------------------------------- reference unit

def _text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content
                       if isinstance(part, dict) and part.get("type") == "text")
    return str(content)


def _norm_message(message):
    out = {"role": message.get("role"), "content": _text_of(message.get("content"))}
    calls = message.get("tool_calls")
    if calls:
        normed = []
        for call in calls:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                    arguments = parsed if isinstance(parsed, dict) else arguments
                except ValueError:
                    pass
            normed.append({"name": function.get("name"), "arguments": arguments})
        out["tool_calls"] = normed
    return out


def canonical_ref_text(messages, tools):
    """The canonical text the reference unit counts (ids, reasoning and private keys dropped)."""
    return canonical_json({"messages": [_norm_message(m) for m in messages or []], "tools": tools or []})


def ref_image_tokens(width, height, config):
    """Reference tokens of one image: Qwen's smart_resize with the config's frozen image dict."""
    image = config["reference_unit"]["image"]
    factor = image["patch_size"] * image["merge_size"]
    w_bar = max(factor, round(width / factor) * factor)
    h_bar = max(factor, round(height / factor) * factor)
    if h_bar * w_bar > image["max_pixels"]:
        beta = math.sqrt((height * width) / image["max_pixels"])
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < image["min_pixels"]:
        beta = math.sqrt(image["min_pixels"] / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return (h_bar // factor) * (w_bar // factor) + image["boundary_tokens"]


def ref_units(messages, tools, config):
    """msb-ref/1 units of a request: ceil(canonical bytes / R) + the reference tokens of every image."""
    per_unit = config["reference_unit"]["bytes_per_unit"]
    if per_unit is None:
        raise ProtocolError("reference_unit.bytes_per_unit is null (not calibrated)")
    text = canonical_ref_text(messages, tools).encode("utf-8")
    images = 0
    for part in _image_parts(messages or []):
        width, height = _png_size(_data_url_bytes((part.get("image_url") or {}).get("url", "")))
        images += ref_image_tokens(int(width), int(height), config)
    return int(math.ceil(len(text) / float(per_unit))) + images


def ref_unit_sha(config):
    unit = config["reference_unit"]
    return _sha256_text(canonical_json({"name": REF_NAME, "bytes_per_unit": unit["bytes_per_unit"],
                                        "image": unit["image"]}))


# ----------------------------------------------------------------------------- episode state

def _new_counters():
    return {"chat_turns": 0, "tokenize_calls": 0, "http_errors": 0, "native_calls": 0, "fallback_calls": 0,
            "fallback_rejected": 0, "fallback_ignored_native_present": 0, "call_in_reasoning": 0,
            "dropped_action_budget": 0, "empty_content_with_reasoning": 0, "turns_native": 0,
            "turns_fallback": 0, "turns_no_call": 0, "max_tokens_clamped": 0, "forced_physical": 0,
            "forced_stop": 0, "think_kinds": {"none": 0, "closed": 0, "unclosed": 0}, "near_misses": {},
            "finish_reasons": {}, "feedback": {}, "addendum_positions": {}}


class EpisodeState:
    """Everything MPP-1 tracks for one episode. One episode's requests are sequential; the lock is a guard."""

    def __init__(self, uid, view, *, turns_limit, action_budget, system_prompt, schemas, log_path=None,
                 config_sha256=None):
        self.uid = uid
        self.view = view
        self.turns_limit = int(turns_limit)
        self.action_budget = int(action_budget)
        self.actions_used = 0
        self.turn = 0
        self.stop_reason = None
        self.system_prompt = system_prompt if isinstance(system_prompt, str) else _text_of(system_prompt)
        self.schemas = list(schemas or [])
        self.counters = _new_counters()
        self.log_path = Path(log_path) if log_path else None
        self.config_sha256 = config_sha256
        self.first_image_sha256 = None
        self.cpu = {"slot": None, "cpu": None, "model": None, "method": None}
        self.first_tokenize = {}  # harness turn -> the first tokenize event of that turn
        self.model_counts = {}  # sha256 of rewritten messages + tools -> the model's own count
        self.lock = threading.Lock()

    def log(self, entry):
        entry = {"schema": EVENT_SCHEMA, **entry}
        if self.log_path is None:
            return entry
        with self.lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
        return entry


def _bump(table, key, n=1):
    table[key] = table.get(key, 0) + n


# ----------------------------------------------------------------------------- feedback and responses

def _feedback(config, name, reason=None):
    entry = dict(config["prompt_v2"]["feedback"][name])
    if reason is not None:
        entry["error"] = entry["error"].replace("{reason}", str(reason))
    return entry


def _tags(config):
    return tuple(tuple(pair) for pair in config["think_tags"])


def process_response(message, state, config):
    """(message for the harness, turn log) of one chat response under MPP-1. Mutates state's counters."""
    tc = _text_calls()
    message = dict(message or {})
    turn = state.turn
    raw_content = message.get("content")
    raw_content = raw_content if isinstance(raw_content, str) else _text_of(raw_content)
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    split = tc.split_think_text(raw_content, reasoning, tags=_tags(config))
    content, reasoning, kind = split["content"] or "", split["reasoning"] or "", split["kind"]
    message["content"] = content
    message["reasoning"] = reasoning or None
    message.pop("reasoning_content", None)
    native = list(message.get("tool_calls") or [])
    log = {"turn": turn, "think_kind": kind, "content_chars_raw": len(raw_content or ""),
           "content_chars": len(content), "native_calls": 0, "fallback_calls": 0, "fallback_rejected": [],
           "fallback_ignored_native_present": 0, "call_in_reasoning": 0, "near_misses": {},
           "dropped_action_budget": 0, "feedback": None}
    fallback_ids, feedback = [], None
    if native:
        calls = native
        ignored = tc.extract_calls(content, state.schemas)["calls"] if content else []
        log["fallback_ignored_native_present"] = len(ignored)
        synthetic = False
    else:
        found = tc.extract_calls(content, state.schemas) if content else {"calls": [], "rejected": [], "near_misses": {}}
        log["near_misses"] = dict(found.get("near_misses") or {})
        log["fallback_rejected"] = [{"reason": r.get("reason"), "literal": str(r.get("literal", ""))[:200]}
                                    for r in found.get("rejected") or []]
        calls = [{"id": FALLBACK_ID.format(turn=turn, k=k), "type": "function",
                  "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                 for k, c in enumerate(found.get("calls") or [])]
        synthetic = True
        if not calls and found.get("rejected"):
            feedback = ("fallback_rejected", _feedback(config, "fallback_rejected", found["rejected"][0].get("reason")))
        elif not calls and not found.get("rejected") and reasoning:
            hidden = tc.extract_calls(reasoning, state.schemas)["calls"]
            if hidden:
                log["call_in_reasoning"] = len(hidden)
                feedback = ("call_in_reasoning", _feedback(config, "call_in_reasoning"))
    remaining = max(0, state.action_budget - state.actions_used)
    kept, dropped = calls[:remaining], calls[remaining:]
    log["dropped_action_budget"] = len(dropped)
    state.actions_used += len(kept)
    if state.actions_used >= state.action_budget:
        state.stop_reason = "action_limit"
    if synthetic:
        log["fallback_calls"] = len(kept)
        fallback_ids = [call["id"] for call in kept]
        if kept:
            message["tool_calls"] = kept
        else:
            message.pop("tool_calls", None)
    else:
        log["native_calls"] = len(kept)
        message["tool_calls"] = kept
    if feedback:
        log["feedback"] = feedback[0]
    log["empty_content_with_reasoning"] = bool(not native and not content.strip() and reasoning.strip())
    log["actions_used"] = state.actions_used
    log["action_budget"] = state.action_budget
    message["_mpp1"] = {"turn": turn, "fallback_ids": fallback_ids, "feedback": feedback[1] if feedback else None}
    # counters
    c = state.counters
    c["chat_turns"] += 1
    _bump(c["think_kinds"], kind)
    c["native_calls"] += log["native_calls"]
    c["fallback_calls"] += log["fallback_calls"]
    c["fallback_rejected"] += len(log["fallback_rejected"])
    c["fallback_ignored_native_present"] += log["fallback_ignored_native_present"]
    c["call_in_reasoning"] += log["call_in_reasoning"]
    c["dropped_action_budget"] += log["dropped_action_budget"]
    c["empty_content_with_reasoning"] += int(log["empty_content_with_reasoning"])
    for key, n in log["near_misses"].items():
        _bump(c["near_misses"], key, n)
    if log["native_calls"]:
        c["turns_native"] += 1
    elif log["fallback_calls"]:
        c["turns_fallback"] += 1
    else:
        c["turns_no_call"] += 1
    if feedback:
        _bump(c["feedback"], feedback[0])
    state.turn = turn + 1
    return message, log


# ----------------------------------------------------------------------------- history rewrite

def _addendum(state, config):
    text = config["prompt_v2"]["system_addendum"]
    text = text.replace("{turns}", str(state.turns_limit)).replace("{actions}", str(state.action_budget))
    return "\n" + text.rstrip("\n") + "\n"


def _insert_addendum(content, state, config):
    """(new content, position) for the first system message's text."""
    block = _addendum(state, config)
    if block in content:
        return content, "present"
    prompt = state.system_prompt or ""
    if prompt and content.startswith(prompt):
        return prompt + block + content[len(prompt):], "after_system_prompt"
    return content + block, "appended"


def _rewrite(messages, state, config):
    """(rewritten copy of messages, info); see rewrite_messages."""
    out, info = [], {"addendum_position": None, "fallback_rendered": 0, "feedback_substituted": 0}
    messages = list(messages or [])
    i = 0
    while i < len(messages):
        message = dict(messages[i])
        i += 1
        if message.get("role") != "assistant":
            out.append(message)
            continue
        private = message.pop("_mpp1", None) or {}
        message.pop("reasoning", None)
        message.pop("reasoning_content", None)
        fallback = set(private.get("fallback_ids") or [])
        moved = []
        if fallback:
            calls = [c for c in message.get("tool_calls") or [] if c.get("id") not in fallback]
            if calls:
                message["tool_calls"] = calls
            else:
                message.pop("tool_calls", None)
        out.append(message)
        kept = []
        while i < len(messages) and messages[i].get("role") == "tool":
            tool = messages[i]
            (moved if tool.get("tool_call_id") in fallback else kept).append(dict(tool))
            i += 1
        out.extend(kept)
        if moved:
            info["fallback_rendered"] += 1
            out.append({"role": "user", "content": "Tool result: " + "\n".join(_text_of(t.get("content")) for t in moved)})
        feedback = private.get("feedback")
        if feedback and i < len(messages) and messages[i].get("role") == "user" \
                and isinstance(messages[i].get("content"), str) and messages[i]["content"].startswith("Tool result: "):
            replaced = dict(messages[i], content="Tool result: " + json.dumps(feedback))
            out.append(replaced)
            info["feedback_substituted"] += 1
            i += 1
    for message in out:
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"], info["addendum_position"] = _insert_addendum(content, state, config)
        elif isinstance(content, list):
            parts = copy.deepcopy(content)
            text_parts = [p for p in parts if isinstance(p, dict) and p.get("type") == "text"]
            block = _addendum(state, config)
            if any(block in str(p.get("text", "")) for p in text_parts):
                info["addendum_position"] = "present"
            elif text_parts:
                text_parts[0]["text"], info["addendum_position"] = _insert_addendum(
                    str(text_parts[0].get("text", "")), state, config)
            else:
                parts.append({"type": "text", "text": block})
                info["addendum_position"] = "appended"
            message["content"] = parts
        break
    return out, info


def rewrite_messages(messages, state, config):
    """The history MPP-1 sends: reasoning stripped, fallback calls rendered back as text, feedback
    substituted, the prompt_v2 addendum inserted once. Pure (the input is not changed) and idempotent."""
    return _rewrite(messages, state, config)[0]


# ----------------------------------------------------------------------------- request layer

class _Reply:
    """A fully read HTTP response that behaves like urlopen's for json.load and `with`."""

    def __init__(self, body, status=200, headers=None):
        self._buffer = io.BytesIO(body)
        self.status = status
        self.code = status
        self.headers = headers or {}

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


def _cache_key(messages, tools):
    return _sha256_text(canonical_json({"messages": messages, "tools": tools or []}))


def _downstream(full_url, payload, headers, timeout):
    """(status, parsed JSON body) of one request through the urlopen that was there at install time."""
    request = urllib.request.Request(full_url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    kwargs = {"timeout": timeout} if timeout is not None else {}
    reply = _INSTALLED["inner"](request, **kwargs)
    try:
        body = reply.read()
        status = reply.getcode() if hasattr(reply, "getcode") else getattr(reply, "status", 200)
    finally:
        with contextlib.suppress(Exception):
            reply.close()
    return status or 200, json.loads(body)


def _first_image_sha(messages):
    parts = _image_parts(messages)
    if not parts:
        return None
    return hashlib.sha256(_data_url_bytes((parts[0].get("image_url") or {}).get("url", ""))).hexdigest()


def _tokenize(state, config, full_url, payload, headers, timeout):
    budgets = config["budgets"]
    turn = state.turn
    state.counters["tokenize_calls"] += 1
    if state.stop_reason:
        state.counters["forced_stop"] += 1
        event = state.log({"kind": "tokenize", "turn": turn, "status": 200, "ref": None, "model": None,
                           "returned": STOP_COUNT, "forced": "stop"})
        state.first_tokenize.setdefault(turn, event)
        return _Reply(json.dumps({"count": STOP_COUNT}).encode())
    messages = rewrite_messages(payload.get("messages") or [], state, config)
    tools = payload.get("tools")
    rewritten = dict(payload, messages=messages)
    ref = ref_units(messages, tools, config)
    try:
        status, reply = _downstream(full_url, rewritten, headers, timeout)
    except urllib.error.HTTPError as exc:
        state.counters["http_errors"] += 1
        state.log({"kind": "tokenize", "turn": turn, "status": exc.code, "ref": ref, "model": None,
                   "returned": None, "forced": None})
        raise
    model = int(reply["count"])
    state.model_counts[_cache_key(messages, tools)] = model
    if model <= budgets["context"] - budgets["tokens_per_turn"]:
        returned, forced = ref, "none"
    else:
        returned, forced = max(ref, model), "physical"
        state.counters["forced_physical"] += 1
    event = state.log({"kind": "tokenize", "turn": turn, "status": status, "ref": ref, "model": model,
                       "returned": returned, "forced": forced})
    state.first_tokenize.setdefault(turn, event)
    return _Reply(json.dumps({"count": returned}).encode(), status)


def _verify_chat(payload):
    wanted = _INSTALLED["sampling"]
    bad = [f"{key} {payload.get(key)!r} != {wanted[key]!r}" for key in SAMPLING_KEYS
           if not _float_equal(payload.get(key), wanted[key])]
    kwargs = payload.get("chat_template_kwargs") or {}
    if kwargs.get("enable_thinking") is not True:
        bad.append("chat_template_kwargs.enable_thinking is not true")
    if kwargs.get("preserve_thinking") is not False:
        bad.append("chat_template_kwargs.preserve_thinking is not false")
    if bad:
        raise ProtocolError("MPP-1 chat request does not match the protocol: " + "; ".join(bad))


def _chat(state, config, full_url, payload, headers, timeout):
    budgets = config["budgets"]
    turn = state.turn
    _verify_chat(payload)
    messages, info = _rewrite(payload.get("messages") or [], state, config)
    tools = payload.get("tools")
    _bump(state.counters["addendum_positions"], str(info["addendum_position"]))
    key = _cache_key(messages, tools)
    model = state.model_counts.get(key)
    if model is None:  # not counted yet (unexpected): one /tokenize of the same conversation
        count_url = re.sub(r"/v1/chat/completions$|/chat/completions$", "", full_url.split("?", 1)[0]) + "/tokenize"
        _, reply = _downstream(count_url, {"model": payload.get("model"), "messages": messages, "tools": tools,
                                           "add_generation_prompt": True,
                                           "chat_template_kwargs": payload.get("chat_template_kwargs")},
                               headers, timeout)
        model = int(reply["count"])
        state.model_counts[key] = model
    ref = ref_units(messages, tools, config)
    harness_max = payload.get("max_tokens")
    sent = harness_max
    if isinstance(harness_max, int):
        sent = max(1, min(harness_max, budgets["context"] - model - CHAT_MARGIN))
    clamped = isinstance(harness_max, int) and sent < harness_max
    if clamped:
        state.counters["max_tokens_clamped"] += 1
    first_image = None
    if turn == 0:
        first_image = _first_image_sha(messages)
        state.first_image_sha256 = first_image
    rewritten = dict(payload, messages=messages)
    if sent is not None:
        rewritten["max_tokens"] = sent
    base = {"kind": "chat", "turn": turn, "max_tokens_harness": harness_max, "max_tokens_sent": sent,
            "clamped": clamped, "model_count": model, "ref_count": ref,
            "addendum_position": info["addendum_position"], "first_image_sha256": first_image}
    try:
        status, body = _downstream(full_url, rewritten, headers, timeout)
    except urllib.error.HTTPError as exc:
        state.counters["http_errors"] += 1
        state.log(dict(base, status=exc.code, finish_reason=None))
        raise
    choices = body.get("choices") or [{}]
    finish = choices[0].get("finish_reason")
    _bump(state.counters["finish_reasons"], str(finish))
    new_message, turn_log = process_response(choices[0].get("message") or {}, state, config)
    choices[0]["message"] = new_message
    body["choices"] = choices
    state.log(dict(base, status=status, finish_reason=finish, **turn_log))
    return _Reply(json.dumps(body).encode(), status)


def _mpp1_urlopen(url, *args, **kwargs):
    state = _STATE.get()
    inner = _INSTALLED["inner"]
    if state is None or not isinstance(url, urllib.request.Request) or url.data is None:
        return inner(url, *args, **kwargs)
    kind = _call_kind(url.full_url)
    if kind is None:
        return inner(url, *args, **kwargs)
    payload = json.loads(url.data)
    headers = dict(url.header_items())
    timeout = kwargs.get("timeout", args[1] if len(args) > 1 else None)
    config = _INSTALLED["config"]
    if kind == "tokenize":
        return _tokenize(state, config, url.full_url, payload, headers, timeout)
    return _chat(state, config, url.full_url, payload, headers, timeout)


def _install_urlopen():
    current = urllib.request.urlopen
    if getattr(current, "_kit_mpp1", False):
        return
    _INSTALLED["inner"] = current
    _mpp1_urlopen._kit_mpp1 = True
    _mpp1_urlopen._kit_mpp1_original = current
    urllib.request.urlopen = _mpp1_urlopen


# ----------------------------------------------------------------------------- environment patches

def static_board_text(pad, cell_label):
    """The text a static-frame board call returns: the model's own placements and marks."""
    case, theme = pad.case, pad.theme
    placed = [f"{theme.name(x)}={cell_label(case, pad.placed[x])}" for x in case.characters if x in pad.placed]
    marks = [f"{theme.name(x)}: {' '.join(cell_label(case, k) for k in sorted(pad.marks[x]))}"
             for x in case.characters if pad.marks.get(x)]
    return ("Board image unchanged; it does not show placements or marks.\n"
            + ("Placed: " + ", ".join(placed) if placed else "Placed: nobody yet") + "\n"
            + ("Marks: " + " ; ".join(marks) if marks else "Marks: none"))


def _install_environment(config):
    from murdoku_lab.core.render import cell_label
    from murdoku_lab.environment import tools as lab_tools
    from murdoku_lab.environment import vision as lab_vision
    from murdoku_lab.environment.validation import validate_tool_action

    vision_cls, text_cls = lab_vision.IllustratedMurdokuEnvironment, lab_tools.MurdokuToolEnvironment
    if getattr(vision_cls.step, "_kit_mpp1", False) and getattr(text_cls.step, "_kit_mpp1", False):
        return
    vision_step = vision_cls.__dict__["step"]
    text_step = text_cls.__dict__["step"]
    static = config["frames"] == "static"

    async def step_vision(self, call):
        arguments = call.get("arguments") if isinstance(call, dict) else None
        if (static and _STATE.get() is not None and call.get("tool") == "murdoku"
                and arguments == {"action": "board"}):
            if self.done:
                raise ValueError("episode already ended")
            self.events.append({"index": len(self.events) + 1, "action": {"action": "board"},
                                "note": copy.deepcopy(self.pending_note), "source": "tool"})
            self.pending_note = None
            return {"done": False, "observations": [static_board_text(self.pad, cell_label)]}
        return await vision_step(self, call)

    async def step_text(self, call):
        if (_STATE.get() is not None and isinstance(call, dict) and call.get("tool") == "murdoku"
                and self.record.get("murdoku_observation", "text") == "text"):
            validate_tool_action(call.get("arguments"), self.pad)
        return await text_step(self, call)

    for patched, original in ((step_vision, vision_step), (step_text, text_step)):
        patched._kit_mpp1 = True
        patched._kit_mpp1_original = original
    vision_cls.step = step_vision
    text_cls.step = step_text
    _INSTALLED["environment"] = (vision_cls, vision_step, text_cls, text_step)


# ----------------------------------------------------------------------------- CPU pinning

class _AsyncioProxy:
    """Stands in for asyncio inside long_horizon_rl.python_tool: subprocesses run on the episode's CPU."""

    _kit_mpp1 = True

    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        return getattr(self._target, name)

    async def create_subprocess_exec(self, *args, **kwargs):
        cpu = _CPU.get()
        method = _CPU_POOL["method"]
        if cpu is None or not args:
            return await self._target.create_subprocess_exec(*args, **kwargs)
        if method == "taskset":
            return await self._target.create_subprocess_exec(_CPU_POOL["taskset"], "-c", str(cpu), *args, **kwargs)
        process = await self._target.create_subprocess_exec(*args, **kwargs)
        if method == "sched_setaffinity_after_spawn":
            try:
                os.sched_setaffinity(process.pid, {cpu})
            except OSError:
                with _CPU_POOL["lock"]:
                    _CPU_POOL["after_spawn_failures"] = _CPU_POOL.get("after_spawn_failures", 0) + 1
        return process


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or None


def _find_taskset():
    for directory in ("/usr/bin", "/bin", "/usr/local/bin"):
        path = os.path.join(directory, "taskset")
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _install_cpu_pinning(config, environ, python_tool=None, taskset=None):
    settings = config["cpu_pinning"]
    pool = _CPU_POOL
    with pool["lock"]:
        pool.update(method=None, slots=[], free=[], reason=None, model=_cpu_model(), taskset=None)
        if not settings["enabled"]:
            pool.update(method="off", reason="disabled in the protocol config")
        elif not (hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity")):
            pool.update(method="unavailable", reason="os.sched_setaffinity is not available on this platform")
        else:
            cpus = sorted(os.sched_getaffinity(0))
            try:
                parallel = max(1, int(environ.get("PARALLEL") or 1))
            except ValueError:
                parallel = 1
            if len(cpus) >= parallel + settings["reserve_cpus"]:
                slots = cpus[-parallel:]
                found = taskset if taskset is not None else _find_taskset()
                if found:
                    pool.update(method="taskset", slots=slots, free=list(slots), taskset=found)
                else:
                    pool.update(method="sched_setaffinity_after_spawn", slots=slots, free=list(slots),
                                reason="taskset not found; affinity set right after the spawn")
            else:
                pool.update(method="off", reason=f"{len(cpus)} CPUs < PARALLEL {parallel} + reserve "
                                                  f"{settings['reserve_cpus']}")
    if pool["method"] in ("taskset", "sched_setaffinity_after_spawn"):
        module = python_tool or importlib.import_module("long_horizon_rl.python_tool")
        if not getattr(module.asyncio, "_kit_mpp1", False):
            _INSTALLED["python_tool"] = (module, module.asyncio)
            module.asyncio = _AsyncioProxy(module.asyncio)
    return cpu_pinning_info()


def cpu_pinning_info():
    pool = _CPU_POOL
    return {"method": pool["method"], "slots": list(pool["slots"]), "reason": pool["reason"], "model": pool["model"],
            "taskset": pool.get("taskset")}


# ----------------------------------------------------------------------------- install / episode

def install(config, *, view, environ=None):
    """Install MPP-1 in this process (idempotent): urlopen wrapper (outermost), environment patches and
    CPU pinning. Call it after the bench module and the request filter are installed."""
    environ = os.environ if environ is None else environ
    if _INSTALLED.get("done"):
        if _INSTALLED.get("config_sha256") != config.get("_sha256") or _INSTALLED.get("view") != view:
            raise ProtocolError("mpp1 is already installed with another config or view")
        return
    tc = _text_calls()
    grammar = config["fallback"]["grammar"]
    if getattr(tc, "GRAMMAR", None) != grammar:
        raise ProtocolError(f"text_calls grammar {getattr(tc, 'GRAMMAR', None)!r} != config {grammar!r}")
    _configure(config, view, environ)
    _install_environment(config)
    _install_cpu_pinning(config, environ)
    _install_urlopen()
    _INSTALLED["done"] = True


def _configure(config, view, environ):
    """What the request layer checks against: the config and this model's sampling."""
    model, revision = environ.get("MODEL", ""), environ.get("REVISION", "")
    _INSTALLED.update(config=config, config_sha256=config.get("_sha256"), view=view, model=model,
                      revision=revision, sampling=sampling_for(config, model, revision))


def uninstall():
    """Undo install() (tests)."""
    if urllib.request.urlopen is _mpp1_urlopen and "inner" in _INSTALLED:
        urllib.request.urlopen = _INSTALLED["inner"]
    environment = _INSTALLED.get("environment")
    if environment:
        vision_cls, vision_step, text_cls, text_step = environment
        vision_cls.step = vision_step
        text_cls.step = text_step
    python_tool = _INSTALLED.get("python_tool")
    if python_tool:
        python_tool[0].asyncio = python_tool[1]
    _INSTALLED.clear()
    with _CPU_POOL["lock"]:
        _CPU_POOL.update(method=None, slots=[], free=[], reason=None, model=None, taskset=None)


@contextlib.contextmanager
def episode(state):
    """Run one episode under MPP-1: sets the episode context and takes a CPU slot when pinning is on."""
    pool, cpu = _CPU_POOL, None
    with pool["lock"]:
        method = pool["method"]
        if method in ("taskset", "sched_setaffinity_after_spawn"):
            if pool["free"]:
                cpu = pool["free"].pop(0)
            else:
                method = "no_free_slot"
    state.cpu = {"slot": pool["slots"].index(cpu) if cpu is not None else None, "cpu": cpu,
                 "model": pool["model"], "method": method}
    token = _STATE.set(state)
    cpu_token = _CPU.set(cpu)
    try:
        yield state
    finally:
        _CPU.reset(cpu_token)
        _STATE.reset(token)
        if cpu is not None:
            with pool["lock"]:
                pool["free"].append(cpu)
                pool["free"].sort()


# ----------------------------------------------------------------------------- finalize

def _python_stats(events):
    stats = {"calls": 0, "timeouts": 0, "memory_errors": 0}
    for event in events or []:
        calls = event.get("tool_calls") or []
        observations = event.get("observations") or []
        for index, call in enumerate(calls):
            if (call.get("function") or {}).get("name") != "run_python":
                continue
            stats["calls"] += 1
            observation = observations[index] if index < len(observations) else {}
            error = str((observation or {}).get("error") or "")
            if error.startswith("TimeoutError"):
                stats["timeouts"] += 1
            elif error.startswith("MemoryError"):
                stats["memory_errors"] += 1
    return stats


def _clear_kinds(context_events, state, config):
    """(physical, reference) clears: a clear is physical when its turn's first count was forced by the
    model's own count while the reference count was at or below the trigger."""
    trigger = config["budgets"]["clear_trigger"] if config else None
    physical = reference = 0
    for event in context_events:
        first = state.first_tokenize.get(event.get("turn")) or {}
        if first.get("forced") == "physical" and trigger is not None and (first.get("ref") or 0) <= trigger:
            physical += 1
        else:
            reference += 1
    return physical, reference


def finalize_record(attempt_dir, uid, state, config=None):
    """Post-process the harness's <uid>.json (action_limit relabel, mpp1 summary) and write <uid>.mpp1.json."""
    config = config or _INSTALLED.get("config")
    attempt_dir = Path(attempt_dir)
    path = attempt_dir / f"{uid}.json"
    record = None
    if path.is_file():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            record = None
    result = (record or {}).get("result") or {}
    termination_raw = result.get("termination") if record else None
    relabel = (state.stop_reason == "action_limit"
               and termination_raw in ("immutable_context_overflow", "context_limit"))
    termination = "action_limit" if relabel else termination_raw
    context_events = list((record or {}).get("context_events") or [])
    if record is not None:
        if relabel:
            forced = [e for e in context_events if e.get("before_tokens") == STOP_COUNT]
            if forced:
                context_events.remove(forced[-1])
                record["context_events"] = context_events
                result["context_clears"] = max(0, int(result.get("context_clears") or 0) - 1)
                feedback = list(record.get("feedback_events") or [])
                same_turn = [index for index, event in enumerate(feedback)
                             if event.get("type") == "clear" and event.get("turn") == forced[-1].get("turn")]
                if same_turn:  # the harness's notice of the forced clear (context_feedback on)
                    del feedback[same_turn[-1]]
                    record["feedback_events"] = feedback
            result["termination"] = "action_limit"
    physical, reference = _clear_kinds(context_events, state, config)
    python = _python_stats((record or {}).get("events"))
    summary_block = {"termination_raw": termination_raw, "action_limit": relabel,
                     "actions_used": state.actions_used, "fallback_calls": state.counters["fallback_calls"],
                     "call_in_reasoning": state.counters["call_in_reasoning"], "physical_clears": physical}
    if record is not None:
        result["mpp1"] = summary_block
        record["result"] = result
        _write_json(path, record)
    episode_summary = {
        "schema": EPISODE_SCHEMA, "uid": uid, "view": state.view, "turns_limit": state.turns_limit,
        "action_budget": state.action_budget, "actions_used": state.actions_used, "stop_reason": state.stop_reason,
        "physical_clears": physical, "ref_clears": reference,
        "max_tokens_clamped": state.counters["max_tokens_clamped"], "python": python, "cpu": dict(state.cpu),
        "first_image_sha256": state.first_image_sha256, "termination_raw": termination_raw,
        "termination": termination, "harness_record": record is not None,
        "config_sha256": state.config_sha256 or (config or {}).get("_sha256"),
        "totals": copy.deepcopy(state.counters), "finished_at": _now(),
    }
    _write_json(attempt_dir / f"{uid}.mpp1.json", episode_summary)
    return episode_summary


# ----------------------------------------------------------------------------- protocol card

def comparability_key(config, *, turns, dataset_sha256, receipt_sha256):
    """sha256 of the model-independent protocol: bench and prompt version, dataset, receipt, budgets, rules.

    receipt_sha256 is onboard.receipt_content_sha256 of the render receipt (rows carry it as
    msb.receipt_content_sha256), never the sha256 of the receipt file."""
    rules = {key: value for key, value in config.items() if key not in ("_sha256", "_comment", "models")}
    rules["sampling"] = {key: value for key, value in config["sampling"].items() if key != "models"}
    return _sha256_text(canonical_json({
        "bench_version": config["bench_version"], "prompt_version": config["prompt_version"],
        "dataset_sha256": dataset_sha256, "receipt_sha256": receipt_sha256,
        "budgets": actual_budgets(config, turns), "rules_sha256": _sha256_text(canonical_json(rules))}))


def _flag_value(args_text, *names):
    tokens = (args_text or "").split()
    for index, token in enumerate(tokens):
        for name in names:
            if token == name and index + 1 < len(tokens):
                return tokens[index + 1]
            if token.startswith(name + "="):
                return token[len(name) + 1:]
    return None


def _gpu_class(gpu):
    match = re.search(r"\b(H100|H200|A100|L40S|V100|RTX ?\w+)\b", gpu or "")
    return match.group(1) if match else (gpu or None)


def build_protocol_card(config, environ, *, view, snapshot=None, preflight=None, first_row=None, turns=None):
    """The protocol card (doc 4.2 fields) of one shard."""
    environ = os.environ if environ is None else environ
    if snapshot is None and isinstance(preflight, dict) and isinstance(preflight.get("snapshot"), dict):
        snapshot = preflight["snapshot"]
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    model, revision = environ.get("MODEL", ""), environ.get("REVISION", "")
    turns = int(turns if turns is not None else environ.get("TURNS") or config["budgets"]["turns_allowed"][0])
    adapter = environ.get("REQUEST_FILTER")
    vllm_args = environ.get("VLLM_ARGS", "")
    mm_kwargs = _flag_value(vllm_args, "--mm-processor-kwargs")
    if mm_kwargs is not None:
        try:
            mm_kwargs = json.loads(mm_kwargs)
        except ValueError:
            pass
    serve = environ.get("MANIFEST_SERVE")
    msb = _msb(first_row or {})
    dataset_sha, receipt_sha = msb.get("set_sha256"), msb.get("receipt_content_sha256")
    try:
        seed = int(environ.get("SEED")) if environ.get("SEED") else None
    except ValueError:
        seed = environ.get("SEED")
    ref_sha = ref_unit_sha(config) if config["reference_unit"]["bytes_per_unit"] is not None else None
    card = {
        "schema": CARD_SCHEMA, "protocol": PROTOCOL, "bench_version": config["bench_version"],
        "prompt_version": config["prompt_version"], "config_sha256": config.get("_sha256"), "view": view,
        "model": model, "revision": revision, "served_by": "vllm",
        "vllm_version": environ.get("MANIFEST_VLLM_VERSION"),
        "served_args_sha256": _sha256_text(serve) if serve else None,
        "chat_template_sha256": snapshot.get("chat_template_sha256"),
        "reasoning_parser": environ.get("REASONING_PARSER") or None,
        "tool_parser": environ.get("TOOL_PARSER") or None,
        "adapter": adapter,
        "dropped_fields": ["chat_template_kwargs"] if adapter == "mistral_think" else [],
        "length_oracle": ("/tokenize; chat usage when the history has tool calls" if adapter == "mistral_think"
                          else "/tokenize"),
        "ref_tokenizer_sha": ref_sha,
        "thinking_mode_declared": {"enable_thinking": True, "preserve_thinking": False,
                                   "via": ("mistral system prompt (chat_template_kwargs dropped by the adapter)"
                                           if adapter == "mistral_think" else "chat_template_kwargs")},
        "thinking_mode_observed": None,
        "history_reasoning_exception": list(config["history"]["exceptions"]),
        "processor_class": snapshot.get("processor_class"),
        "pixel_limits": snapshot.get("pixel_limits"),
        "mm_processor_kwargs": mm_kwargs,
        "sampling": sampling_for(config, model, revision),
        "effort": None,
        "gpu_class": _gpu_class(environ.get("MANIFEST_GPU")),
        "tp": int(_flag_value(vllm_args, "--tensor-parallel-size", "-tp") or 1),
        "max_concurrency": int(environ.get("PARALLEL") or 0) or None,
        "server_shared": environ.get("SERVE_MODE") == "external",
        "cpu_pinning": dict(cpu_pinning_info(), slots=len(_CPU_POOL["slots"])),
        "budgets": actual_budgets(config, turns),
        "frames": config["frames"],
        "render_scale": config["render"]["scale_s"] if view == "vision" else None,
        "dataset_sha256": dataset_sha, "receipt_sha256": receipt_sha,
        "render_receipt_file_sha256": msb.get("render_receipt_sha256"), "seed": seed,
        "comparability_key": comparability_key(config, turns=turns, dataset_sha256=dataset_sha,
                                               receipt_sha256=receipt_sha),
    }
    card["card_sha256"] = _sha256_text(canonical_json(card))
    return card


# ----------------------------------------------------------------------------- bench wrapper

def _snapshot(environ):
    """onboard.snapshot_info for the served model, or a dict with the error (never fatal here; G1 judges)."""
    try:
        onboard = importlib.import_module("onboard")
        return onboard.snapshot_info(environ.get("MODEL", ""), environ.get("REVISION", ""), environ.get("HF_HOME"))
    except Exception as exc:  # recorded; missing card values fail G1
        return {"error": repr(exc)[:500]}


def _setup_lock():
    loop = asyncio.get_running_loop()
    if _SETUP["loop"] is not loop:
        _SETUP.update(loop=loop, lock=asyncio.Lock())
    return _SETUP["lock"]


def reset_setup():
    """Forget the once-per-process setup (tests)."""
    _SETUP.update(done=False, error=None, config=None, loop=None, lock=None)


def _row_record(path):
    rows = _rows_of(path)
    if len(rows) != 1:
        raise ValueError("an MPP-1 bench runs one puzzle per call; use run_episodes.py")
    return rows[0], _query(rows[0])


def make_bench(inner, *, view, preflight=None, environ=None):
    """(p, main) for an MPP-1 bench module wrapping inner (vision_bench or the lab harness)."""
    p = inner.p

    async def _setup(args, row, record):
        env = os.environ if environ is None else environ
        async with _setup_lock():
            if not _SETUP["done"]:
                try:
                    path = env.get("KIT_PROTOCOL_CONFIG")
                    if not path:
                        raise ProtocolError("KIT_PROTOCOL_CONFIG is unset")
                    config = load_config(path)
                    problems = check_args(config, args, env, view=view)
                    if problems:
                        raise ProtocolError(f"{len(problems)} problems: " + "; ".join(problems))
                    install(config, view=view, environ=env)
                    attempts = Path(args.out).parent
                    report = None
                    if preflight is not None:
                        probe = _state_for(record, args, config, view, log=False)
                        result = preflight(args, record, config,
                                           transform=lambda messages: rewrite_messages(messages, probe, config))
                        if inspect.isawaitable(result):
                            result = await result
                        report, _expected = result
                        report = dict(report or {})
                        _write_json(attempts / PREFLIGHT_FILE, report)
                        if report.get("ok") is False:
                            raise ProtocolError(f"MPP-1 preflight failed; see {attempts / PREFLIGHT_FILE}")
                    card = build_protocol_card(config, env, view=view, snapshot=_snapshot(env), preflight=report,
                                               first_row=row, turns=args.turns)
                    _write_json(Path(args.out).parents[1] / CARD_FILE, card)
                    _SETUP["config"] = config
                except Exception as exc:
                    _SETUP["error"] = f"{type(exc).__name__}: {exc}"[:2000]
                _SETUP["done"] = True
            if _SETUP["error"]:
                raise SystemExit(f"mpp1: setup failed: {_SETUP['error']}")
            return _SETUP["config"]

    async def main(args):
        row, record = _row_record(args.input)
        config = await _setup(args, row, record)
        observation = record.get("murdoku_observation", "text")
        if observation != view:
            raise ValueError(f"{record.get('prompt_uid')}: this MPP-1 bench runs {view} rows, not {observation}")
        state = _state_for(record, args, config, view)
        try:
            with episode(state):
                await inner.main(args)
        finally:
            finalize_record(Path(args.out), record["prompt_uid"], state, config)

    return p, main


def _state_for(record, args, config, view, log=True):
    messages = record.get("messages") or [{}]
    turns = int(args.turns)
    uid = record.get("prompt_uid")
    return EpisodeState(uid, view, turns_limit=turns, action_budget=int(config["budgets"]["action_factor"]) * turns,
                        system_prompt=messages[0].get("content") if messages[0].get("role") == "system" else "",
                        schemas=record.get("tool_schemas") or [],
                        log_path=(Path(args.out) / f"{uid}.mpp1.jsonl") if log else None,
                        config_sha256=config.get("_sha256"))
