"""Perception probe: ask the served model to transcribe one board picture into JSON, per group.

A bench module for run_episodes.py (--bench-module perception_probe), like
murdoku_lab.evaluation.tools: it provides the parser p and the coroutine main(args). Each call
gets one vision query row and sends one chat request per probe group (no tools, no episode):

  V-off   the row's own image + vision_text            thinking off, temperature 0, max 4096
  N-off   no image + the same vision_text (byte-identical text, the canary base)
  T-off   no image + text_text with the case's COMPACT SCENE block (format/conversion ceiling)
  S-off   another puzzle's image of the same size (PROBE_PERMUTATION) + this puzzle's vision_text
  V2-off  the own image upscaled 2x (nearest neighbour) + vision_text
  V-on    own image + vision_text, thinking on, T 1.0 / top_p 0.95 / top_k 20, max 16384
  VF-off  PROBE_FULL_DIR/images/<case>-full-fluent.png + full_text (only when that file exists)

PROBE_GROUPS (comma list; default DEFAULT_GROUPS, aliases V, V2, T, S, N, VF) selects the groups.
Canary: prompt_tokens(image group) - prompt_tokens(N) must equal the expected image tokens of
that image (image_tokens.expected_tokens: the model's own processor); for VF the base is
NF, a no-image request with the full_text and max_tokens 1. A canary-only N request is also sent
when image groups run without N-off.

Output: OUT/<uid>.probe.json only, never <uid>.json, so summarize.py never counts a probe as an
episode. summarize.py (unchanged by the plan) still loads a probe run directory as a run with every
planned uid missing: it prints "<model>.probe.<set>: 0/0 solved; N to rerun" and writes
reruns/<model>.probe.<set>.jsonl. Leave probe runs (manifest bench_module perception_probe, run
names <model>.probe.*) out of summarize.py's arguments, never resubmit those rerun lists, and grade
probes with vision_report.py grade-probe instead. Every response is stored in full (vision_prep.py vx rebuilds from it); grading happens
later (vision_report.py grade-probe). A failed HTTP request marks its group http_error, the other
groups still run, the file is written, and then main raises RuntimeError so run_episodes.py writes
the usual request_or_environment_failure record and the uid is rerun.

Bench flags run_shard.sh passes that the probe does not use (sampling, turns, context, ...) are
accepted and ignored: each group sets its own sampling.

Benchmark v2 opt-in (msb-v2, see README.md): KIT_PROBE_EXTRA=d1 adds group D1 after V-on: the own
image + vision_text with thinking on, the model card sampling of the MPP-1 protocol config
(mpp1.sampling_for(MODEL, REVISION) of KIT_PROTOCOL_CONFIG) and max_tokens KIT_D1_MAX_TOKENS
(default 32768); its canary base is N. Select it with PROBE_GROUPS=D1. With KIT_PROBE_EXTRA unset,
GROUPS, ALIASES and DEFAULT_GROUPS are exactly the v1 ones.

At import the module asserts that murdoku_lab is the pinned commit (lab_commit.py) and exits 1
otherwise; a lab tree without .git (local tests) needs KIT_LAB_COMMIT_STAMP.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import image_tokens  # noqa: E402
import png_util  # noqa: E402
import probe_grading as G  # noqa: E402
from lab_commit import assert_lab_commit  # noqa: E402

LAB = assert_lab_commit("perception_probe")

RESULT_SCHEMA = "kit.probe-result/1"
PERMUTATION_SCHEMA = "kit.probe-permutation/1"
OFF = {"temperature": 0.0}
ON = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
# Execution order is the insertion order.
GROUPS = {
    "V-off": {"image": "own", "text": "vision", "thinking": False, "sampling": OFF, "max_tokens": 4096},
    "N-off": {"image": None, "text": "vision", "thinking": False, "sampling": OFF, "max_tokens": 4096},
    "T-off": {"image": None, "text": "text", "thinking": False, "sampling": OFF, "max_tokens": 4096},
    "S-off": {"image": "shuffled", "text": "vision", "thinking": False, "sampling": OFF, "max_tokens": 4096},
    "V2-off": {"image": "own2x", "text": "vision", "thinking": False, "sampling": OFF, "max_tokens": 4096},
    "V-on": {"image": "own", "text": "vision", "thinking": True, "sampling": ON, "max_tokens": 16384},
    "VF-off": {"image": "full", "text": "full", "thinking": False, "sampling": OFF, "max_tokens": 4096},
}
# Canary-only requests (max_tokens 1, stored under canary.requests, never graded).
CANARY_REQUESTS = {
    "N": {"image": None, "text": "vision", "thinking": False, "sampling": OFF, "max_tokens": 1},
    "NF": {"image": None, "text": "full", "thinking": False, "sampling": OFF, "max_tokens": 1},
}
CANARY_BASE = {"V-off": "N", "V2-off": "N", "S-off": "N", "VF-off": "NF"}
ALIASES = {"V": "V-off", "V2": "V2-off", "T": "T-off", "S": "S-off", "N": "N-off", "VF": "VF-off"}
DEFAULT_GROUPS = "V-off,V-on,T-off,S-off,N-off"
EXTRA_ENV = "KIT_PROBE_EXTRA"
D1_MAX_TOKENS_DEFAULT = 32768


def d1_group(environ=None) -> dict:
    """The D1 group spec (benchmark v2): thinking on, MPP-1 card sampling, max_tokens KIT_D1_MAX_TOKENS."""
    environ = os.environ if environ is None else environ
    config_path = environ.get("KIT_PROTOCOL_CONFIG")
    if not config_path:
        raise SystemExit("perception_probe: KIT_PROBE_EXTRA=d1 needs KIT_PROTOCOL_CONFIG (protocols/mpp1.json)")
    import mpp1  # lazy: only this opt-in needs it
    config = mpp1.load_config(config_path)
    values = mpp1.sampling_for(config, environ.get("MODEL", ""), environ.get("REVISION", ""))
    sampling = {key: values[key] for key in mpp1.SAMPLING_KEYS}
    return {"image": "own", "text": "vision", "thinking": True, "sampling": sampling,
            "max_tokens": int(environ.get("KIT_D1_MAX_TOKENS") or D1_MAX_TOKENS_DEFAULT)}


def _with_extra(groups, environ=None):
    """GROUPS plus the KIT_PROBE_EXTRA groups (D1 right after V-on); GROUPS itself when unset."""
    environ = os.environ if environ is None else environ
    extra = environ.get(EXTRA_ENV, "")
    if not extra:
        return groups
    if extra != "d1":
        raise SystemExit(f"perception_probe: unknown {EXTRA_ENV}={extra!r} (only d1)")
    out = {}
    for name, spec in groups.items():
        out[name] = spec
        if name == "V-on":
            out["D1"] = d1_group(environ)
    return out


if os.environ.get(EXTRA_ENV):
    GROUPS = _with_extra(GROUPS)
    # D1 thinks, so its canary base is a no-image request with thinking on too (the template's
    # generation prompt differs between thinking on and off).
    CANARY_REQUESTS = dict(CANARY_REQUESTS, N1={"image": None, "text": "vision", "thinking": True,
                                                "sampling": OFF, "max_tokens": 1})
    CANARY_BASE = dict(CANARY_BASE, D1="N1")


class _LenientParser(argparse.ArgumentParser):
    """parse_args keeps the flags it does not know in ns.ignored instead of failing."""

    def parse_args(self, args=None, namespace=None):
        ns, extra = self.parse_known_args(args, namespace)
        ns.ignored = extra
        return ns


p = _LenientParser(description=__doc__.splitlines()[0], allow_abbrev=False)
p.add_argument("--input", required=True)
p.add_argument("--out", required=True)
p.add_argument("--parallel", type=int, default=1)
p.add_argument("--endpoint", required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--request-timeout", type=int, default=1800)
p.add_argument("--asset-root", help="directory holding images/ of the vision rows (the dataset root)")


def parse_groups(value) -> list:
    """Canonical group names in execution order; SystemExit(1) on an unknown name."""
    names = [x.strip() for x in (value or DEFAULT_GROUPS).split(",") if x.strip()]
    canon = [ALIASES.get(x, x) for x in names]
    unknown = [x for x, c in zip(names, canon) if c not in GROUPS]
    if unknown:
        raise SystemExit(f"perception_probe: unknown PROBE_GROUPS {unknown}; known {list(GROUPS)} "
                         f"(aliases {sorted(ALIASES)})")
    return [g for g in GROUPS if g in canon]


# ----------------------------------------------------------------------------- per-process caches
_TOKENS = {}  # (w, h) -> expected image tokens
_SOURCE = []  # [source] once known
_UPSCALED = {}  # sha256 of the source PNG -> 2x PNG bytes
_PERMUTATIONS = {}  # path -> parsed probe_permutation.json
_LOCKS = {}  # name -> (loop, asyncio.Lock)


def _lock(name):
    """A per-event-loop asyncio.Lock (created lazily, so a fresh asyncio.run gets a fresh lock)."""
    loop = asyncio.get_running_loop()
    held = _LOCKS.get(name)
    if held is None or held[0] is not loop:
        held = _LOCKS[name] = (loop, asyncio.Lock())
    return held[1]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _query(row):
    return row.get("query", row)


def _rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _image_url(query):
    for message in query["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image_url":
                    return part["image_url"]["url"]
    raise ValueError(f"{query.get('prompt_uid')}: vision row without an image_url part")


def _read_asset(url, asset_root):
    """Bytes of a row's image: a data URL, or a relative path that must stay inside asset_root."""
    if url.startswith("data:image/"):
        return base64.b64decode(url.split(",", 1)[1])
    if not asset_root:
        raise ValueError(f"image {url!r} needs --asset-root (ASSET_ROOT)")
    root = Path(asset_root).resolve()
    path = (root / url).resolve()
    if Path(url).is_absolute() or root not in path.parents:
        raise ValueError(f"image {url!r} is outside the asset root {root}")
    if not path.is_file():
        raise ValueError(f"image {path} does not exist")
    return path.read_bytes()


def _data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def load_permutation(path):
    path = str(path)
    if path not in _PERMUTATIONS:
        if not Path(path).is_file():
            raise ValueError(f"PROBE_PERMUTATION {path!r} does not exist; run vision_prep.py data first")
        perm = json.loads(Path(path).read_text(encoding="utf-8"))
        if perm.get("schema") != PERMUTATION_SCHEMA:
            raise ValueError(f"{path}: schema {perm.get('schema')!r}, expected {PERMUTATION_SCHEMA}")
        _PERMUTATIONS[path] = perm
    return _PERMUTATIONS[path]


def _full_image(full_dir, case_id):
    if not full_dir:
        return None
    path = Path(full_dir) / "images" / f"{case_id}-full-fluent.png"
    return path if path.is_file() else None


async def _upscaled(data: bytes) -> bytes:
    digest = _sha(data)
    if digest not in _UPSCALED:
        _UPSCALED[digest] = await asyncio.to_thread(png_util.upscale_nearest, data, 2)
    return _UPSCALED[digest]


def _input_sizes(path, groups, asset_root, permutation, full_dir):
    """Every image size this shard will send (V, V2 = 2w x 2h, S, VF); unreadable rows are skipped."""
    sizes = set()
    perm = None
    if "S-off" in groups and permutation:
        try:
            perm = load_permutation(permutation)
        except ValueError:
            perm = None
    for row in _rows(path):
        q = _query(row)
        case_id = q.get("paired_case_id")
        try:
            w, h = image_tokens.png_size(_read_asset(_image_url(q), asset_root))
        except Exception:  # its own call reports the problem
            continue
        if {"V-off", "V-on"} & set(groups):
            sizes.add((w, h))
        if "V2-off" in groups:
            sizes.add((2 * w, 2 * h))
        pair = (perm or {}).get("pairs", {}).get(case_id)
        if pair:
            try:
                sizes.add(tuple(image_tokens.png_size(_read_asset(pair["image"], asset_root))))
            except Exception:
                pass
        full = _full_image(full_dir, case_id) if "VF-off" in groups else None
        if full is not None:
            sizes.add(tuple(image_tokens.png_size(full.read_bytes())))
    return sizes


def _size_key(key):
    if isinstance(key, str):
        w, h = key.lower().split("x")
        return int(w), int(h)
    return int(key[0]), int(key[1])


async def expected_image_tokens(sizes, args, groups):
    """{(w, h): tokens} and the source; one expected_tokens call per process covers the whole input."""
    sizes = {tuple(s) for s in sizes}
    async with _lock("tokens"):
        missing = sizes - set(_TOKENS)
        if missing:
            if not _SOURCE:  # first call: every size of the shard at once (one processor launch)
                missing |= _input_sizes(os.environ.get("INPUT") or args.input, groups, args.asset_root,
                                        os.environ.get("PROBE_PERMUTATION"), os.environ.get("PROBE_FULL_DIR"))
            try:
                tokens, source = await asyncio.to_thread(image_tokens.expected_tokens, sorted(missing))
            except image_tokens.ImageTokenError as exc:
                raise SystemExit(f"perception_probe: expected image tokens unavailable: {exc}")
            _TOKENS.update({_size_key(k): int(v) for k, v in tokens.items()})
            if not _SOURCE:
                _SOURCE.append(source)
            elif _SOURCE[0] != source:
                raise SystemExit(f"perception_probe: image token source changed {_SOURCE[0]} -> {source}")
    return {s: _TOKENS[s] for s in sizes}, _SOURCE[0]


# ----------------------------------------------------------------------------- requests
def _post(url, payload: bytes, timeout):
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        return json.load(reply)


async def _send(endpoint, spec, text, image, args):
    """One chat request; returns the group record fields (status ok or http_error)."""
    body = {
        "model": endpoint["model"],
        "messages": G.messages(text, None if image is None else _data_url(image)),
        "seed": args.seed,
        "max_tokens": spec["max_tokens"],
        **spec["sampling"],
        "chat_template_kwargs": {"enable_thinking": spec["thinking"]},
    }
    payload = json.dumps(body).encode()
    rec = {"sampling": {**spec["sampling"], "thinking": spec["thinking"], "max_tokens": spec["max_tokens"],
                        "seed": args.seed},
           "request_bytes": len(payload), "response": None, "error": None}
    start = time.monotonic()
    try:
        reply = await asyncio.to_thread(_post, endpoint["base_url"].rstrip("/") + "/chat/completions",
                                        payload, args.request_timeout)
        choice = reply["choices"][0]
        message = choice["message"]
        rec["response"] = {
            "content": message.get("content"),
            "reasoning": message.get("reasoning_content") or message.get("reasoning"),
            "finish_reason": choice.get("finish_reason"),
            "usage": reply.get("usage"),
        }
        rec["status"] = "ok"
    except Exception as exc:  # the server failed, not the model: rerun the uid
        rec["status"] = "http_error"
        rec["error"] = repr(exc)[:2000]
    rec["seconds"] = round(time.monotonic() - start, 3)
    return rec


def _prompt_tokens(rec):
    if rec is None or rec.get("status") != "ok":
        return None
    usage = (rec.get("response") or {}).get("usage") or {}
    value = usage.get("prompt_tokens")
    return int(value) if isinstance(value, (int, float)) else None


def _skipped(reason):
    return {"status": "skipped", "skip_reason": reason, "image": None, "text": None, "text_sha256": None,
            "sampling": None, "request_bytes": None, "response": None, "error": None, "seconds": None}


async def probe_one(row, args, endpoint, groups):
    q = _query(row)
    uid = q["prompt_uid"]
    if q.get("murdoku_observation") != "vision":
        raise ValueError(f"{uid}: the perception probe needs a vision row")
    if q.get("murdoku_view", "board") != "board":
        raise ValueError(f"{uid}: the probe reads S1 board rows; murdoku_view {q.get('murdoku_view')!r}")
    case_id = q.get("paired_case_id") or uid.split("-vision")[0]
    W, H = q["murdoku_case"]["scene"]["W"], q["murdoku_case"]["scene"]["H"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = _now()

    # Inputs of every requested group (ValueError -> run_episodes failure record).
    own_url = _image_url(q)
    own_src = own_url if not own_url.startswith("data:") else "data URL"
    own = None
    if any(GROUPS[g]["image"] in ("own", "own2x") for g in groups):
        own = _read_asset(own_url, args.asset_root)
    full_dir = os.environ.get("PROBE_FULL_DIR") or ""
    images, skips = {}, {}
    for g in groups:
        kind = GROUPS[g]["image"]
        if kind == "own":
            images[g] = (own, own_src, None)
        elif kind == "own2x":
            images[g] = (await _upscaled(own), f"2x nearest of {own_src}", None)
        elif kind == "shuffled":
            perm_path = os.environ.get("PROBE_PERMUTATION")
            if not perm_path:
                raise ValueError("S-off needs PROBE_PERMUTATION (vision_prep.py data writes it)")
            perm = load_permutation(perm_path)
            pair = perm.get("pairs", {}).get(case_id)
            if pair is None:
                if case_id in perm.get("singletons", []):
                    skips[g] = "no other puzzle of this size"
                    continue
                raise ValueError(f"{case_id} is neither paired nor a singleton in {perm_path}")
            data = _read_asset(pair["image"], args.asset_root)
            if pair.get("sha256") and _sha(data) != pair["sha256"]:
                raise ValueError(f"{pair['image']}: sha256 differs from {perm_path}")
            images[g] = (data, pair["image"], pair.get("image_case"))
        elif kind == "full":
            path = _full_image(full_dir, case_id)
            if path is None:
                skips[g] = ("PROBE_FULL_DIR is empty" if not full_dir
                            else f"no {case_id}-full-fluent.png under {full_dir}/images")
                continue
            images[g] = (path.read_bytes(), str(path), None)
    sizes = {g: tuple(image_tokens.png_size(data)) for g, (data, _, _) in images.items()}
    expected, source = ({}, None)
    if sizes:
        expected, source = await expected_image_tokens(set(sizes.values()), args, groups)
    vtext = G.vision_text(q)
    texts = {"vision": vtext}
    if "T-off" in groups:
        texts["text"] = G.text_text(q, G.scene_block(q))
    if "VF-off" in images:
        texts["full"] = G.full_text(q)

    records = {}
    for g in GROUPS:
        if g not in groups:
            records[g] = _skipped("not in PROBE_GROUPS")
            continue
        if g in skips:
            records[g] = _skipped(skips[g])
            continue
        spec = GROUPS[g]
        text = texts[spec["text"]]
        image = None
        info = None
        if spec["image"] is not None:
            image, src, image_case = images[g]
            w, h = sizes[g]
            info = {"source": src, "sha256": _sha(image), "width": w, "height": h,
                    "expected_tokens": expected[(w, h)]}
            if image_case:
                info["image_case"] = image_case
        rec = {"status": None, "skip_reason": None, "image": info, "text": text, "text_sha256": _sha(text.encode())}
        rec.update(await _send(endpoint, spec, text, image, args))
        records[g] = rec

    # Canary: image tokens measured as the prompt difference to the no-image request.
    canary_requests = {}
    needed = {CANARY_BASE[g] for g in records if g in CANARY_BASE and records[g]["status"] == "ok"}
    if "N" in needed and "N-off" not in groups:
        canary_requests["N"] = await _send(endpoint, CANARY_REQUESTS["N"], vtext, None, args)
    if "NF" in needed:
        canary_requests["NF"] = await _send(endpoint, CANARY_REQUESTS["NF"], texts["full"], None, args)
    if "N1" in needed:  # KIT_PROBE_EXTRA=d1 only
        canary_requests["N1"] = await _send(endpoint, CANARY_REQUESTS["N1"], vtext, None, args)
    base = {"N": _prompt_tokens(records["N-off"]) if "N-off" in groups else _prompt_tokens(canary_requests.get("N")),
            "NF": _prompt_tokens(canary_requests.get("NF"))}
    if "N1" in CANARY_REQUESTS:
        base["N1"] = _prompt_tokens(canary_requests.get("N1"))
    checks = {}
    for g, b in CANARY_BASE.items():
        rec = records[g]
        if rec["status"] != "ok":
            continue
        got = _prompt_tokens(rec)
        measured = None if got is None or base[b] is None else got - base[b]
        want = rec["image"]["expected_tokens"]
        checks[g] = {"measured": measured, "expected": want, "ok": None if measured is None else measured == want}
    oks = [c["ok"] for c in checks.values()]
    canary = {
        "expected_source": source,
        "N_prompt_tokens": base["N"],
        "NF_prompt_tokens": base["NF"],
        "checks": checks,
        "ok": None if not oks or None in oks else all(oks),
        "requests": canary_requests,
    }
    if "N1" in CANARY_REQUESTS:
        canary["N1_prompt_tokens"] = base["N1"]

    result = {
        "schema": RESULT_SCHEMA,
        "uid": uid,
        "paired_case_id": case_id,
        "size": f"{W}x{H}",
        "band": q["murdoku_case"].get("target_band"),
        "run_name": os.environ.get("RUN_NAME"),
        "model": endpoint["model"],
        "lab": LAB,
        "sha256": {"perception_probe.py": _sha(Path(__file__).read_bytes()),
                   "probe_grading.py": G.source_sha256()},
        "rebuild_version": G.REBUILD_VERSION,
        "groups_requested": list(groups),
        "started_at": started,
        "finished_at": _now(),
        "groups": records,
        "canary": canary,
    }
    path = out / f"{uid}.probe.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(path)
    failed = [g for g, r in records.items() if r["status"] == "http_error"]
    failed += [name for name, r in canary_requests.items() if r["status"] == "http_error"]
    return uid, failed


async def main(args):
    groups = parse_groups(os.environ.get("PROBE_GROUPS"))
    endpoint = json.loads(Path(args.endpoint).read_text())
    rows = _rows(args.input)
    if not rows:
        raise ValueError(f"{args.input}: no rows")
    failed = []
    for row in rows:
        uid, bad = await probe_one(row, args, endpoint, groups)
        failed += [f"{uid}:{g}" for g in bad]
    if failed:
        raise RuntimeError(f"probe groups failed: {failed}")


if __name__ == "__main__":
    asyncio.run(main(p.parse_args()))
