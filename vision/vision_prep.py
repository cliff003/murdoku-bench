#!/usr/bin/env python3
"""Build the screenshot query files of the visual smoke test: V data, VT, VX and VX-T rows.

Subcommands (docs/vision.md):

  data   the (split, vision) rows of the released dataset, unchanged and in file order, plus
         probe_permutation.json for the perception probe's S-off group: within each board size,
         the cases sorted by paired_case_id, case i shows the image of case (i+1) mod n (a fixed
         derangement; a size with one case is a singleton and S-off skips it). Standard library.

  vt     VT rows (diagnostic: perfect perception): the vision row, image kept, with the paired
         text row's COMPACT SCENE block appended to the first text part of the user message as
         "\\nSCENE\\n" + block + "\\n". The vision text already ends with "\\n", so this repeats
         the text view's "\\n\\nSCENE\\n<block>\\n" spacing. uid <case>-vision-vt.

  vx     The same append (--mode append, uid <case>-vision-vx) or a replacement of the true block
         in the paired text row (--mode replace, uid <case>-vxt), with the block rebuilt from the
         model's own perception-probe transcription (group V-off): parse_response -> rebuild ->
         render_scene_compact (probe_grading.py, shared with P* in vision_report.py grade-probe).
         A transcription that cannot be rebuilt is a fallback_v row: no VX / VX-T row is written
         and its result is taken from V. --selftest uses the true transcription, which must give
         the true block for every case.

  full   not supported: this track shows the board only.

vt and vx import Murdoku Lab and assert the pinned commit (lab_commit.py); run them with the
grader's Python (at the commit in env/pins.env). data needs only the standard library.

Examples, from the repository root ($PYTHON is the grader's Python); scripts/prepare_sets.sh runs the first two:
    $PYTHON vision/vision_prep.py data data/hf/query_rollouts.jsonl \\
        --out data/validation.vision.jsonl --expect 106
    $PYTHON vision/vision_prep.py vt --shards-dir data/validation-vision-s4 \\
        --text data/hf/query_rollouts.jsonl
    $PYTHON vision/vision_prep.py vx --mode append --selftest \\
        --base data/validation.vision.jsonl --out data/vx-selftest.jsonl
    $PYTHON vision/vision_prep.py vx --mode append \\
        --probe 'runs/qwen3.8-27b-think.probe.vision/*' --base data/validation-vision-k3 \\
        --out data/smoke-vx24.qwen3.8-27b-think.jsonl
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

PERMUTATION_SCHEMA = "kit.probe-permutation/1"
VX_STATUS_SCHEMA = "kit.vx-status/1"
PERMUTATION_RULE = ("within each board size, paired_case_ids sorted ascending; "
                    "case i shows the image of case (i+1) mod n")
VT_PREFIX = "\nSCENE\n"
VT_SUFFIX = "\n"
# The text view puts the COMPACT SCENE block between these two markers (core/render.py compact).
TEXT_BLOCK_START = "\n\nSCENE\n"
TEXT_BLOCK_END = "\n\nCLUES"
SUFFIXES = {"vt": "-vt", "vx": "-vx"}
VXT_SUFFIX = "-vxt"
SUPERSEDED = ("full", "full106")
# Leak scan (plan section 6 #7): what a screenshot prompt must never contain.
LEAK_RE = re.compile(r"AREA LEGEND|PROP LEGEND|TERRAIN|DOORS|COMPACT SCENE|<title>")
FORBIDDEN_KEYS = frozenset({"scene", "cells", "area_of", "obj_of", "terrain_of", "walls", "props",
                            "terrains", "doors", "solution", "answer_key"})


class PrepError(Exception):
    """A check failed (exit 1)."""


class InputError(Exception):
    """Missing or unusable input (exit 2)."""


# ----------------------------------------------------------------------------- rows

def query_of(row):
    return row.get("query", row)


def read_lines(path):
    """[(raw line without newline, parsed row)] of a JSONL file."""
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append((line.rstrip("\n"), json.loads(line)))
    return out


def dump_row(row) -> str:
    return json.dumps(row, ensure_ascii=False)


def write_lines(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")
    tmp.replace(path)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text):
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_vision(query):
    return query.get("murdoku_observation", "text") == "vision"


def select(lines, observation, split):
    return [(raw, row) for raw, row in lines
            if (query_of(row).get("murdoku_observation", "text") == observation)
            and (not split or query_of(row).get("split") == split)]


def image_urls(query):
    return [part["image_url"]["url"] for message in query.get("messages", [])
            if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") == "image_url"]


def case_id(query):
    return query.get("paired_case_id") or query["prompt_uid"].split("-vision")[0].split(VXT_SUFFIX)[0]


def board_size(query):
    scene = query["murdoku_case"]["scene"]
    return f"{scene['W']}x{scene['H']}"


# ----------------------------------------------------------------------------- the shared block functions

def first_text_part(query):
    """(user message index, part index) of the first text part of the first user message with parts."""
    for i, message in enumerate(query["messages"]):
        if message.get("role") == "user" and isinstance(message.get("content"), list):
            for j, part in enumerate(message["content"]):
                if part.get("type") == "text":
                    return i, j
    raise PrepError(f"{query.get('prompt_uid')}: no user text part to extend")


def append_block(row, block: str, suffix: str):
    """The VT / VX row: a copy of the vision row with the block appended to its first user text part.

    The image part stays where it is and rollout is unchanged; only prompt_uid gets the suffix.
    """
    out = copy.deepcopy(row)
    query = query_of(out)
    if not is_vision(query):
        raise PrepError(f"{query.get('prompt_uid')}: VT/VX rows start from a vision row")
    i, j = first_text_part(query)
    text = query["messages"][i]["content"][j]["text"]
    if not text.endswith("\n"):
        raise PrepError(f"{query['prompt_uid']}: the vision text does not end with a newline")
    query["messages"][i]["content"][j]["text"] = text + VT_PREFIX + block + VT_SUFFIX
    query["prompt_uid"] = query["prompt_uid"] + suffix
    return out


def split_appended(row):
    """Inverse of append_block: (row without the block, block). The uid keeps its suffix.

    The block is everything after the LAST VT_PREFIX of the first text part (the vision text
    itself never contains it, see the leak checks); PrepError when the text does not end with
    VT_SUFFIX or carries no block.
    """
    out = copy.deepcopy(row)
    query = query_of(out)
    i, j = first_text_part(query)
    text = query["messages"][i]["content"][j]["text"]
    at = text.rfind(VT_PREFIX)
    if at < 0 or not text.endswith(VT_SUFFIX):
        raise PrepError(f"{query.get('prompt_uid')}: no appended SCENE block")
    block = text[at + len(VT_PREFIX):len(text) - len(VT_SUFFIX)]
    query["messages"][i]["content"][j]["text"] = text[:at]
    return out, block


def text_user(query):
    """(message index, text) of the text view's user message (a plain string)."""
    for i, message in enumerate(query["messages"]):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return i, message["content"]
    raise PrepError(f"{query.get('prompt_uid')}: no text user message")


def cut_text_block(query):
    """The COMPACT SCENE block of a text-view row, cut between "\\n\\nSCENE\\n" and "\\n\\nCLUES"."""
    _, text = text_user(query)
    if text.count(TEXT_BLOCK_START) != 1:
        raise PrepError(f"{query.get('prompt_uid')}: {TEXT_BLOCK_START!r} occurs "
                        f"{text.count(TEXT_BLOCK_START)} times in the text row")
    rest = text.split(TEXT_BLOCK_START, 1)[1]
    if TEXT_BLOCK_END not in rest:
        raise PrepError(f"{query.get('prompt_uid')}: no {TEXT_BLOCK_END!r} after the SCENE block")
    return rest.split(TEXT_BLOCK_END, 1)[0]


def replace_block(row, true_block: str, block: str, uid: str):
    """The VX-T row: a copy of the paired text row with its true block replaced by block (exactly once)."""
    out = copy.deepcopy(row)
    query = query_of(out)
    i, text = text_user(query)
    count = text.count(true_block)
    if count != 1:
        raise PrepError(f"{query['prompt_uid']}: the true block occurs {count} times in the text row")
    new = text.replace(true_block, block)
    if block != true_block and new.count(true_block):
        raise PrepError(f"{query['prompt_uid']}: the true block still occurs after the replacement")
    query["messages"][i]["content"] = new
    query["prompt_uid"] = uid
    return out


def leak_hits(text):
    return sorted(set(LEAK_RE.findall(text or "")))


def vision_texts(query):
    """Every text the model sees in a row's messages (system and user, all parts)."""
    out = []
    for message in query.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            out.extend(part.get("text", "") for part in content if part.get("type") == "text")
    return out


def check_vision_row(query):
    hits = sorted({hit for text in vision_texts(query) for hit in leak_hits(text)})
    if hits:
        raise PrepError(f"{query['prompt_uid']}: the vision text contains {hits}")


# ----------------------------------------------------------------------------- data

def receipt_files(asset_root):
    path = Path(asset_root) / "receipt.json"
    if not path.is_file():
        return None, None
    receipt = json.loads(path.read_text(encoding="utf-8"))
    return receipt.get("files") or {}, receipt.get("revision")


def image_sha(url, asset_root, receipt):
    """sha256 of one image: the receipt's value (checked against the file when it exists) or computed."""
    path = Path(asset_root) / url
    if receipt is not None:
        if url not in receipt:
            raise InputError(f"{url} is not in {Path(asset_root) / 'receipt.json'}")
        if path.is_file() and sha256_file(path) != receipt[url]:
            raise PrepError(f"{path}: sha256 differs from receipt.json")
        return receipt[url], "receipt"
    if not path.is_file():
        raise InputError(f"{path} does not exist and there is no receipt.json under {asset_root}")
    return sha256_file(path), "computed"


def permutation(rows, asset_root, receipt):
    """probe_permutation.json content (without the input fields) for vision query rows."""
    by_size = OrderedDict()
    for row in rows:
        query = query_of(row)
        by_size.setdefault(board_size(query), []).append(query)
    sizes, singletons, pairs = OrderedDict(), [], OrderedDict()
    sources = set()
    for size in sorted(by_size, key=lambda s: tuple(int(x) for x in s.split("x"))):
        members = sorted(by_size[size], key=case_id)
        sizes[size] = len(members)
        if len(members) == 1:
            singletons.append(case_id(members[0]))
            continue
        for i, query in enumerate(members):
            other = members[(i + 1) % len(members)]
            url = image_urls(other)[0]
            digest, source = image_sha(url, asset_root, receipt)
            sources.add(source)
            pairs[case_id(query)] = {"image_case": case_id(other), "image": url, "sha256": digest}
    return {"rule": PERMUTATION_RULE, "sizes": sizes, "singletons": singletons,
            "sha256_source": "+".join(sorted(sources)) or None,
            "pairs": OrderedDict(sorted(pairs.items()))}


def cmd_data(args):
    lines = read_lines(args.input)
    kept = select(lines, "vision", args.split)
    if args.expect is not None and len(kept) != args.expect:
        raise PrepError(f"{args.input}: {len(kept)} ({args.split or 'any split'}, vision) rows, expected {args.expect}")
    if not kept:
        raise InputError(f"{args.input}: no ({args.split or 'any split'}, vision) rows")
    uids = [query_of(row)["prompt_uid"] for _, row in kept]
    duplicates = sorted({uid for uid in uids if uids.count(uid) > 1})
    if duplicates:
        raise PrepError(f"duplicate prompt_uid values: {duplicates[:5]}")
    cases = [case_id(query_of(row)) for _, row in kept]
    if len(set(cases)) != len(cases):
        raise PrepError("two vision rows share a paired_case_id")
    for _, row in kept:
        query = query_of(row)
        uid = query["prompt_uid"]
        if not uid.endswith("-vision"):
            raise PrepError(f"{uid}: a released vision uid ends with -vision")
        urls = image_urls(query)
        if len(urls) != 1:
            raise PrepError(f"{uid}: {len(urls)} image parts, expected 1")
        url = urls[0]
        if not url.startswith("images/") or Path(url).is_absolute() or ".." in Path(url).parts:
            raise PrepError(f"{uid}: image URL {url!r} is not a relative images/... path")
    asset_root = Path(args.asset_root or os.environ.get("ASSET_ROOT") or Path(args.input).resolve().parent)
    receipt, revision = receipt_files(asset_root)
    perm = permutation([row for _, row in kept], asset_root, receipt)
    out = Path(args.out)
    write_lines(out, [raw for raw, _ in kept])
    perm_path = Path(args.permutation) if args.permutation else out.parent / "probe_permutation.json"
    payload = OrderedDict([("schema", PERMUTATION_SCHEMA), ("input", str(Path(args.input).resolve())),
                           ("input_sha256", sha256_file(args.input)), ("output", str(out.resolve())),
                           ("output_sha256", sha256_file(out)), ("receipt_revision", revision)])
    payload.update(perm)
    write_json(perm_path, payload)
    print(f"wrote {len(kept)} vision rows to {out}")
    print(f"wrote {perm_path}: {len(perm['pairs'])} paired cases, singletons {perm['singletons']}, "
          f"sizes {dict(perm['sizes'])}")
    return 0


# ----------------------------------------------------------------------------- lab-backed steps

def lab_modules():
    """Assert the pinned Murdoku Lab commit, then return (lab info, probe_grading)."""
    from lab_commit import assert_lab_commit

    info = assert_lab_commit("vision_prep")
    import probe_grading

    return info, probe_grading


def text_rows_by_case(path, split):
    rows = OrderedDict()
    for raw, row in select(read_lines(path), "text", split):
        key = case_id(query_of(row))
        if key in rows:
            raise PrepError(f"{path}: two text rows for case {key}")
        rows[key] = row
    return rows


def true_block(G, v_query, t_row):
    """scene_block of the paired text row, checked against the row's own text and the vision row's case."""
    t_query = query_of(t_row)
    if v_query["murdoku_case"] != t_query["murdoku_case"]:
        raise PrepError(f"{v_query['prompt_uid']}: murdoku_case differs from the paired text row")
    block = G.scene_block(t_query)
    _, text = text_user(t_query)
    if text.count(block) != 1:
        raise PrepError(f"{t_query['prompt_uid']}: the true block occurs {text.count(block)} times in the text row")
    if cut_text_block(t_query) != block:
        raise PrepError(f"{t_query['prompt_uid']}: render_scene_compact differs from the text row's SCENE block")
    if G.scene_block(v_query) != block:
        raise PrepError(f"{v_query['prompt_uid']}: the vision row's case renders a different block")
    return block


def vision_base(path, split):
    """Vision rows of --base: a shard directory (its smoke.jsonl) or a JSONL file."""
    path = Path(path)
    if path.is_dir():
        path = path / "smoke.jsonl"
    if not path.is_file():
        raise InputError(f"{path} does not exist")
    rows = [row for _, row in select(read_lines(path), "vision", split)]
    if not rows:
        raise InputError(f"{path}: no ({split or 'any split'}, vision) rows")
    for row in rows:
        uid = query_of(row)["prompt_uid"]
        if not uid.endswith("-vision"):
            raise PrepError(f"{uid}: base rows are released vision rows (uid <case>-vision)")
        if query_of(row).get("murdoku_view", "board") != "board":
            raise PrepError(f"{uid}: S2 rows are not supported in P0")
    return path, rows


def cmd_vt(args):
    _, G = lab_modules()
    if args.shards_dir:
        source = Path(args.shards_dir) / "smoke.jsonl"
    else:
        source = Path(args.vision)
    if not source.is_file():
        raise InputError(f"{source} does not exist")
    lines = select(read_lines(source), "vision", args.split)
    if not lines:
        raise InputError(f"{source}: no vision rows")
    texts = text_rows_by_case(args.text, args.split)
    vt_lines = []
    for raw, row in lines:
        query = query_of(row)
        check_vision_row(query)
        key = case_id(query)
        if key not in texts:
            raise InputError(f"{query['prompt_uid']}: no paired text row in {args.text}")
        block = true_block(G, query, texts[key])
        vt_lines.append(dump_row(append_block(row, block, SUFFIXES["vt"])))
    n = len(lines)
    if args.shards_dir:
        both = Path(args.shards_dir) / f"smoke-vt{2 * n}.jsonl"
        only = Path(args.shards_dir) / f"smoke-vt-only{n}.jsonl"
        write_lines(both, [raw for raw, _ in lines] + vt_lines)
        write_lines(only, vt_lines)
        print(f"wrote {both} ({n} V + {n} VT rows) and {only} ({n} VT rows)")
    else:
        write_lines(args.out, vt_lines)
        print(f"wrote {n} VT rows to {args.out}")
    return 0


def run_of(run_name):
    """Model run of a probe run name: the part before ".probe." (or a trailing ".probe")."""
    if not run_name:
        return None
    name = run_name.split(".probe.")[0]
    return re.sub(r"\.probe(-smoke)?(-r\d+)?$", "", name)


def probe_files(pattern):
    found = []
    for hit in sorted(glob.glob(pattern)) or ([pattern] if Path(pattern).exists() else []):
        path = Path(hit)
        if path.is_dir():
            found.extend(sorted(path.rglob("*.probe.json")))
        elif path.name.endswith(".probe.json"):
            found.append(path)
    return found


def load_probes(pattern, group, uids):
    """{uid: (path, probe)} for the base uids; InputError lists every uid without an ok group."""
    by_uid = {}
    for path in probe_files(pattern):
        try:
            probe = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise InputError(f"{path}: not JSON ({exc})")
        uid = probe.get("uid")
        if uid not in uids:
            continue
        ok = ((probe.get("groups") or {}).get(group) or {}).get("status") == "ok"
        rank = (ok, probe.get("finished_at") or "", str(path))
        if uid not in by_uid or rank > by_uid[uid][0]:
            by_uid[uid] = (rank, path, probe)
    missing = [uid for uid in uids if uid not in by_uid or not by_uid[uid][0][0]]
    if missing:
        raise InputError(f"no probe file with group {group} ok for {len(missing)} of {len(uids)} base rows "
                         f"(rerun the probe first): {missing}")
    return {uid: (path, probe) for uid, (_, path, probe) in by_uid.items()}


def cmd_vx(args):
    info, G = lab_modules()
    base_path, base_rows = vision_base(args.base, args.split)
    texts = None
    if args.mode == "replace":
        if not args.text:
            raise InputError("--mode replace needs --text (the paired text rows)")
        texts = text_rows_by_case(args.text, args.split)
    elif args.text:
        texts = text_rows_by_case(args.text, args.split)
    uids = [query_of(row)["prompt_uid"] for row in base_rows]
    if args.selftest:
        run = args.run or "selftest"
        probes = {}
    else:
        probes = load_probes(args.probe, args.group, uids)
        runs = sorted({str(run_of(probe.get("run_name"))) for _, probe in probes.values()})
        if len(runs) != 1:
            raise InputError(f"the probe files come from several runs: {runs}; pass one model's results")
        run = args.run or runs[0]
        if run in ("None", ""):
            raise InputError("the probe files carry no run_name; pass --run")

    entries = OrderedDict()
    out_lines = []
    selftest_problems = []
    for row in base_rows:
        query = query_of(row)
        uid = query["prompt_uid"]
        key = case_id(query)
        check_vision_row(query)
        t_row = None
        if texts is not None:
            if key not in texts:
                raise InputError(f"{uid}: no paired text row in {args.text}")
            t_row = texts[key]
            tb = true_block(G, query, t_row)
        else:
            tb = G.scene_block(query)
        uid_out = uid + SUFFIXES["vx"] if args.mode == "append" else key + VXT_SUFFIX
        if args.selftest:
            content = json.dumps(G.truth(query))
            probe_file = None
        else:
            path, probe = probes[uid]
            response = probe["groups"][args.group].get("response") or {}
            content = response.get("content")
            probe_file = str(path)
        obj, parse_error = G.parse_response(content)
        res = G.rebuild(obj, query)
        entry = OrderedDict([
            ("uid_out", uid_out), ("status", None), ("reason", None), ("code", None),
            ("vx_block_exact", None), ("scene_equal", None), ("board_exact", None), ("p_star", None),
            ("block_sha256", None), ("true_block_sha256", sha256_text(tb)), ("notes", list(res.notes)),
            ("probe_file", probe_file), ("response_sha256", sha256_text(content)),
        ])
        if obj is not None:
            entry["board_exact"] = bool(G.grade(obj, query).get("board_exact"))
            entry["p_star"] = bool(G.solvable(obj, query, time_limit_s=args.time_limit).get("solvable"))
        if res.case is None:
            entry.update(status="fallback_v", reason=parse_error if obj is None else res.reason, code=res.code)
            entries[key] = entry
            if args.selftest:
                selftest_problems.append(f"{uid}: {res.code} ({entry['reason']})")
            continue
        block = G.scene_block(query, res.case)
        exact = block == tb
        same = bool(G.scene_equal(res.case, query))
        entry.update(status="ok", vx_block_exact=exact, scene_equal=same, block_sha256=sha256_text(block))
        if exact != same:
            raise PrepError(f"{uid}: vx_block_exact {exact} but scene_equal {same} (plan section 6 #13)")
        if args.mode == "append":
            new = append_block(row, block, SUFFIXES["vx"])
        else:
            new = replace_block(t_row, tb, block, uid_out)
        out_lines.append(dump_row(new))
        entries[key] = entry
        if args.selftest:
            if not exact:
                selftest_problems.append(f"{uid}: the rebuilt block differs from the true block")
            if args.mode == "append":
                reference = append_block(row, tb, SUFFIXES["vt"])
                query_of(reference)["prompt_uid"] = uid_out
            else:
                reference = copy.deepcopy(t_row)
                query_of(reference)["prompt_uid"] = uid_out
            if new != reference:
                which = "VT row" if args.mode == "append" else "text row"
                selftest_problems.append(f"{uid}: the {which} and the selftest row differ beyond the uid")

    n = len(base_rows)
    usable = sum(1 for e in entries.values() if e["status"] == "ok")
    threshold = args.threshold if args.threshold is not None else math.ceil(n / 2)
    out = Path(args.out)
    write_lines(out, out_lines)
    status_path = Path(args.status) if args.status else out.parent / f"vx_status.{run}.{args.mode}.json"
    status = OrderedDict([
        ("schema", VX_STATUS_SCHEMA), ("mode", args.mode), ("run", run), ("group", args.group),
        ("selftest", bool(args.selftest)), ("lab", info), ("rebuild_version", G.REBUILD_VERSION),
        ("rebuild_sha256", G.source_sha256()),
        ("base", str(base_path.resolve())), ("base_sha256", sha256_file(base_path)),
        ("text", str(Path(args.text).resolve()) if args.text else None),
        ("text_sha256", sha256_file(args.text) if args.text else None),
        ("probe_glob", None if args.selftest else args.probe),
        ("output", str(out.resolve())), ("output_sha256", sha256_file(out)),
        ("rows", n), ("usable", usable), ("fallback", n - usable), ("threshold", threshold),
        ("threshold_met", usable >= threshold), ("entries", entries),
    ])
    write_json(status_path, status)
    codes = OrderedDict()
    for e in entries.values():
        if e["status"] != "ok":
            codes[e["code"]] = codes.get(e["code"], 0) + 1
    exact = sum(1 for e in entries.values() if e["vx_block_exact"])
    print(f"usable {usable}/{n} (threshold {threshold}, {'met' if usable >= threshold else 'NOT met'}; "
          f"reported only, gate G3 is vision_report.py check #13); block exact {exact}/{n}; "
          f"fallback codes {dict(codes)}")
    print(f"wrote {len(out_lines)} rows to {out} and {status_path}")
    if args.selftest:
        if selftest_problems or usable != n:
            for problem in selftest_problems:
                print("selftest: " + problem, file=sys.stderr)
            raise PrepError(f"selftest failed: {len(selftest_problems)} problems")
        print(f"selftest ({args.mode}): {n}/{n} identical")
    return 0


# ----------------------------------------------------------------------------- CLI

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data", help="vision rows and probe_permutation.json (standard library)")
    d.add_argument("input", help="released query JSONL (data/hf/query_rollouts.jsonl)")
    d.add_argument("--out", required=True, help="output JSONL of the (split, vision) rows")
    d.add_argument("--permutation", help="output path (default: <out dir>/probe_permutation.json)")
    d.add_argument("--split", default="validation", help="'' keeps every split")
    d.add_argument("--expect", type=int, help="required row count (106 for the validation split)")
    d.add_argument("--asset-root", help="directory holding images/ and receipt.json "
                                        "(default: $ASSET_ROOT, else the input's directory)")
    d.set_defaults(func=cmd_data)

    t = sub.add_parser("vt", help="VT rows: vision row + the true COMPACT SCENE block (lab)")
    where = t.add_mutually_exclusive_group(required=True)
    where.add_argument("--shards-dir", help="writes smoke-vt{2n}.jsonl and smoke-vt-only{n}.jsonl next to its smoke.jsonl")
    where.add_argument("--all", action="store_true", help="VT rows of every row of --vision, to --out")
    t.add_argument("--vision", help="vision rows (with --all)")
    t.add_argument("--text", required=True, help="paired text rows (query_rollouts.jsonl or any file holding them)")
    t.add_argument("--out", help="output JSONL (with --all)")
    t.add_argument("--split", default="validation")
    t.set_defaults(func=cmd_vt)

    x = sub.add_parser("vx", help="VX (append) or VX-T (replace) rows from the model's own transcription (lab)")
    x.add_argument("--mode", choices=["append", "replace"], required=True)
    source = x.add_mutually_exclusive_group(required=True)
    source.add_argument("--probe", help="glob of probe result directories or *.probe.json files of ONE model")
    source.add_argument("--selftest", action="store_true", help="use the true transcription of every case")
    x.add_argument("--group", default="V-off", help="probe group whose response is transcribed (pre-registered: V-off)")
    x.add_argument("--base", required=True, help="vision rows: a shard directory (its smoke.jsonl) or a JSONL file")
    x.add_argument("--text", help="paired text rows (required for --mode replace)")
    x.add_argument("--out", required=True, help="output JSONL; only usable rows are written")
    x.add_argument("--status", help="status JSON (default: <out dir>/vx_status.<run>.<mode>.json)")
    x.add_argument("--run", help="model run name (default: the probe run name before '.probe.'; 'selftest')")
    x.add_argument("--threshold", type=int, help="usable rows needed for gate G3 (default ceil(n/2)); reported only")
    x.add_argument("--time-limit", type=float, default=20.0, help="CP-SAT seconds per case for P*")
    x.add_argument("--split", default="validation")
    x.set_defaults(func=cmd_vx)

    for name in SUPERSEDED:
        sub.add_parser(name, help="not supported")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUPERSEDED:  # this track shows the board only
        print(f"error: '{argv[0]}' is not supported: this track shows the board only", file=sys.stderr)
        return 2
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "vt" and args.all and not (args.vision and args.out):
        parser.error("vt --all needs --vision and --out")
    try:
        return args.func(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except PrepError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
