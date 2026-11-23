#!/usr/bin/env python3
"""Acceptance checks, paired comparisons and probe grading of the screenshot track.

Subcommands (docs/vision.md):

  check        the acceptance checks on shard result directories (run_shard.sh
               output: manifest.json, done.json, attempts/). Blocking checks 1-8 and 13 stop the
               run when they FAIL; 9-12 are reported only; 14-19 (S2) are N/A, and FAIL
               when S2 rows appear, because this track does not support them. Exit 1 when a blocking
               check fails, 2 on unusable input, 0 otherwise. Standard library, except #7(b)/(d)
               (VT and VX-T rows), which render the true COMPACT SCENE block with the pinned lab.
  compare      T / VT / VX / VX-T / V paired by paired_case_id (summarize.py pairs by uid, which
               never matches across views). VX and VX-T rows whose transcription fell back
               (vx_status fallback_v) take the V result (intention to treat); the usable rows
               alone are reported as VX-PP / VX-T-PP. Solved: exact McNemar. Placement accuracy
               and clue rate: paired Wilcoxon signed-rank. Standard library.
  grade-probe  grades every ok group of every <uid>.probe.json: parse_response, grade
               (board_exact and the per-layer scores), solvable (P*), and for VF grade_full.
               Needs the pinned lab (asserted at start).
  probe-stats  probe measurement validity from the raw probe files and an existing grades.jsonl:
               parse and truncation counts per group, the uniform 7/8 gate, N/A metrics for
               groups that fail it, image dependence (V-off > S-off) and the derived contrasts.
               Standard library.
  image-stats  PNG sizes, scaling, processor image tokens per probe group and per V / VT episode
               (joined to the probe images by URL and sha256), new frames, processor info.
               Standard library.
  failures     a mutually exclusive failure type per T / V / VT episode (strict scores unchanged),
               non-exclusive flags and tool-observation error classes. Standard library.
  revalidate   a kit.vision-check/2 report from an existing (older) checks.json: the checks
               that need logs from the GPU host are carried over, #8 is recomputed with the uniform gate,
               and coverage and measurement validity are added. Standard library.

Acceptance layers (kit.vision-check/2): "execution_complete" (no blocking check except #8
failed), "coverage_complete" (every planned episode and probe record is present and scored) and
"measurement_valid" (the default probe passes the parse gate and image dependence; episodes are
scored). "ok" keeps its old formula (no blocking check failed); it is not a coverage or measurement
flag, and an exit code of 1 from check no longer implies an execution failure: read
execution_complete.

check reads the per-episode logs of vision_bench.py (<uid>.frames.jsonl, <uid>.tokenize.jsonl).
They are large, so run check on the machine that holds the results.

Examples, from the repository root ($PYTHON is the grader's Python):
    $PYTHON vision/vision_report.py check runs/*.vision-smoke/* \\
        --vx data/vx_status.*.json --out vision-check.json
    python3 vision/vision_report.py compare runs/qwen3.8-27b-think.native*/* \\
        --queries data/hf/query_rollouts.jsonl --vx data/vx_status.qwen3.8-27b-think.*.json --out compare
    $PYTHON vision/vision_report.py grade-probe runs/*.probe.*/* \\
        --queries data/validation.vision.jsonl --out grades
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))
sys.path.insert(1, str(KIT_DIR.parent / "bench"))  # summarize.py, shared with the text track

import probe_grading as G  # noqa: E402  (standard library core; the lab is imported lazily)
import summarize  # noqa: E402
import vision_prep as VP  # noqa: E402

CHECK_SCHEMA = "kit.vision-check/2"
PROBE_VALIDITY_SCHEMA = "kit.probe-validity/1"
IMAGE_STATS_SCHEMA = "kit.image-stats/1"
FAILURES_SCHEMA = "kit.episode-failures/1"
VX_STATUS_SCHEMA = VP.VX_STATUS_SCHEMA
FAILURE_TERMINATIONS = {"invalid_input", "request_or_environment_failure"}
PROFILES = ("lab", "teacher", "native", "probe")
# Plan section 6 #11: valid_calls / errors of the full text native runs on the same 8 puzzles.
REFERENCE_SMOKE8 = {"qwen3.8-27b-think": (88, 11), "qwen3.5-27b-think": (115, 6),
                    "qwen3.5-9b-think": (294, 104), "qwen3.5-4b-think": (377, 143)}
# Probe measurement validity: one gate for every model and every group (no model-name list).
# A group is valid iff parsed >= ceil(7n/8) and truncated <= n - ceil(7n/8), n = ok + http_error.
# The 7/8 threshold is the plan's (section 6 #8 and probe gate item 2, there for T-off/V-off of the
# teacher and the 27B); applying it to every model, to S-off and to the non-core groups is a uniform
# extension adopted after the 10-22 design review, not a pre-registered rule.
PROBE_GATE = (7, 8)
CORE_PROBE_GROUPS = ("V-off", "T-off", "S-off")  # these gate the run-level default probe
PROBE_ROLES = OrderedDict([
    ("V-off", "primary perception measure"),
    ("T-off", "format control"),
    ("S-off", "image-dependence control"),
    ("V2-off", "scale-sensitivity arm"),
    ("V-on", "diagnostic arm"),
    ("N-off", "no-image control"),
])
PROBE_GROUP_ORDER = ("V-off", "V2-off", "V-on", "T-off", "S-off", "N-off", "VF-off")
NOT_REQUESTED = "not in PROBE_GROUPS"  # perception_probe.py skip reason of a group nobody asked for
V_ON_CAVEAT = "differs in thinking, temperature and max_tokens; not a thinking effect"
PSTAR_CAVEAT = ("co-occurrence with this one-shot transcription protocol; not an upper bound and not a "
                "causal lower bound")
SCALE_LABEL = "exploratory sensitivity analysis"
STOOD_ON = "which cannot be stood on."  # environment/state.py:66-67 (check observations)
# The vision harness's argument checks (environment/validation.py:14-102 at 52f85f1).
VALIDATION_ERRORS = frozenset({
    "note must be an object", "unknown presentation note field",
    "summary must be text, at most 1200 characters", "clue_ids must name visible clues",
    "focus_cells must name squares on this board", "focus_person must be a canonical character symbol",
    "action arguments must be an object", "unknown action or arguments",
    "unknown person; use a cast symbol or name", "cell must be a coordinate such as b1",
    "coordinate is outside this board", "placements must map people to coordinates",
    "a person appears twice through name aliases", "answer must be one line of text",
})
# environment/queries.py frame_message at 52f85f1 (pinned by the commit assertion).
FRAME_TEXT = "Current board, revision {}."
FRAME_TEXT_RE = re.compile(r"Current board, revision \d+\.")
PRIVATE_OBSERVATION_KEYS = ("score", "reward", "final_state_variable")  # harness public filter
ECHO_TOOLS = ("run_python", "workspace", "memory")  # their output can repeat the model's own words
CANARY_GROUPS = ("V-off", "V2-off", "S-off", "VF-off")
SLOW_TOKENIZE_SECONDS = 10.0
CONDITIONS = ("T", "VT", "VX", "VX-T", "V")
COMPARISONS = (("T", "VT"), ("VT", "VX"), ("VX", "V"), ("T", "V"), ("VT", "V"),
               ("T", "VX-T"), ("VX", "VX-T"), ("VT", "VX-PP"), ("T", "VX-T-PP"))
MAX_LISTED = 30


class ReportError(Exception):
    """Unusable input (exit 2)."""


# ----------------------------------------------------------------------------- small helpers

def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _expected_commit():
    """The pinned lab commit (lab_commit.py); None when that module is missing."""
    try:
        from lab_commit import EXPECTED_LAB_COMMIT
    except ImportError:
        return None
    return EXPECTED_LAB_COMMIT


def condition_of(uid, query=None):
    """T / V / VT / VX / VX-T, or S2 for the full-page screenshot rows."""
    if (query or {}).get("murdoku_view", "board") == "full" or "-vision-full" in uid:
        return "S2"
    if uid.endswith("-vision-vt"):
        return "VT"
    if uid.endswith("-vision-vx"):
        return "VX"
    if uid.endswith("-vision"):
        return "V"
    if uid.endswith(VP.VXT_SUFFIX):
        return "VX-T"
    return "T"


def case_of(uid, query=None):
    if query and query.get("paired_case_id"):
        return query["paired_case_id"]
    for suffix in ("-vision-vt", "-vision-vx", "-vision", VP.VXT_SUFFIX):
        if uid.endswith(suffix):
            return uid[:-len(suffix)]
    return uid.split("-vision")[0]


def model_of(run_name, profile=None):
    """The model run of a run name <model>.<profile>[.<set>][-smoke][-rN]; replicates keep -rN."""
    names = [profile] if profile else []
    names += [p for p in PROFILES if p not in names]
    match = re.match(r"^(.*?)\.(" + "|".join(re.escape(p) for p in names) + r")(?=$|[.-])", run_name or "")
    model = match.group(1) if match else (run_name or "unknown")
    replicate = summarize.REPLICATE.match(run_name or "")
    return model + (f"-r{replicate['index']}" if replicate else "")


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def upper_bound(failures, n, alpha=0.05):
    """One-sided exact (Clopper-Pearson) upper bound of a failure rate: 1 - alpha**(1/n) when 0 failed."""
    if n == 0:
        return None
    if failures >= n:
        return 1.0
    low, high = failures / n, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        if binom_cdf(failures, n, mid) > alpha:
            low = mid
        else:
            high = mid
    return high


def wilcoxon_signed_rank(a, b):
    """Two-sided paired Wilcoxon signed-rank test of b - a (zero differences dropped, mid-ranks for ties).

    Exact distribution up to 25 non-zero differences, normal approximation with tie correction
    (no continuity correction) above. Returns {"n", "w_plus", "w_minus", "p", "method"}.
    """
    diffs = [y - x for x, y in zip(a, b) if y - x != 0]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "w_minus": 0.0, "p": 1.0, "method": "no differences"}
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks2 = [0] * n  # doubled mid-ranks (integers)
    ties = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks2[order[k]] = i + j + 2  # 2 * mean of ranks i+1..j+1
        ties.append(j - i + 1)
        i = j + 1
    w2 = sum(r for r, d in zip(ranks2, diffs) if d > 0)
    total2 = sum(ranks2)
    out = {"n": n, "w_plus": w2 / 2, "w_minus": (total2 - w2) / 2}
    if n <= 25:
        counts = Counter({0: 1})
        for r in ranks2:
            nxt = Counter(counts)
            for s, c in counts.items():
                nxt[s + r] += c
            counts = nxt
        size = 2 ** n
        lower = sum(c for s, c in counts.items() if s <= w2) / size
        upper = sum(c for s, c in counts.items() if s >= w2) / size
        out.update(p=min(1.0, 2 * min(lower, upper)), method="exact")
    else:
        mean = n * (n + 1) / 4
        var = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties) / 48
        z = (w2 / 2 - mean) / math.sqrt(var) if var > 0 else 0.0
        out.update(p=min(1.0, math.erfc(abs(z) / math.sqrt(2))), method="normal")
    return out


def _arguments(call):
    try:
        value = json.loads((call.get("function") or {}).get("arguments") or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _tool_name(call):
    return (call or {}).get("function", {}).get("name")


def iter_observations(record):
    """(event, call or None, observation) for every observation of a result record."""
    for event in record.get("events") or []:
        calls = event.get("tool_calls") or []
        observations = event.get("observations")
        if observations is None:
            observations = [event["observation"]] if isinstance(event.get("observation"), dict) else []
        for index, observation in enumerate(observations):
            call = calls[index] if calls and index < len(calls) else None
            yield event, call, observation


def board_calls(record):
    return sum(1 for event in record.get("events") or [] for call in event.get("tool_calls") or []
               if _tool_name(call) == "murdoku" and _arguments(call).get("action") == "board")


def image_requests(record):
    return sum(1 for _, _, obs in iter_observations(record) if isinstance(obs, dict) and obs.get("image_request"))


def _forbidden_keys(value, found=None):
    found = set() if found is None else found
    if isinstance(value, dict):
        for key, item in value.items():
            if key in VP.FORBIDDEN_KEYS:
                found.add(key)
            _forbidden_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _forbidden_keys(item, found)
    return found


def _model_output(event):
    parts = [event.get("text") or "", event.get("reasoning") or ""]
    parts += [(call.get("function") or {}).get("arguments") or "" for call in event.get("tool_calls") or []]
    return "\n".join(str(p) for p in parts)


# ----------------------------------------------------------------------------- loading

def load_query_index(path):
    """{prompt_uid: row} of a query JSONL (rows may be bare queries or {"query", "rollout"})."""
    if not path:
        return {}
    return {VP.query_of(row)["prompt_uid"]: row for row in _read_jsonl(path)}


def load_shard(directory, queries):
    """One shard directory with full result records, probe files, logs and its input rows."""
    directory = Path(directory)
    manifest = _read_json(directory / "manifest.json") if (directory / "manifest.json").is_file() else {}
    run = manifest.get("run_name") or directory.parent.name
    attempts = directory / "attempts"
    results, probes, frames, tokenize, audits = {}, {}, {}, {}, {}
    files = sorted(attempts.rglob("*")) if attempts.is_dir() else []
    for path in files:
        name = path.name
        if not path.is_file():
            continue
        if name.endswith(".probe.json"):
            probe = _read_json(path)
            probes[probe.get("uid") or name[:-len(".probe.json")]] = (path, probe)
        elif name.endswith(".frames.jsonl"):
            frames[name[:-len(".frames.jsonl")]] = (path, _read_jsonl(path))
        elif name.endswith(".tokenize.jsonl"):
            tokenize[name[:-len(".tokenize.jsonl")]] = (path, _read_jsonl(path))
        elif name.endswith(".vision_audit.json"):
            audits[name[:-len(".vision_audit.json")]] = _read_json(path)
        elif name.endswith(".json") and not name.endswith(summarize.SKIP_SUFFIXES) and name not in (
                "summary.json", "episodes.json", "vision_preflight.json"):
            record = _read_json(path)
            result = record.get("result") if isinstance(record, dict) else None
            if isinstance(result, dict) and result.get("case_id") == path.stem:
                results[path.stem] = (path, record)
    input_path = manifest.get("input")
    rows, planned_known = OrderedDict(), False
    if input_path and Path(input_path).is_file():
        for row in _read_jsonl(input_path):
            rows[VP.query_of(row)["prompt_uid"]] = row
        planned_known = True
    else:
        for uid in list(results) + list(probes):
            if uid in queries:
                rows[uid] = queries[uid]
    bench = manifest.get("bench_module") or "murdoku_lab.evaluation.tools"
    if bench.endswith("vision_bench"):
        kind = "vision"
    elif bench.endswith("perception_probe"):
        kind = "probe"
    elif any(condition_of(uid) == "VX-T" for uid in rows):
        kind = "vxt"  # text rows next to VX-T rows fail #2
    elif any(VP.is_vision(VP.query_of(row)) for row in rows.values()):
        kind = "harness-vision"  # screenshots through the plain harness: #2 fails
    else:
        kind = "text"
    preflight_path = attempts / "vision_preflight.json"
    done_path = directory / "done.json"
    return {
        "dir": str(directory), "run": run, "model": model_of(run, manifest.get("profile")),
        "manifest": manifest, "kind": kind, "rows": rows, "planned_known": planned_known,
        "planned": list(rows) if planned_known else sorted(set(results) | set(probes)),
        "results": results, "probes": probes, "frames": frames, "tokenize": tokenize, "audits": audits,
        "preflight": _read_json(preflight_path) if preflight_path.is_file() else None,
        "done": _read_json(done_path) if done_path.is_file() else None,
        "started_at": manifest.get("started_at", ""),
    }


def _is_shard(path):
    return (path / "manifest.json").is_file() or (path / "attempts").is_dir()


def load_shards(dirs, queries):
    """Shard directories; a directory that is not a shard but holds shards (a run directory,
    runs/<run>) stands for all of them."""
    shards, seen = [], set()
    for d in dirs:
        path = Path(d)
        found = [path] if _is_shard(path) else (
            sorted(child for child in path.iterdir() if child.is_dir() and _is_shard(child)) if path.is_dir() else [])
        for shard in found:
            key = shard.resolve()
            if key not in seen:
                seen.add(key)
                shards.append(load_shard(shard, queries))
    return shards


def load_vx_statuses(paths):
    statuses = []
    for path in paths or []:
        try:
            status = _read_json(path)
        except (OSError, ValueError) as exc:
            raise ReportError(f"--vx {path}: {exc}")
        if status.get("schema") != VX_STATUS_SCHEMA:
            raise ReportError(f"--vx {path}: schema {status.get('schema')!r}, expected {VX_STATUS_SCHEMA}")
        status["_path"] = str(path)
        statuses.append(status)
    return statuses


def status_for(statuses, mode, model):
    """The vx_status of this mode for a model run: its own, else a selftest status; None if ambiguous.

    vx_status "run" names the model run without a replicate suffix (vision_prep.py), while
    model_of keeps -rN for grouping; a replicate shard uses its model's status.
    """
    names = {model, re.sub(r"-r\d+$", "", model)} if model else {model}
    own = [s for s in statuses if s.get("mode") == mode and s.get("run") in names]
    if not own:
        own = [s for s in statuses if s.get("mode") == mode and s.get("selftest")]
    return own[0] if len(own) == 1 else None


# ----------------------------------------------------------------------------- check

def _check(number, name, kind, status, details):
    return OrderedDict([("id", number), ("name", name), ("kind", kind), ("status", status), ("details", details)])


def _verdict(problems, evaluated=True, na_reason=None):
    if not evaluated:
        return "N/A", {"reason": na_reason}
    return ("FAIL" if problems else "PASS"), {"problems": problems[:MAX_LISTED], "problem_count": len(problems)}


class LazyLab:
    """Murdoku Lab access for check #7(b)/(d): asserts the pinned commit at first use."""

    def __init__(self):
        self.info = None
        self.error = None

    def scene_block(self, query):
        if self.info is None and self.error is None:
            try:
                from lab_commit import assert_lab_commit

                self.info = assert_lab_commit("vision_report")
            except (SystemExit, Exception) as exc:  # reported as a #7 problem, not a crash
                self.error = f"lab unavailable: {exc}"
        if self.error:
            raise ReportError(self.error)
        return G.scene_block(query)


def _episode_shards(shards):
    return [s for s in shards if s["kind"] in ("vision", "vxt", "harness-vision")]


def check_1(shards):
    problems, per_shard = [], []
    total = failed = 0
    for shard in shards:
        if shard["kind"] == "text":
            continue
        done = shard["done"]
        if done is None:
            problems.append(f"{shard['dir']}: no done.json (job killed or timed out)")
        elif done.get("exit_status") != 0:
            problems.append(f"{shard['dir']}: done.json exit_status {done.get('exit_status')}")
        n = bad = 0
        for uid in shard["planned"]:
            n += 1
            entry = shard["results"].get(uid)
            if shard["kind"] == "probe":
                if uid not in shard["probes"]:
                    problems.append(f"{uid}: no {uid}.probe.json")
                    bad += 1
                elif entry is not None:
                    problems.append(f"{uid}: failure record ({(entry[1]['result'].get('error') or '')[:200]})")
                    bad += 1
                continue
            if entry is None:
                problems.append(f"{uid}: no result ({shard['dir']})")
                bad += 1
                continue
            result = entry[1]["result"]
            if result.get("termination") in FAILURE_TERMINATIONS or summarize.is_infra(result):
                problems.append(f"{uid}: {result.get('termination')} "
                                f"{(result.get('error') or '')[:200]}".rstrip())
                bad += 1
        if not shard["planned_known"]:
            problems.append(f"{shard['dir']}: input {shard['manifest'].get('input')!r} not readable; "
                            "missing episodes cannot be detected (run check where the input exists)")
        total += n
        failed += bad
        per_shard.append({"dir": shard["dir"], "kind": shard["kind"], "planned": n, "failed": bad})
    if not per_shard:
        return _check(1, "no failures, no missing episodes, job finished", "blocking", "N/A",
                      {"reason": "no screenshot, probe or VX-T shards"})
    status, details = _verdict(problems)
    bound = upper_bound(failed, total)
    details.update(episodes=total, failures=failed, shards=per_shard,
                   failure_rate_upper95=None if bound is None else round(bound, 4))
    return _check(1, "no failures, no missing episodes, job finished", "blocking", status, details)


def check_2(shards):
    problems, counted = [], Counter()
    for shard in shards:
        if shard["kind"] == "text":
            continue
        for uid, row in shard["rows"].items():
            query = VP.query_of(row)
            cond = condition_of(uid, query)
            if cond == "S2":
                continue
            counted[cond] += 1
            if cond in ("V", "VT", "VX"):
                names = [s.get("name") for s in query.get("tool_schemas") or []]
                if not VP.is_vision(query):
                    problems.append(f"{uid}: murdoku_observation is not vision")
                if "-vision" not in uid:
                    problems.append(f"{uid}: uid lacks -vision")
                if "case_note" not in names:
                    problems.append(f"{uid}: no case_note in tool_schemas")
                allowed = {"vision": ("V", "VT", "VX"), "probe": ("V",)}.get(shard["kind"], ())
                if cond not in allowed:
                    problems.append(f"{uid}: {cond} row in a {shard['kind']} shard "
                                    f"(bench_module {shard['manifest'].get('bench_module')})")
            elif cond == "VX-T":
                if VP.is_vision(query):
                    problems.append(f"{uid}: VX-T row is not text")
                if VP.image_urls(query):
                    problems.append(f"{uid}: VX-T row carries an image")
                if shard["kind"] != "vxt":
                    problems.append(f"{uid}: VX-T row in a {shard['kind']} shard")
            else:
                problems.append(f"{uid}: text row in a {shard['kind']} shard")
    status, details = _verdict(problems, bool(counted), "no screenshot or VX-T rows")
    if counted:
        details["rows"] = dict(counted)
    return _check(2, "row kinds, uids and tool schemas", "blocking", status, details)


def _lab_ok(lab, flags, who):
    problems = []
    lab = lab or {}
    expected = _expected_commit()
    if expected is None:
        problems.append(f"{who}: lab_commit.py is missing; the lab commit cannot be compared")
    elif lab.get("commit") != expected:
        problems.append(f"{who}: lab commit {lab.get('commit')} != {expected}")
    if lab.get("dirty"):
        problems.append(f"{who}: lab tree is dirty")
    if lab.get("source") != "git" and not flags["allow_test_stamp"]:
        problems.append(f"{who}: lab commit from {lab.get('source')!r}, not git (--allow-test-stamp for local tests)")
    return problems


PREFLIGHT_IMAGES = (0, 1, 2, 4)  # vision_bench.PREFLIGHT_IMAGES


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool)


def preflight_rule_problems(pre, who):
    """Re-checks a passed preflight written with the per-step rule (it has "whitespace"), from its
    own numbers: /tokenize == prompt_tokens per row, and every step k_prev -> k increases the count
    by exactly the expected tokens of the added images (expected_tokens by size), plus for 0 -> 1
    the template whitespace offset s; s = 0 when the text has no trailing whitespace, otherwise
    s = kept_with_images - kept_without_images with each 0 or trailing_tokens and
    kept_with_images >= kept_without_images, so s is 0 or trailing_tokens, never negative
    (vision_bench.py _template_whitespace). A measured record's three numbers are recomputed from its
    raw /tokenize counts and the 0- and 1-image rows:
        trailing_tokens     = counts.text_prompt - counts.core_prompt
        kept_without_images = rows[0].tokenize_count - counts.core_0_images
        kept_with_images    = rows[1].tokenize_count - counts.core_1_image
    and must equal the recorded values."""
    problems = []
    ws = pre.get("whitespace")
    if not isinstance(ws, dict):
        return [f"{who}: whitespace record {ws!r}"]
    offset, trailing = ws.get("offset"), ws.get("trailing")
    if not isinstance(trailing, str) or not _is_count(offset):
        return [f"{who}: whitespace record without trailing text or offset: {ws}"]
    if not trailing and offset != 0:
        problems.append(f"{who}: whitespace offset {offset} without trailing whitespace")
    if ws.get("measured") is not bool(trailing):
        problems.append(f"{who}: whitespace measured {ws.get('measured')!r} for trailing {trailing!r}")
    rows = pre.get("rows") or []
    if trailing:
        raw, without, with_image = (ws.get(k) for k in ("trailing_tokens", "kept_without_images", "kept_with_images"))
        if not all(_is_count(n) for n in (raw, without, with_image)):
            problems.append(f"{who}: whitespace counts missing: {ws}")
        elif (without not in (0, raw) or with_image not in (0, raw) or with_image < without
              or offset != with_image - without):
            problems.append(f"{who}: whitespace offset {offset} not explained by {trailing!r} ({raw} tokens; "
                            f"kept {without} without images, {with_image} with one; expected offset 0 or {raw})")
        if ws.get("measured") is True:
            counts = ws.get("counts") if isinstance(ws.get("counts"), dict) else {}
            names = ("text_prompt", "core_prompt", "core_0_images", "core_1_image")
            base = [row.get("tokenize_count") for row in rows[:2]]
            if (not all(_is_count(counts.get(name)) for name in names) or len(rows) < 2
                    or [row.get("images") for row in rows[:2]] != [0, 1] or not all(_is_count(n) for n in base)):
                problems.append(f"{who}: whitespace record cannot be recomputed from its counts "
                                f"{ws.get('counts')} and rows 0/1 {base}")
            else:
                recomputed = {"trailing_tokens": counts["text_prompt"] - counts["core_prompt"],
                              "kept_without_images": base[0] - counts["core_0_images"],
                              "kept_with_images": base[1] - counts["core_1_image"]}
                for name, value in recomputed.items():
                    if ws.get(name) != value:
                        problems.append(f"{who}: whitespace {name} recorded {ws.get(name)}, "
                                        f"recomputed {value} from the counts")
    if [row.get("images") for row in rows] != list(PREFLIGHT_IMAGES):
        return problems + [f"{who}: rows for {[row.get('images') for row in rows]} images, "
                           f"not {list(PREFLIGHT_IMAGES)}"]
    expected = pre.get("expected_tokens") or {}
    for row in rows:
        # chat_requests false (SERVE_MODE=api): the preflight only counted tokens, so no prompt_tokens to compare.
        served = row.get("tokenize_count") if pre.get("chat_requests") is False else row.get("prompt_tokens")
        if not _is_count(row.get("tokenize_count")) or row.get("tokenize_count") != served:
            problems.append(f"{who}: {row['images']} images: /tokenize {row.get('tokenize_count')} "
                            f"!= prompt_tokens {row.get('prompt_tokens')}")
    for previous, row in zip(rows, rows[1:]):
        k, j = row["images"], previous["images"]
        sizes = row.get("image_sizes") or []
        need = [expected.get(f"{w}x{h}") for w, h in sizes[j:]] if len(sizes) == k else [None]
        added = sum(need) if all(_is_count(n) for n in need) else None
        step = offset if j == 0 else 0
        delta = (row["tokenize_count"] - previous["tokenize_count"]
                 if _is_count(row.get("tokenize_count")) and _is_count(previous.get("tokenize_count")) else None)
        if added is None or delta != added + step or row.get("expected_delta") != added + step:
            problems.append(f"{who}: {j} -> {k} images: increase {delta}, expected {added} image tokens "
                            f"+ {step} whitespace (file says {row.get('expected_delta')})")
    return problems


def check_3(shards, flags):
    problems, seen, mismatch, offsets, legacy = [], [], [], {}, []
    for shard in shards:
        if shard["kind"] != "vision":
            continue
        pre = shard["preflight"]
        who = f"{shard['dir']}/attempts/vision_preflight.json"
        seen.append(shard["dir"])
        if pre is None:
            problems.append(f"{who}: missing")
            continue
        if pre.get("ok") is not True:
            problems.append(f"{who}: ok is {pre.get('ok')}; errors {(pre.get('errors') or [])[:3]}")
        elif "whitespace" not in pre:
            legacy.append(shard["dir"])  # written before the per-step rule: only its ok flag is read
        else:
            problems += preflight_rule_problems(pre, who)
        if isinstance(pre.get("whitespace"), dict):
            offsets[shard["dir"]] = pre["whitespace"].get("offset")
        source = pre.get("expected_source")
        if source != "processor" and not flags["allow_formula_tokens"]:
            problems.append(f"{who}: expected tokens from {source!r}, not the processor (--allow-formula-tokens)")
        if source == "processor" and pre.get("formula_matches_processor") is not True:
            # Reported only: the processor is the source of truth (plan section 4 A).
            mismatch.append({"shard": shard["dir"], "sizes": pre.get("formula_mismatch")})
        problems += _lab_ok(pre.get("lab"), flags, who)
    status, details = _verdict(problems, bool(seen), "no vision_bench shards")
    if seen:
        details["shards"] = len(seen)
        details["formula_mismatch"] = mismatch
        details["whitespace_offsets"] = offsets
        if legacy:
            details["legacy_preflights"] = legacy
    return _check(3, "vision preflight (0/1/2/4 images)", "blocking", status, details)


def check_4(shards, flags):
    problems, checked = [], Counter()
    for shard in shards:
        if shard["kind"] != "probe":
            continue
        for uid, (path, probe) in shard["probes"].items():
            canary = probe.get("canary") or {}
            checks = canary.get("checks") or {}
            groups = probe.get("groups") or {}
            image_ok = [g for g in CANARY_GROUPS if (groups.get(g) or {}).get("status") == "ok"]
            for g in image_ok:
                if g not in checks:
                    problems.append(f"{uid}: {g} ran but has no canary check")
            for g, entry in checks.items():
                checked[g] += 1
                if entry.get("ok") is not True:
                    problems.append(f"{uid}: canary {g} measured {entry.get('measured')} "
                                    f"expected {entry.get('expected')}")
            if not checks:
                continue
            source = canary.get("expected_source")
            if source != "processor" and not flags["allow_formula_tokens"]:
                problems.append(f"{uid}: canary expected tokens from {source!r}, not the processor")
            problems += _lab_ok(probe.get("lab"), flags, uid)
    status, details = _verdict(problems, bool(checked), "no probe canary checks")
    if checked:
        details["checks"] = dict(checked)
    return _check(4, "probe canary (image group - N == expected tokens)", "blocking", status, details)


def _vision_uids(shard):
    return [uid for uid in shard["planned"] if uid in shard["results"]
            and not summarize.is_infra(shard["results"][uid][1]["result"])]


def check_5(shards):
    problems, compared = [], 0
    evaluated = False
    for shard in shards:
        if shard["kind"] != "vision":
            continue
        for uid in _vision_uids(shard):
            evaluated = True
            if uid not in shard["tokenize"]:
                problems.append(f"{uid}: no {uid}.tokenize.jsonl")
                continue
            log = shard["tokenize"][uid][1]
            usage = {e.get("turn"): (e.get("usage") or {}).get("prompt_tokens")
                     for e in shard["results"][uid][1].get("events") or [] if "turn" in e}
            for chat in [e for e in log if e.get("kind") == "chat"]:
                if chat.get("prompt_tokens") is None:
                    continue
                before = [e for e in log if e.get("kind") == "tokenize" and e.get("turn") == chat.get("turn")
                          and e.get("seq", 0) < chat.get("seq", 0)]
                compared += 1
                if not before:
                    problems.append(f"{uid} turn {chat.get('turn')}: no /tokenize before the chat call")
                elif before[-1].get("count") != chat["prompt_tokens"]:
                    problems.append(f"{uid} turn {chat.get('turn')}: /tokenize {before[-1].get('count')} "
                                    f"!= prompt_tokens {chat['prompt_tokens']}")
                if chat.get("turn") in usage and usage[chat["turn"]] != chat["prompt_tokens"]:
                    problems.append(f"{uid} turn {chat.get('turn')}: logged prompt_tokens {chat['prompt_tokens']} "
                                    f"!= result usage {usage[chat['turn']]}")
    status, details = _verdict(problems, evaluated, "no vision_bench episodes")
    if evaluated:
        details["turns_compared"] = compared
    return _check(5, "per-turn /tokenize == usage.prompt_tokens", "blocking", status, details)


def check_6(shards):
    problems = []
    frames_total = requests_total = audits_total = legacy_total = 0
    whitespace = Counter()
    for shard in shards:
        if shard["kind"] != "vision":
            continue
        for uid in _vision_uids(shard):
            record = shard["results"][uid][1]
            wanted = image_requests(record)
            path, lines = shard["frames"].get(uid, (None, []))
            frames_total += len(lines)
            requests_total += wanted
            if len(lines) != wanted:
                problems.append(f"{uid}: {len(lines)} frames logged, {wanted} image_request observations")
            for frame in lines:
                if frame.get("svg_style") != "fluent" or frame.get("style") != "fluent":
                    problems.append(f"{uid} frame {frame.get('index')}: style {frame.get('style')!r}, "
                                    f"svg_style {frame.get('svg_style')!r}")
                png = Path(path).parent / str(frame.get("png"))
                if not png.is_file():
                    problems.append(f"{uid} frame {frame.get('index')}: {png.name} missing")
                elif hashlib.sha256(png.read_bytes()).hexdigest() != frame.get("sha256"):
                    problems.append(f"{uid} frame {frame.get('index')}: {png.name} sha256 differs from frames.jsonl")
            for audit in [e for e in shard["tokenize"].get(uid, (None, []))[1] if e.get("kind") == "tokenize_audit"]:
                audits_total += 1
                measured, predicted = audit.get("image_tokens_measured"), audit.get("image_tokens_predicted")
                # Audits since the whitespace fix carry count_with_images (vision_bench._image_audit);
                # older ones measured against the untrimmed text and are compared as they are.
                legacy = "count_with_images" not in audit
                legacy_total += legacy
                if not legacy:
                    whitespace[str(audit.get("whitespace_tokens"))] += 1
                    pair = (audit.get("count_with_images"), audit.get("count_without_images"))
                    if measured is not None and (not all(_is_count(n) for n in pair) or measured != pair[0] - pair[1]):
                        problems.append(f"{uid} turn {audit.get('turn')}: image tokens measured {measured} "
                                        f"!= count_with_images - count_without_images {pair}")
                if measured is None or measured != predicted:
                    problems.append(f"{uid} turn {audit.get('turn')}: image tokens measured {measured} "
                                    f"!= predicted {predicted} ({audit.get('error')})"
                                    + (" [legacy audit without the whitespace trim]" if legacy else ""))
    if not frames_total and not requests_total:
        return _check(6, "new frames: style, count, image tokens", "blocking", "N/A",
                      {"reason": "no frames in any episode: not passed (preflight #3 covers multi-image input)"})
    status, details = _verdict(problems)
    details.update(frames=frames_total, image_requests=requests_total, tokenize_audits=audits_total,
                   audit_whitespace_tokens=dict(whitespace))
    if legacy_total:
        details["legacy_audits"] = legacy_total
    return _check(6, "new frames: style, count, image tokens", "blocking", status, details)


def _scan_record(uid, record, frames, problems, counts):
    """#7(c): public tool observations and frame texts of one episode."""
    said = []
    for event in record.get("events") or []:
        said.append(_model_output(event))
        for _, call, obs in iter_observations({"events": [event]}):
            if not isinstance(obs, dict):
                continue
            public = {k: v for k, v in obs.items() if k not in PRIVATE_OBSERVATION_KEYS}
            counts["observations"] += 1
            keys = _forbidden_keys(public)
            if keys:
                problems.append(f"{uid} turn {event.get('turn')}: observation keys {sorted(keys)}")
            hits = VP.leak_hits(json.dumps(public, ensure_ascii=False))
            if not hits:
                continue
            tool = _tool_name(call)
            own = "\n".join(said)
            if tool in ECHO_TOOLS and all(hit in own for hit in hits):
                counts["echoed"] += 1  # the model's own words coming back from its own tool
                continue
            problems.append(f"{uid} turn {event.get('turn')}: {tool or 'harness'} observation contains {hits}")
    for frame in frames:
        counts["frames"] += 1
        revision = frame.get("revision")
        if not isinstance(revision, int):
            problems.append(f"{uid} frame {frame.get('index')}: revision {revision!r}")
            continue
        text = FRAME_TEXT.format(revision)
        if not FRAME_TEXT_RE.fullmatch(text) or VP.leak_hits(text):
            problems.append(f"{uid} frame {frame.get('index')}: frame text {text!r}")


def check_7(shards, statuses, lab):
    problems, counts = [], Counter()
    evaluated = False
    for shard in shards:
        if shard["kind"] == "text":
            continue
        for uid, row in shard["rows"].items():
            query = VP.query_of(row)
            cond = condition_of(uid, query)
            if cond == "S2":
                continue
            evaluated = True
            counts[cond] += 1
            key = case_of(uid, query)
            try:
                if cond == "V":
                    hits = sorted({h for t in VP.vision_texts(query) for h in VP.leak_hits(t)})
                    if hits:
                        problems.append(f"{uid}: prompt contains {hits}")
                elif cond in ("VT", "VX"):
                    stripped, block = VP.split_appended(row)
                    hits = sorted({h for t in VP.vision_texts(VP.query_of(stripped)) for h in VP.leak_hits(t)})
                    if hits:
                        problems.append(f"{uid}: prompt without the appended block contains {hits}")
                    if cond == "VT":
                        if block != lab.scene_block(query):
                            problems.append(f"{uid}: appended block is not the true COMPACT SCENE block")
                    else:
                        status = status_for(statuses, "append", shard["model"])
                        entry = ((status or {}).get("entries") or {}).get(key)
                        if entry is None:
                            problems.append(f"{uid}: no vx_status (append) entry for {key}")
                        elif _sha(block) != entry.get("block_sha256"):
                            problems.append(f"{uid}: appended block sha256 differs from vx_status")
                elif cond == "VX-T":
                    block = VP.cut_text_block(query)
                    status = status_for(statuses, "replace", shard["model"])
                    entry = ((status or {}).get("entries") or {}).get(key)
                    if entry is None:
                        problems.append(f"{uid}: no vx_status (replace) entry for {key}")
                    else:
                        if _sha(block) != entry.get("block_sha256"):
                            problems.append(f"{uid}: SCENE block sha256 differs from vx_status")
                        if not entry.get("vx_block_exact"):
                            true = lab.scene_block(query)
                            if true in VP.text_user(query)[1]:
                                problems.append(f"{uid}: the true block is still in the text")
            except (VP.PrepError, ReportError) as exc:
                problems.append(f"{uid}: {exc}")
            if uid in shard["results"]:
                frames = shard["frames"].get(uid, (None, []))[1]
                _scan_record(uid, shard["results"][uid][1], frames, problems, counts)
    status, details = _verdict(problems, evaluated, "no screenshot or VX-T rows")
    if evaluated:
        details["scanned"] = dict(counts)
    return _check(7, "leak scan", "blocking", status, details)


# ----------------------------------------------------------------------------- probe validity

def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _median_range(values):
    values = [v for v in values if _is_number(v)]
    if not values:
        return None
    return OrderedDict([("median", statistics.median(values)), ("min", min(values)), ("max", max(values))])


def _distinct(values):
    """Sorted distinct JSON values (mixed types allowed)."""
    return [json.loads(text) for text in sorted({json.dumps(v, sort_keys=True) for v in values})]


def _rate(k, n):
    return f"{k}/{n}"


def probe_role(group):
    return PROBE_ROLES.get(group, "other")


def _probe_http_error(probe):
    return any((rec or {}).get("status") == "http_error" for rec in (probe.get("groups") or {}).values())


def probe_records(shards):
    """Canonical probe record per (run, uid): ({run: OrderedDict(uid: (shard, path, probe))},
    {run: [uids recorded more than once]}). Shards are taken in summarize.merge_runs order (run,
    started_at, dir); a later record replaces an earlier one unless the later one has an http_error
    group and the earlier one has none (the latest record without an http_error wins)."""
    runs, duplicates = OrderedDict(), defaultdict(list)
    for shard in sorted((s for s in shards if s["kind"] == "probe"),
                        key=lambda s: (s["run"], s["started_at"], s["dir"])):
        for uid, (path, probe) in sorted(shard["probes"].items()):
            run = probe.get("run_name") or shard["run"]
            table = runs.setdefault(run, OrderedDict())
            previous = table.get(uid)
            if previous is not None:
                duplicates[run].append(uid)
            if previous is None or _probe_http_error(previous[2]) or not _probe_http_error(probe):
                table[uid] = (shard, path, probe)
    return runs, {run: sorted(set(uids)) for run, uids in duplicates.items()}


def probe_requested(probe, group):
    """True when this probe record asked for the group: its groups_requested list, or (older records
    without it) any group record that is not the 'not in PROBE_GROUPS' placeholder."""
    requested = probe.get("groups_requested")
    if isinstance(requested, list):
        return group in requested
    rec = (probe.get("groups") or {}).get(group)
    if not isinstance(rec, dict):
        return False
    return not (rec.get("status") == "skipped" and rec.get("skip_reason") == NOT_REQUESTED)


def probe_group_rows(probes, group):
    """One row per probe record that requested the group, recomputed from the raw response with the
    grade-probe parser (probe_grading.parse_response)."""
    rows = []
    for probe in probes:
        if not probe_requested(probe, group):
            continue
        rec = (probe.get("groups") or {}).get(group) or {}
        status = rec.get("status")
        response = rec.get("response") or {}
        usage = response.get("usage") or {}
        sampling = rec.get("sampling") or {}
        ok = status == "ok"
        obj, error = G.parse_response(response.get("content")) if ok else (None, None)
        content, reasoning = response.get("content"), response.get("reasoning")
        tokens, cap = usage.get("completion_tokens"), sampling.get("max_tokens")
        rows.append(OrderedDict([
            ("uid", probe.get("uid")), ("case", probe.get("paired_case_id")), ("size", probe.get("size")),
            ("status", status), ("skip_reason", rec.get("skip_reason")),
            ("parsed", ok and obj is not None), ("parse_error", error if ok and obj is None else None),
            ("truncated", ok and response.get("finish_reason") == "length"),
            ("at_cap", ok and _is_number(tokens) and _is_number(cap) and tokens >= cap),
            ("content_empty", ok and not (isinstance(content, str) and content.strip())),
            ("reasoning_nonempty", ok and isinstance(reasoning, str) and bool(reasoning.strip())),
            ("completion_tokens", tokens if ok else None),
            ("thinking", sampling.get("thinking")), ("temperature", sampling.get("temperature")),
            ("max_tokens", cap), ("image", rec.get("image")),
        ]))
    return rows


def probe_gate(stats):
    """The uniform gate of one group: need = ceil(7n/8); valid iff n > 0, parsed >= need and
    truncated <= n - need. na_reason: not_run (no record requested it; never fails a gate),
    no_responses (requested, all skipped), protocol_truncation (truncations exceed 1/8, or are at
    least half of the unparsed rows) or parse_failure."""
    n, parsed, truncated = stats["n"], stats["parsed"], stats["truncated"]
    need = math.ceil(PROBE_GATE[0] * n / PROBE_GATE[1])
    max_truncated = n - need
    if not stats["requested"]:
        valid, reason = None, "not_run"
    elif not n:
        valid, reason = False, "no_responses"
    elif parsed >= need and truncated <= max_truncated:
        valid, reason = True, None
    elif truncated > max_truncated or 2 * truncated >= n - parsed:
        valid, reason = False, "protocol_truncation"
    else:
        valid, reason = False, "parse_failure"
    return OrderedDict([("need", need), ("max_truncated", max_truncated), ("valid", valid), ("na_reason", reason)])


def probe_group_stats(probes, group):
    """Raw counts of one group over the canonical probe records of one run (records that requested
    it), plus the gate. n = ok + http_error (the old check_8 denominator); http_error rows count as
    unparsed and never as truncated; skipped rows are listed with their reasons."""
    rows = probe_group_rows(probes, group)
    answered = [r for r in rows if r["status"] in ("ok", "http_error")]
    ok = [r for r in rows if r["status"] == "ok"]
    unparsed = [r for r in answered if not r["parsed"]]
    by_size = OrderedDict()
    for size in sorted({r["size"] for r in answered}, key=lambda s: summarize.size_order(str(s))):
        members = [r for r in answered if r["size"] == size]
        by_size[str(size)] = OrderedDict([("n", len(members)), ("parsed", sum(r["parsed"] for r in members)),
                                          ("truncated", sum(r["truncated"] for r in members))])
    n, parsed, truncated = len(answered), sum(r["parsed"] for r in answered), sum(r["truncated"] for r in answered)
    stats = OrderedDict([
        ("group", group), ("role", probe_role(group)), ("requested", len(rows)),
        ("skipped", sum(1 for r in rows if r["status"] == "skipped")),
        ("skip_reasons", OrderedDict((r["uid"], r["skip_reason"]) for r in rows if r["status"] == "skipped")),
        ("http_error", sum(1 for r in rows if r["status"] == "http_error")),
        ("other_status", sum(1 for r in rows if r["status"] not in ("ok", "http_error", "skipped"))),
        ("n", n), ("parsed", parsed), ("parse_rate", _rate(parsed, n)),
        ("truncated", truncated), ("truncation_rate", _rate(truncated, n)),
        ("at_cap", sum(r["at_cap"] for r in ok)),
        ("unparsed", len(unparsed)), ("unparsed_not_truncated", sum(1 for r in unparsed if not r["truncated"])),
        ("parse_errors", dict(Counter(r["parse_error"] for r in unparsed if r["status"] == "ok"))),
        ("content_empty", sum(r["content_empty"] for r in ok)),
        ("reasoning_nonempty", sum(r["reasoning_nonempty"] for r in ok)),
        ("sampling", OrderedDict((key, _distinct(r[key] for r in ok)) for key in ("thinking", "temperature", "max_tokens"))),
        ("completion_tokens", _median_range(r["completion_tokens"] for r in ok)),
        ("by_size", by_size),
    ])
    stats.update(probe_gate(stats))
    stats["_rows"] = rows  # raw per-record rows (dropped from every written report by _public)
    return stats


def probe_run_stats(probes):
    """({group: stats} for every group that at least one record requested, in PROBE_GROUP_ORDER then
    by name; [known groups no record requested])."""
    seen = {g for p in probes for g in (p.get("groups") or {})}
    seen |= {g for p in probes for g in (p.get("groups_requested") or [])}
    names = list(PROBE_GROUP_ORDER) + sorted(seen - set(PROBE_GROUP_ORDER))
    groups, not_run = OrderedDict(), []
    for group in names:
        stats = probe_group_stats(probes, group)
        if stats["requested"]:
            groups[group] = stats
        else:
            not_run.append(group)
    return groups, not_run


def _gate_detail(stats):
    """'parsed 0/106 < 93 (protocol_truncation)' for a group that fails the gate."""
    if stats["na_reason"] == "no_responses":
        return f"no responses ({stats['skipped']} requested, all skipped) (no_responses)"
    if stats["parsed"] < stats["need"]:
        return f"parsed {stats['parsed']}/{stats['n']} < {stats['need']} ({stats['na_reason']})"
    return f"truncated {stats['truncated']}/{stats['n']} > {stats['max_truncated']} ({stats['na_reason']})"


def _group_brief(stats):
    return OrderedDict([("valid", stats["valid"]), ("na_reason", stats["na_reason"]), ("parsed", stats["parsed"]),
                        ("n", stats["n"]), ("truncated", stats["truncated"])])


def _combine(verdicts):
    """False if any is False, else None if any is None (or there are none), else True."""
    verdicts = list(verdicts)
    if any(v is False for v in verdicts):
        return False
    if not verdicts or any(v is None for v in verdicts):
        return None
    return True


def grade_index(rows):
    """{(run, uid, group): grades.jsonl row}; a duplicate key is unusable input."""
    index = {}
    for row in rows:
        key = (row.get("run"), row.get("uid"), row.get("group"))
        if key in index:
            raise ReportError(f"grades: more than one row for {key}")
        index[key] = row
    return index


def image_dependence(run, groups, grades):
    """Plan probe gate item 3: V-off cells_all_layers_acc > S-off on >= ceil(7n/8) of the n puzzles
    whose S-off ran (ok or http_error; an unparsed side counts as not V > S); k = puzzles where both
    sides have a numeric value. N/A (valid None) when V-off or S-off is not valid or not run, or
    when no grades are given."""
    for group in ("V-off", "S-off"):
        stats = groups.get(group)
        if stats is None or stats["valid"] is not True:
            return OrderedDict([("valid", None), ("na_reason", f"input_na:{group}")])
    if grades is None:
        return OrderedDict([("valid", None), ("na_reason", "not_evaluated"),
                            ("note", "image_dependence not evaluated (no grades)")])
    uids = [r["uid"] for r in probe_group_rows_cache(groups, "S-off")]
    k = v_gt_s = 0
    for uid in uids:
        v = (grades.get((run, uid, "V-off")) or {}).get("cells_all_layers_acc")
        s = (grades.get((run, uid, "S-off")) or {}).get("cells_all_layers_acc")
        if _is_number(v) and _is_number(s):
            k += 1
            v_gt_s += v > s
    n = len(uids)
    need = math.ceil(PROBE_GATE[0] * n / PROBE_GATE[1])
    return OrderedDict([("n", n), ("k", k), ("v_gt_s", v_gt_s), ("need", need), ("valid", n > 0 and v_gt_s >= need),
                        ("na_reason", None),
                        ("rule", "V-off cells_all_layers_acc > S-off on >= ceil(7n/8) of the n puzzles with "
                                 "S-off run; an unparsed side counts as not V > S")])


def probe_group_rows_cache(groups, group):
    """The answered (ok or http_error) rows of a group, kept on its stats by probe_group_stats."""
    return [r for r in groups[group]["_rows"] if r["status"] in ("ok", "http_error")]


def _public(stats):
    return OrderedDict((k, v) for k, v in stats.items() if not k.startswith("_"))


def probe_default_item(run, groups, grades):
    """Measurement item of one probe run: V-off, T-off and S-off pass the gate and image dependence
    holds. valid is False when one fails, None when one is not run or image dependence cannot be
    evaluated (no grades), True otherwise. Reasons are in a fixed order: V-off, T-off, S-off,
    image_dependence."""
    reasons, verdicts, core = [], [], OrderedDict()
    for group in CORE_PROBE_GROUPS:
        stats = groups.get(group)
        if stats is None:
            core[group] = OrderedDict([("valid", None), ("na_reason", "not_run"), ("parsed", 0), ("n", 0),
                                       ("truncated", 0)])
            reasons.append(f"probe_default: {group} not run")
            verdicts.append(None)
            continue
        core[group] = _group_brief(stats)
        verdicts.append(stats["valid"])
        if stats["valid"] is not True:
            reasons.append(f"probe_default: {group} {_gate_detail(stats)}")
    dependence = image_dependence(run, groups, grades)
    verdicts.append(dependence["valid"])
    if dependence["valid"] is False:
        reasons.append(f"probe_default: image_dependence V>S {dependence['v_gt_s']}/{dependence['n']} "
                       f"< {dependence['need']}")
    elif dependence["valid"] is None:
        reasons.append("probe_default: image_dependence not evaluated (no grades)"
                       if dependence["na_reason"] == "not_evaluated"
                       else f"probe_default: image_dependence N/A ({dependence['na_reason']})")
    noncore = OrderedDict((g, _group_brief(s)) for g, s in groups.items() if g not in CORE_PROBE_GROUPS)
    return OrderedDict([
        ("item", "probe_default"), ("run", run), ("valid", _combine(verdicts)), ("reasons", reasons),
        ("groups", core), ("noncore", noncore), ("image_dependence", dependence),
        ("format_control_failed", core["T-off"]["valid"] is False),
    ])


def check_8(shards):
    name = "probe JSON parse gate (all runs; V-off, T-off, S-off >= 7/8)"
    runs, duplicates = probe_records(shards)
    if not runs:
        return _check(8, name, "blocking", "N/A", {"reason": "no probe results"})
    problems, noncore, rates, not_run, notes = [], [], [], [], []
    for run, table in sorted(runs.items()):
        groups, missing = probe_run_stats([entry[2] for entry in table.values()])
        for group, stats in groups.items():
            gates = group in CORE_PROBE_GROUPS
            rates.append(OrderedDict([(key, stats[key]) for key in (
                "group", "role", "requested", "skipped", "http_error", "n", "parsed", "truncated",
                "unparsed_not_truncated", "need", "max_truncated", "valid", "na_reason")]))
            rates[-1]["run"] = run
            rates[-1].move_to_end("run", last=False)
            rates[-1]["gates_run"] = gates
            if stats["valid"] is False:
                (problems if gates else noncore).append(f"{run} {group}: {_gate_detail(stats)}")
        for group in missing:
            not_run.append({"run": run, "group": group})
            if group in CORE_PROBE_GROUPS:
                notes.append(f"{run} {group}: not run, so the default probe cannot be evaluated (not a FAIL)")
    status = "FAIL" if problems else "PASS"
    return _check(8, name, "blocking", status, OrderedDict([
        ("problems", problems), ("problem_count", len(problems)), ("noncore_invalid", noncore),
        ("rates", rates), ("not_run", not_run), ("notes", notes), ("duplicate_probe_records", duplicates),
        ("rule", "parsed >= ceil(7n/8) and truncated <= n - ceil(7n/8), n = ok + http_error; core groups "
                 "V-off, T-off, S-off of every probe run; image dependence is evaluated by "
                 "check --grades, probe-stats and revalidate")]))


def _episodes(shards):
    """(shard, uid, condition, record) of every valid episode result."""
    for shard in _episode_shards(shards):
        for uid in _vision_uids(shard):
            row = shard["rows"].get(uid)
            yield shard, uid, condition_of(uid, VP.query_of(row) if row else None), shard["results"][uid][1]


def check_9(shards):
    table = defaultdict(Counter)
    for shard, uid, cond, record in _episodes(shards):
        key = f"{shard['run']} {cond}"
        table[key]["episodes"] += 1
        hits = 0
        for _, call, obs in iter_observations(record):
            if _tool_name(call) == "murdoku" and _arguments(call).get("action") == "check" \
                    and STOOD_ON in json.dumps(obs, ensure_ascii=False):
                hits += 1
        table[key]["check_cannot_stand"] += hits
        table[key]["episodes_with_it"] += bool(hits)
        if cond == "VX-T":
            table[key]["board_calls"] += board_calls(record)
    if not table:
        return _check(9, "'cannot be stood on' oracle; VX-T board calls", "report", "N/A", {"reason": "no episodes"})
    return _check(9, "'cannot be stood on' oracle; VX-T board calls", "report", "REPORT",
                  {key: dict(value) for key, value in sorted(table.items())})


def check_10(shards):
    table = defaultdict(Counter)
    for shard, uid, cond, record in _episodes(shards):
        result = record["result"]
        row = table[shard["run"]]
        row["episodes"] += 1
        row["truncated_turns"] += result.get("truncated_turns") or 0
        termination = result.get("termination")
        if termination in ("episode_timeout", "turn_limit", "generation_limit", "context_limit", "terminal"):
            row[termination] += 1
    if not table:
        return _check(10, "timeouts, truncated turns, limits", "report", "N/A", {"reason": "no episodes"})
    return _check(10, "timeouts, truncated turns, limits", "report", "REPORT",
                  {key: dict(value) for key, value in sorted(table.items())})


def check_11(shards):
    table = defaultdict(Counter)
    for shard, uid, cond, record in _episodes(shards):
        row = table[shard["run"]]
        result = record["result"]
        row["episodes"] += 1
        row["valid_calls"] += result.get("valid_calls") or 0
        row["errors"] += result.get("errors") or 0
        for event in record.get("events") or []:
            text = event.get("text") or ""
            row["think_tag_in_text"] += ("<think>" in text or "</think>" in text)
            row["turns_with_reasoning"] += bool(event.get("reasoning"))
        if cond in ("V", "VT", "VX"):
            row["vision_validation_errors"] += sum(
                1 for _, _, obs in iter_observations(record)
                if isinstance(obs, dict) and obs.get("error") in VALIDATION_ERRORS)
    if not table:
        return _check(11, "parsing, calls and errors vs the text smoke", "report", "N/A", {"reason": "no episodes"})
    out = {}
    for run, row in sorted(table.items()):
        reference = REFERENCE_SMOKE8.get(model_of(run))
        out[run] = dict(row, text_native_smoke8_valid_errors=list(reference) if reference else None)
    return _check(11, "parsing, calls and errors vs the text smoke", "report", "REPORT", out)


def check_12(shards):
    boards = defaultdict(Counter)
    tokenize, speeds = {}, defaultdict(list)
    for shard, uid, cond, record in _episodes(shards):
        boards[shard["run"]][board_calls(record)] += 1
        log = shard["tokenize"].get(uid, (None, []))[1]
        calls = [e for e in log if e.get("kind") == "tokenize"]
        latencies = [e.get("latency_s") or 0 for e in calls]
        if log:
            tokenize[f"{shard['run']} {uid}"] = {"calls": len(calls), "max_latency_s": max(latencies) if latencies else None,
                             "over_10s": sum(1 for x in latencies if x > SLOW_TOKENIZE_SECONDS)}
        for e in log:
            if e.get("kind") == "chat" and e.get("completion_tokens") and e.get("latency_s"):
                speeds[(shard["run"], shard["manifest"].get("gpu"))].append(
                    (uid, e.get("turn"), e["completion_tokens"] / e["latency_s"]))
    if not boards:
        return _check(12, "board calls, /tokenize latency, slow nodes", "report", "N/A", {"reason": "no episodes"})
    slow = []
    for (run, gpu), values in speeds.items():
        median = statistics.median(v for _, _, v in values)
        slow += [{"run": run, "gpu": gpu, "uid": uid, "turn": turn, "tokens_per_s": round(v, 2),
                  "median": round(median, 2)} for uid, turn, v in values if v < median / 2]
    return _check(12, "board calls, /tokenize latency, slow nodes", "report", "REPORT", {
        "board_calls_per_episode": {run: dict(sorted(c.items())) for run, c in sorted(boards.items())},
        "tokenize": tokenize, "slow_chat_calls": slow[:MAX_LISTED], "slow_chat_call_count": len(slow)})


_ROW_FILES = {}


def _rows_from(path, queries):
    """--queries rows, overridden by the rows of a vx_status base/text file when it is readable."""
    rows = dict(queries)
    if path and Path(path).is_file():
        if path not in _ROW_FILES:
            _ROW_FILES[path] = load_query_index(path)
        rows.update(_ROW_FILES[path])
    return rows


def check_13(shards, statuses, queries, flags=None):
    vx_rows = [(shard, uid, row) for shard in shards if shard["kind"] != "text"
               for uid, row in shard["rows"].items() if condition_of(uid) in ("VX", "VX-T")]
    if not vx_rows and not statuses:
        return _check(13, "VX / VX-T conversion (gate G3)", "blocking", "N/A", {"reason": "no VX or VX-T rows"})
    problems, summary = [], []
    if vx_rows and not statuses:
        problems.append("VX or VX-T rows need --vx vx_status files")
    flags = dict({"allow_test_stamp": False, "selftest_rows": None}, **(flags or {}))
    for status in statuses:
        who = Path(status["_path"]).name
        entries = status.get("entries") or {}
        if not status.get("rebuild_version"):
            problems.append(f"{who}: no rebuild_version")
        # The conversion must have run on the pinned commit, checked by git (plan section 6 #13).
        problems += _lab_ok(status.get("lab"), flags, who)
        n, usable = len(entries), sum(1 for e in entries.values() if e.get("status") == "ok")
        if status.get("rows") is not None and status["rows"] != n:
            problems.append(f"{who}: rows {status['rows']} but {n} entries")
        for key, entry in entries.items():
            if entry.get("status") == "ok" and entry.get("vx_block_exact") != entry.get("scene_equal"):
                problems.append(f"{who} {key}: vx_block_exact {entry.get('vx_block_exact')} "
                                f"!= scene_equal {entry.get('scene_equal')}")
        if status.get("selftest"):
            exact = sum(1 for e in entries.values() if e.get("status") == "ok" and e.get("vx_block_exact"))
            if exact != n or not n:
                problems.append(f"{who}: selftest {exact}/{n} exact")
            if flags["selftest_rows"] is not None and n != flags["selftest_rows"]:
                problems.append(f"{who}: selftest covers {n} rows, --selftest-rows needs {flags['selftest_rows']}")
        elif usable < math.ceil(n / 2):
            problems.append(f"{who}: usable {usable}/{n} < {math.ceil(n / 2)} (G3: do not submit this model's VX)")
        summary.append({"status": who, "run": status.get("run"), "mode": status.get("mode"),
                        "selftest": status.get("selftest"), "rows": n, "usable": usable,
                        "rebuild_version": status.get("rebuild_version"),
                        "block_exact": sum(1 for e in entries.values() if e.get("vx_block_exact")),
                        "board_exact": sum(1 for e in entries.values() if e.get("board_exact")),
                        "p_star": sum(1 for e in entries.values() if e.get("p_star"))})
    for shard, uid, row in vx_rows:
        cond = condition_of(uid)
        mode = "append" if cond == "VX" else "replace"
        status = status_for(statuses, mode, shard["model"])
        if status is None:
            if statuses:
                problems.append(f"{uid}: no unique vx_status ({mode}) for run {shard['model']}")
            continue
        query = VP.query_of(row)
        key = case_of(uid, query)
        entry = (status.get("entries") or {}).get(key)
        if entry is None:
            problems.append(f"{uid}: no entry in {Path(status['_path']).name}")
            continue
        if entry.get("status") != "ok":
            problems.append(f"{uid}: ran although vx_status is {entry.get('status')} ({entry.get('code')})")
        try:
            if cond == "VX":
                base = _rows_from(status.get("base"), queries).get(key + "-vision")
                if base is None:
                    problems.append(f"{uid}: V row {key}-vision unavailable (status base or --queries)")
                    continue
                stripped, _ = VP.split_appended(row)
                VP.query_of(stripped)["prompt_uid"] = key + "-vision"
                if stripped != base:
                    problems.append(f"{uid}: VX row minus its block differs from the V row beyond the uid")
            else:
                t_row = _rows_from(status.get("text"), queries).get(key)
                if t_row is None:
                    problems.append(f"{uid}: T row {key} unavailable (status text or --queries)")
                    continue
                restored = VP.replace_block(row, VP.cut_text_block(query), VP.cut_text_block(VP.query_of(t_row)), key)
                if restored != t_row:
                    problems.append(f"{uid}: VX-T row with the true block put back differs from the T row beyond the uid")
        except VP.PrepError as exc:
            problems.append(f"{uid}: {exc}")
    status, details = _verdict(problems)
    details.update(statuses=summary, rows=len(vx_rows), selftest_rows_required=flags["selftest_rows"])
    return _check(13, "VX / VX-T conversion (gate G3)", "blocking", status, details)


S2_CHECKS = ((14, "VF receipts and parse rate"), (15, "S2 R0 leak"), (16, "S2 system sentence"),
             (17, "name masking counts"), (18, "S2 PNG reproducibility"), (19, "S2 run names .native."))


def check_s2(shards):
    s2 = sorted({uid for shard in shards for uid, row in shard["rows"].items()
                 if condition_of(uid, VP.query_of(row)) == "S2"})
    out = []
    for number, name in S2_CHECKS:
        if s2:
            out.append(_check(number, name, "blocking", "FAIL",
                              {"problems": ["S2 rows are not supported"], "rows": s2[:MAX_LISTED]}))
        else:
            out.append(_check(number, name, "blocking", "N/A", {"reason": "no S2 rows"}))
    return out


# ----------------------------------------------------------------------------- acceptance layers

EPISODE_KINDS = ("vision", "vxt", "harness-vision")


def canonical_episodes(shards, kinds=EPISODE_KINDS):
    """{run: OrderedDict(uid: (shard, path, record))}: summarize.merge_runs' selection applied to the
    full records of load_shard. Shards in (run, started_at, dir) order; a later record replaces an
    earlier one unless the later one is an infrastructure failure and the earlier one is not.
    kinds=None takes every shard except probe shards (text runs too)."""
    chosen = [s for s in shards if (s["kind"] != "probe" if kinds is None else s["kind"] in kinds)]
    runs = OrderedDict()
    for shard in sorted(chosen, key=lambda s: (s["run"], s["started_at"], s["dir"])):
        table = runs.setdefault(shard["run"], OrderedDict())
        for uid, (path, record) in shard["results"].items():
            previous = table.get(uid)
            if previous is None or summarize.is_infra(previous[2]["result"]) or not summarize.is_infra(record["result"]):
                table[uid] = (shard, path, record)
    return runs


def assert_canonical_matches_summarize(shards, canonical, kinds=EPISODE_KINDS):
    """The selected result dicts must equal summarize.merge_runs' cases on the same shard dirs (the
    shards canonical_episodes(shards, kinds) took)."""
    for run, table in canonical.items():
        dirs = sorted({s["dir"] for s in shards if s["run"] == run
                       and (s["kind"] != "probe" if kinds is None else s["kind"] in kinds)})
        merged = summarize.merge_runs([summarize.load_shard(d) for d in dirs]).get(run, {}).get("cases", {})
        if set(merged) != set(table):
            raise ReportError(f"{run}: canonical uids differ from summarize.merge_runs "
                              f"({len(table)} vs {len(merged)})")
        for uid, (_, _, record) in table.items():
            if merged[uid] != record["result"]:
                raise ReportError(f"{run} {uid}: selected record differs from summarize.merge_runs")


def _query(shard, uid, queries):
    row = shard["rows"].get(uid) or (queries or {}).get(uid)
    return VP.query_of(row) if row else None


def _cond_order(cond):
    order = ["T", "V", "VT", "VX", "VX-T", "S2"]
    return (order.index(cond) if cond in order else len(order), cond)


def _expected(run_shards, cond, queries):
    """(sorted planned uids of one condition or None, source): the shards' input rows when every
    shard's input was readable, else the --queries rows of that condition, else unknown."""
    if run_shards and all(s["planned_known"] for s in run_shards):
        return sorted({uid for s in run_shards for uid, row in s["rows"].items()
                       if condition_of(uid, VP.query_of(row)) == cond}), "planned rows"
    if queries:
        return sorted(uid for uid, row in queries.items() if condition_of(uid, VP.query_of(row)) == cond), "--queries"
    return None, None


def _scored(result):
    score = result.get("score")
    return (isinstance(score, dict) and isinstance(score.get("solved"), bool)
            and result.get("termination") not in FAILURE_TERMINATIONS and not summarize.is_infra(result))


def coverage_items(shards, queries, canonical, probe_runs):
    """One item per (episode run, condition) and one per probe run (section 2.3 of the 10-25 fix)."""
    items = []
    for run, table in canonical.items():
        run_shards = [s for s in shards if s["run"] == run and s["kind"] in EPISODE_KINDS]
        by_cond = defaultdict(list)
        for uid, (shard, _, _) in table.items():
            by_cond[condition_of(uid, _query(shard, uid, queries))].append(uid)
        planned = {condition_of(uid, VP.query_of(row)) for s in run_shards if s["planned_known"]
                   for uid, row in s["rows"].items()}
        for cond in sorted((set(by_cond) | planned) - {"S2"}, key=_cond_order):
            expected, source = _expected(run_shards, cond, queries)
            present = set(by_cond.get(cond, []))
            infra = sorted(u for u in present if not _scored_or_model_failure(table[u][2]["result"]))
            item = OrderedDict([("item", f"episodes_{cond}"), ("run", run), ("condition", cond),
                                ("expected", None if expected is None else len(expected)),
                                ("expected_source", source), ("recorded", len(present)),
                                ("valid", len(present) - len(infra))])
            if expected is None:
                item.update(missing=None, extra=None, infra_unresolved=infra, complete=None)
            else:
                missing, extra = sorted(set(expected) - present), sorted(present - set(expected))
                item.update(missing=missing, extra=extra, infra_unresolved=infra,
                            complete=not (missing or extra or infra))
            item["_uids"] = sorted(present)
            items.append(item)
    for run, table in sorted(probe_runs.items()):
        run_shards = []
        for shard, _, _ in table.values():
            if all(shard is not s for s in run_shards):
                run_shards.append(shard)
        expected, source = _expected(run_shards, "V", queries)
        recorded = set(table)
        http, skipped, unexplained = OrderedDict(), defaultdict(list), []
        for uid, (_, _, probe) in sorted(table.items()):
            groups = probe.get("groups") or {}
            failed = sorted(g for g, rec in groups.items() if (rec or {}).get("status") == "http_error")
            if failed:
                http[uid] = failed
            for group, rec in groups.items():
                if (rec or {}).get("status") == "skipped" and probe_requested(probe, group):
                    skipped[group].append(uid)
                    if not rec.get("skip_reason"):
                        unexplained.append(f"{uid} {group}")
        item = OrderedDict([("item", "probe"), ("run", run), ("condition", "V"),
                            ("expected", None if expected is None else len(expected)), ("expected_source", source),
                            ("recorded", len(recorded)), ("http_error", http),
                            ("skipped", OrderedDict(sorted(skipped.items()))),
                            ("skipped_without_reason", unexplained)])
        if expected is None:
            item.update(missing=None, extra=None, complete=None)
        else:
            missing, extra = sorted(set(expected) - recorded), sorted(recorded - set(expected))
            item.update(missing=missing, extra=extra, complete=not (missing or extra or http or unexplained))
        items.append(item)
    return items


def _scored_or_model_failure(result):
    """Not an infrastructure failure (model failures are valid results)."""
    return result.get("termination") not in FAILURE_TERMINATIONS and not summarize.is_infra(result)


def _first(values):
    return f" (first {values[0]})" if values else ""


def coverage_reasons(items):
    reasons = []
    for it in items:
        if it["complete"] is None:
            reasons.append(f"{it['item']} {it['run']}: planned rows unknown; pass --queries")
        elif it["complete"] is False:
            parts = [f"{key} {len(it[key])}{_first(list(it[key]))}"
                     for key in ("missing", "extra", "infra_unresolved", "http_error", "skipped_without_reason")
                     if it.get(key)]
            reasons.append(f"{it['item']} {it['run']}: " + ", ".join(parts))
    return reasons


def measurement_items(canonical, probe_runs, coverage, grades):
    """probe_default per probe run and episodes_<cond> per episode coverage item (section 2.4)."""
    items = []
    for run, table in sorted(probe_runs.items()):
        groups, _ = probe_run_stats([entry[2] for entry in table.values()])
        items.append(probe_default_item(run, groups, grades))
    for cov in coverage:
        if cov["item"] == "probe":
            continue
        table = canonical[cov["run"]]
        unscored = [uid for uid in cov["_uids"] if _scored_or_model_failure(table[uid][2]["result"])
                    and not _scored(table[uid][2]["result"])]
        reasons = []
        if cov["complete"] is None:
            reasons.append(f"{cov['item']} {cov['run']}: coverage unknown (planned rows unknown)")
        elif cov["complete"] is False:
            reasons.append(f"{cov['item']} {cov['run']}: coverage incomplete")
        if unscored:
            reasons.append(f"{cov['item']} {cov['run']}: {len(unscored)} records without a boolean "
                           f"score.solved{_first(unscored)}")
        valid = False if unscored or cov["complete"] is False else (None if cov["complete"] is None else True)
        items.append(OrderedDict([("item", cov["item"]), ("run", cov["run"]), ("valid", valid),
                                  ("reasons", reasons)]))
    return items


def _execution_reason(item):
    if str(item["id"]).startswith("command:"):
        return f"{item['id']}: {item['name']}"
    return f"#{item['id']} {item['name']}: FAIL{item.get('first') or ''}"


def acceptance_summary(checks, coverage, measurement, sources=None, commands=()):
    """The three acceptance layers. Execution: blocking checks except #8 (plus, in revalidate, the
    legacy job's command exit codes). Coverage: coverage_items. Measurement: measurement_items."""
    sources = sources or {}
    exec_items = []
    for c in checks:
        if c["kind"] != "blocking" or c["id"] == 8:
            continue
        problems = (c.get("details") or {}).get("problems") or []
        exec_items.append(OrderedDict([("id", c["id"]), ("name", c["name"]), ("status", c["status"]),
                                       ("source", sources.get(c["id"], "computed")),
                                       ("first", f"; first: {problems[0]}" if problems else "")]))
    exec_items += [OrderedDict(item) for item in commands]
    failed = [item for item in exec_items if item["status"] == "FAIL"]
    exec_reasons = [_execution_reason(item) for item in failed]
    for item in exec_items:
        item.pop("first", None)
    public_cov = [OrderedDict((k, v) for k, v in it.items() if not k.startswith("_")) for it in coverage]
    cov_complete = _combine(it["complete"] for it in coverage)
    meas_valid = _combine(it["valid"] for it in measurement)
    cov_reasons = coverage_reasons(coverage) or ([] if coverage else ["no episode or probe runs"])
    meas_reasons = [r for it in measurement for r in it["reasons"]] or ([] if measurement else ["no episode or probe runs"])
    return OrderedDict([
        ("execution", OrderedDict([("complete", not failed), ("items", exec_items), ("reasons", exec_reasons)])),
        ("coverage", OrderedDict([("complete", cov_complete), ("items", public_cov), ("reasons", cov_reasons)])),
        ("measurement", OrderedDict([("valid", meas_valid), ("items", measurement), ("reasons", meas_reasons)])),
    ])


def acceptance_report(shards, checks, *, queries=None, grades=None, flags=None, statuses=(), sources=None,
                      commands=()):
    """The kit.vision-check/2 report: legacy "ok" (formula unchanged: no blocking check FAILED) beside
    execution_complete, coverage_complete and measurement_valid."""
    canonical = canonical_episodes(shards)
    probe_runs, _ = probe_records(shards)
    coverage = coverage_items(shards, queries or {}, canonical, probe_runs)
    measurement = measurement_items(canonical, probe_runs, coverage, grades)
    acceptance = acceptance_summary(checks, coverage, measurement, sources, commands)
    ok = not any(c["status"] == "FAIL" and c["kind"] == "blocking" for c in checks)
    return OrderedDict([
        ("schema", CHECK_SCHEMA), ("ok", ok),
        ("execution_complete", acceptance["execution"]["complete"]),
        ("coverage_complete", acceptance["coverage"]["complete"]),
        ("measurement_valid", acceptance["measurement"]["valid"]),
        ("acceptance", acceptance), ("flags", flags),
        ("shards", [{"dir": s["dir"], "run": s["run"], "kind": s["kind"], "rows": len(s["rows"])} for s in shards]),
        ("vx_status", [s["_path"] for s in statuses]),
        ("checks", checks),
    ])


def run_checks(dirs, *, statuses=(), queries=None, flags=None, lab=None, grades=None):
    """All checks; returns the kit.vision-check/2 report. grades: grades.jsonl rows (optional) for
    the image-dependence part of the default probe's measurement validity."""
    flags = dict({"allow_formula_tokens": False, "allow_test_stamp": False, "selftest_rows": None}, **(flags or {}))
    queries = queries or {}
    lab = lab or LazyLab()
    shards = load_shards(dirs, queries)
    if not shards and not statuses:
        raise ReportError("no shard directories (manifest.json or attempts/) and no --vx status")
    checks = [check_1(shards), check_2(shards), check_3(shards, flags), check_4(shards, flags),
              check_5(shards), check_6(shards), check_7(shards, statuses, lab), check_8(shards),
              check_9(shards), check_10(shards), check_11(shards), check_12(shards),
              check_13(shards, statuses, queries, flags)] + check_s2(shards)
    index = grade_index(grades) if grades is not None else None
    return acceptance_report(shards, checks, queries=queries, grades=index, flags=flags, statuses=statuses)


def _one_line(check):
    details = check["details"] or {}
    if check["status"] == "FAIL":
        first = (details.get("problems") or ["?"])[0]
        return f"{details.get('problem_count', len(details.get('problems') or []))} problem(s); first: {first}"
    if check["status"] == "N/A":
        return details.get("reason") or ""
    return ""


def _flag_text(value):
    return {True: "true", False: "false"}.get(value, "unknown")


def print_acceptance(report):
    acceptance = report["acceptance"]
    print(f"execution_complete: {_flag_text(report['execution_complete'])}")
    coverage = report["coverage_complete"]
    reasons = acceptance["coverage"]["reasons"]
    print(f"coverage_complete: {_flag_text(coverage)}"
          + (f" ({reasons[0]})" if coverage is not True and reasons else ""))
    valid = report["measurement_valid"]
    reasons = acceptance["measurement"]["reasons"]
    print(f"measurement_valid: {_flag_text(valid)}" + (f" - {reasons[0]}" if valid is not True and reasons else ""))


def _read_grades(path):
    try:
        return _read_jsonl(path)
    except (OSError, ValueError) as exc:
        raise ReportError(f"--grades {path}: {exc}")


def cmd_check(args):
    if not args.dirs and not args.vx:
        raise ReportError("give shard directories and/or --vx status files")
    report = run_checks(args.dirs, statuses=load_vx_statuses(args.vx), queries=load_query_index(args.queries),
                        flags={"allow_formula_tokens": args.allow_formula_tokens,
                               "allow_test_stamp": args.allow_test_stamp,
                               "selftest_rows": args.selftest_rows},
                        grades=_read_grades(args.grades) if args.grades else None)
    for shard in report["shards"]:
        print(f"shard {shard['dir']}: run {shard['run']}, {shard['kind']}, {shard['rows']} rows")
    for check in report["checks"]:
        print(f"#{check['id']:<2} {check['status']:<6} {check['kind']:<8} {check['name']}  {_one_line(check)}".rstrip())
    print_acceptance(report)
    print("OK" if report["ok"] else "BLOCKING CHECK FAILED")
    if args.out:
        VP.write_json(args.out, report)
        print(f"wrote {args.out}")
    return 0 if report["ok"] else 1


# ----------------------------------------------------------------------------- compare

def _clue_rate(score):
    score = score or {}
    total = score.get("clues_total") or 0
    return (score.get("clues_satisfied") or 0) / total if total else 0.0


def _episode_values(record):
    result = record["result"]
    score = result.get("score") or {}
    return {"solved": bool(score.get("solved")), "placement": score.get("placement_accuracy") or 0.0,
            "clues": _clue_rate(score), "tokens": result.get("generated_tokens") or 0,
            "turns": result.get("turns") or 0, "minutes": (result.get("seconds") or 0) / 60,
            "board_calls": board_calls(record)}


def collect_conditions(shards, queries, statuses):
    """{model: {condition: {case: values}}}, VX/VX-T filled from V for fallback rows, plus -PP variants."""
    data = defaultdict(lambda: defaultdict(dict))
    stamp = {}
    for shard in sorted(shards, key=lambda s: (s["started_at"], s["dir"])):
        if shard["kind"] == "probe":
            continue
        for uid, (path, record) in shard["results"].items():
            if summarize.is_infra(record["result"]):
                continue
            row = shard["rows"].get(uid) or queries.get(uid)
            query = VP.query_of(row) if row else None
            cond = condition_of(uid, query)
            if cond == "S2":
                continue
            values = _episode_values(record)
            values["uid"] = uid
            data[shard["model"]][cond][case_of(uid, query)] = values
            stamp[(shard["model"], cond, uid)] = shard["dir"]
    filled = Counter()
    for model, conds in data.items():
        for cond, mode in (("VX", "append"), ("VX-T", "replace")):
            status = next((s for s in statuses if s.get("mode") == mode and s.get("run") == model), None)
            if status is None:
                continue
            conds[cond + "-PP"] = dict(conds.get(cond, {}))
            itt = dict(conds.get(cond, {}))
            for key, entry in (status.get("entries") or {}).items():
                if entry.get("status") == "fallback_v" and key in conds.get("V", {}):
                    itt[key] = dict(conds["V"][key], filled_from_v=True)
                    filled[(model, cond)] += 1
            conds[cond] = itt
    return data, filled


def _summary(values):
    n = len(values)
    mean = (lambda k: sum(v[k] for v in values) / n if n else float("nan"))
    return {"n": n, "solved": sum(v["solved"] for v in values), "placement": mean("placement"),
            "clues": mean("clues"), "tokens": mean("tokens"), "turns": mean("turns"),
            "minutes": mean("minutes"), "board_calls": mean("board_calls"),
            "filled_from_v": sum(1 for v in values if v.get("filled_from_v"))}


def _ratio(a, b, key):
    total = sum(v[key] for v in a)
    return sum(v[key] for v in b) / total if total else float("nan")


def compare(data):
    conditions, pairs = [], []
    for model in sorted(data):
        conds = data[model]
        for cond in list(CONDITIONS) + ["VX-PP", "VX-T-PP"]:
            if cond in conds:
                conditions.append(dict(_summary(list(conds[cond].values())), model=model, condition=cond))
        for a, b in COMPARISONS:
            if a not in conds or b not in conds:
                continue
            shared = sorted(set(conds[a]) & set(conds[b]))
            va, vb = [conds[a][k] for k in shared], [conds[b][k] for k in shared]
            only_a = sum(1 for x, y in zip(va, vb) if x["solved"] and not y["solved"])
            only_b = sum(1 for x, y in zip(va, vb) if y["solved"] and not x["solved"])
            place = wilcoxon_signed_rank([v["placement"] for v in va], [v["placement"] for v in vb])
            clues = wilcoxon_signed_rank([v["clues"] for v in va], [v["clues"] for v in vb])
            sa, sb = _summary(va), _summary(vb)
            pairs.append({"model": model, "a": a, "b": b, "shared": len(shared),
                          "a_solved": sa["solved"], "b_solved": sb["solved"], "a_only": only_a, "b_only": only_b,
                          "mcnemar_p": summarize.mcnemar_exact(only_a, only_b),
                          "placement_a": sa["placement"], "placement_b": sb["placement"],
                          "placement_wilcoxon_p": place["p"], "placement_wilcoxon_n": place["n"],
                          "clues_a": sa["clues"], "clues_b": sb["clues"],
                          "clues_wilcoxon_p": clues["p"], "clues_wilcoxon_n": clues["n"],
                          "token_ratio": _ratio(va, vb, "tokens"), "turn_ratio": _ratio(va, vb, "turns"),
                          "minute_ratio": _ratio(va, vb, "minutes"),
                          "board_calls_a": sa["board_calls"], "board_calls_b": sb["board_calls"],
                          "b_filled_from_v": sb["filled_from_v"]})
    return conditions, pairs


def _fmt(x, digits=3):
    if isinstance(x, float):
        return "--" if x != x else f"{x:.{digits}g}"
    return str(x)


def write_compare(out, conditions, pairs):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "model", "condition", "a", "b", "n", "shared", "solved", "a_solved", "b_solved",
              "a_only", "b_only", "mcnemar_p", "placement", "placement_a", "placement_b", "placement_wilcoxon_p",
              "placement_wilcoxon_n", "clues", "clues_a", "clues_b", "clues_wilcoxon_p", "clues_wilcoxon_n",
              "tokens", "turns", "minutes", "token_ratio", "turn_ratio", "minute_ratio", "board_calls",
              "board_calls_a", "board_calls_b", "filled_from_v", "b_filled_from_v"]
    with open(out / "compare.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in conditions:
            writer.writerow(dict(row, kind="condition"))
        for row in pairs:
            writer.writerow(dict(row, kind="pair"))
    lines = ["# Screenshot conditions, paired by paired_case_id", "",
             "VX and VX-T include fallback rows filled from V (intention to treat); VX-PP and VX-T-PP are the "
             "usable rows only.", "",
             "| Model | Condition | n | Solved | Placement acc. | Clue rate | Tokens | Turns | Minutes | Board calls | From V |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in conditions:
        lines.append(f"| {r['model']} | {r['condition']} | {r['n']} | {r['solved']} | {_fmt(r['placement'])} | "
                     f"{_fmt(r['clues'])} | {_fmt(r['tokens'], 4)} | {_fmt(r['turns'])} | {_fmt(r['minutes'])} | "
                     f"{_fmt(r['board_calls'])} | {r['filled_from_v']} |")
    lines += ["", "## Paired comparisons (B against A on shared cases)", "",
              "| Model | A | B | Shared | Solved A/B | A only | B only | McNemar p | Placement A/B (Wilcoxon p) | "
              "Clues A/B (Wilcoxon p) | Tokens B/A | Turns B/A | Minutes B/A |",
              "|---|---|---|---:|---|---:|---:|---:|---|---|---:|---:|---:|"]
    for r in pairs:
        lines.append(f"| {r['model']} | {r['a']} | {r['b']} | {r['shared']} | {r['a_solved']}/{r['b_solved']} | "
                     f"{r['a_only']} | {r['b_only']} | {_fmt(r['mcnemar_p'])} | "
                     f"{_fmt(r['placement_a'])}/{_fmt(r['placement_b'])} ({_fmt(r['placement_wilcoxon_p'])}) | "
                     f"{_fmt(r['clues_a'])}/{_fmt(r['clues_b'])} ({_fmt(r['clues_wilcoxon_p'])}) | "
                     f"{_fmt(r['token_ratio'])} | {_fmt(r['turn_ratio'])} | {_fmt(r['minute_ratio'])} |")
    (out / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_compare(args):
    queries = load_query_index(args.queries)
    shards = load_shards(args.dirs, queries)
    if not shards:
        raise ReportError("no shard directories with results")
    data, _ = collect_conditions(shards, queries, load_vx_statuses(args.vx))
    conditions, pairs = compare(data)
    write_compare(args.out, conditions, pairs)
    for r in conditions:
        print(f"{r['model']} {r['condition']}: {r['solved']}/{r['n']} solved")
    print(f"wrote {args.out}/compare.md and compare.csv")
    return 0


# ----------------------------------------------------------------------------- grade-probe

SECONDARY = ("area_acc", "area_acc_perm", "partition_exact", "area_exact", "wall_f1", "object_f1",
             "object_exact", "legend_std_acc", "blocked_f1", "blocked_exact", "ground_exact", "ground_trivial",
             "door_f1", "door_exact", "cells_all_layers_acc")
FULL_METRICS = ("clue_all_exact", "clue_exact_rate", "clue_nows_rate", "clue_char_similarity",
                "people_exact", "area_names_exact", "p_star_s2")


def grade_probe_file(probe, query, run, time_limit=20.0):
    """grades.jsonl rows of one probe result: one per group that ran (status ok)."""
    rows = []
    for group, rec in (probe.get("groups") or {}).items():
        if (rec or {}).get("status") != "ok":
            continue
        response = rec.get("response") or {}
        obj, error = G.parse_response(response.get("content"))
        graded = G.grade(obj, query)
        sol = G.solvable(obj, query, time_limit_s=time_limit)
        row = OrderedDict([
            ("run", run), ("uid", probe.get("uid")), ("case", probe.get("paired_case_id")),
            ("size", probe.get("size") or graded.get("size")), ("band", probe.get("band")), ("group", group),
            ("status", rec.get("status")), ("parsed", obj is not None), ("parse_error", error),
            ("board_exact", bool(graded.get("board_exact"))), ("p_star", bool(sol.get("solvable"))),
            ("p_star_code", sol.get("code")),
        ])
        for key in SECONDARY:
            row[key] = graded.get(key)
        if group == "VF-off":
            full = G.grade_full(obj, query, p_star=bool(sol.get("solvable")))
            for key in FULL_METRICS:
                row[key] = full.get(key)
        usage = response.get("usage") or {}
        row["finish_reason"] = response.get("finish_reason")
        row["completion_tokens"] = usage.get("completion_tokens")
        row["image_case"] = (rec.get("image") or {}).get("image_case")
        # Added 10-25 (after every older key, so old readers are unaffected): truncation, the request's
        # sampling, the content / reasoning split and the image actually sent (None without an image).
        sampling = rec.get("sampling") or {}
        image = rec.get("image") or {}
        content, reasoning = response.get("content"), response.get("reasoning")
        row["truncated"] = response.get("finish_reason") == "length"
        row["max_tokens"] = sampling.get("max_tokens")
        row["thinking"] = sampling.get("thinking")
        row["temperature"] = sampling.get("temperature")
        row["content_empty"] = not (isinstance(content, str) and content.strip())
        row["reasoning_nonempty"] = isinstance(reasoning, str) and bool(reasoning.strip())
        row["image_width"] = image.get("width")
        row["image_height"] = image.get("height")
        row["image_tokens"] = image.get("expected_tokens")
        rows.append(row)
    return rows


def _group_summary(rows):
    n = len(rows)
    out = OrderedDict([("n", n), ("parsed", sum(r["parsed"] for r in rows)),
                       ("board_exact", sum(r["board_exact"] for r in rows)),
                       ("p_star", sum(r["p_star"] for r in rows))])
    for key in ("area_acc_perm", "cells_all_layers_acc", "object_f1", "blocked_f1", "door_f1", "wall_f1"):
        values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        out[key] = sum(values) / len(values) if values else None
    if any("clue_all_exact" in r for r in rows):
        out["clue_all_exact"] = sum(bool(r.get("clue_all_exact")) for r in rows)
        out["p_star_s2"] = sum(bool(r.get("p_star_s2")) for r in rows)
    out["p_star_codes"] = dict(Counter(r["p_star_code"] for r in rows if r["p_star_code"]))
    return out


def cmd_grade_probe(args):
    from lab_commit import assert_lab_commit

    lab = assert_lab_commit("vision_report")
    queries = load_query_index(args.queries)
    shards = load_shards(args.dirs, queries)
    probes = [(shard, probe) for shard in shards for _, (_, probe) in sorted(shard["probes"].items())]
    if not probes:
        raise ReportError("no *.probe.json under the given directories")
    rows, canary, statuses = [], defaultdict(Counter), defaultdict(Counter)
    for shard, probe in probes:
        uid = probe.get("uid")
        run = probe.get("run_name") or shard["run"]
        if uid not in queries:
            raise ReportError(f"{uid}: not in --queries {args.queries}")
        rows += grade_probe_file(probe, VP.query_of(queries[uid]), run, args.time_limit)
        ok = (probe.get("canary") or {}).get("ok")
        canary[run]["ok" if ok is True else "failed" if ok is False else "unknown"] += 1
        for group, rec in (probe.get("groups") or {}).items():
            statuses[(run, group)][(rec or {}).get("status")] += 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    VP.write_lines(out / "grades.jsonl", [json.dumps(r) for r in rows])
    summary = OrderedDict([("schema", "kit.probe-grades/1"), ("lab", lab),
                           ("rebuild_version", G.REBUILD_VERSION), ("probe_grading_sha256", G.source_sha256()),
                           ("queries", str(args.queries)), ("runs", OrderedDict())])
    md = ["# Perception probe grades", "",
          f"rebuild {G.REBUILD_VERSION}, probe_grading.py sha256 {G.source_sha256()[:12]}, "
          f"lab {lab.get('commit')} ({lab.get('source')})", "",
          "Valid: the uniform probe gate (parsed >= ceil(7n/8) and truncated <= n - ceil(7n/8), n = ok + "
          "http_error). Metrics of a group that fails it are shown as N/A; grade_summary.json keeps them.", "",
          "| Run | Group | Size | n | Parsed | Trunc | Valid | board_exact | P* | area_acc_perm | cells_all_layers_acc |",
          "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    by = defaultdict(list)
    for r in rows:
        by[(r["run"], r["group"])].append(r)
    canonical, _ = probe_records(shards)
    for run in sorted({r["run"] for r in rows}):
        entry = OrderedDict([("canary", dict(canary[run])), ("groups", OrderedDict())])
        gate_stats, _ = probe_run_stats([e[2] for e in canonical.get(run, {}).values()])
        for group in [g for g in PROBE_GROUP_ORDER if (run, g) in by]:
            members = by[(run, group)]
            sizes = OrderedDict()
            for size in sorted({r["size"] for r in members}, key=summarize.size_order):
                sizes[size] = _group_summary([r for r in members if r["size"] == size])
            stats = gate_stats.get(group)
            validity = None if stats is None else OrderedDict(
                (key, stats[key]) for key in ("role", "requested", "skipped", "http_error", "n", "parsed", "truncated",
                                              "unparsed_not_truncated", "need", "max_truncated", "valid", "na_reason"))
            entry["groups"][group] = OrderedDict([("all", _group_summary(members)), ("by_size", sizes),
                                                  ("statuses", dict(statuses[(run, group)])),
                                                  ("validity", validity)])
            valid = None if stats is None else stats["valid"]
            na = f"N/A ({_na_words(stats['na_reason'])})" if valid is False else None
            for label, s in [("all", entry["groups"][group]["all"])] + list(sizes.items()):
                trunc = sum(r.get("truncated") is True for r in members if label == "all" or r["size"] == label)
                cells = [na] * 4 if na else [s["board_exact"], s["p_star"], _fmt(s["area_acc_perm"]),
                                             _fmt(s["cells_all_layers_acc"])]
                shown = ("yes" if valid else (na or "--")) if label == "all" else ""
                md.append(f"| {run} | {group} | {label} | {s['n']} | {s['parsed']} | {trunc} | {shown} | "
                          + " | ".join(str(c) for c in cells) + " |")
        summary["runs"][run] = entry
        md.append(f"| {run} | canary | | {sum(canary[run].values())} | ok {canary[run]['ok']}, "
                  f"failed {canary[run]['failed']}, unknown {canary[run]['unknown']} | | | | | | |")
    VP.write_json(out / "grade_summary.json", summary)
    (out / "grade_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"graded {len(rows)} groups of {len(probes)} probe files; wrote {out}/grades.jsonl, "
          "grade_summary.json and grade_summary.md")
    return 0


# ----------------------------------------------------------------------------- shared report helpers

MEAN_KEYS = ("area_acc_perm", "cells_all_layers_acc", "object_f1", "blocked_f1", "door_f1", "wall_f1")


def _whole(value):
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _na_words(reason):
    return str(reason).replace("_", " ")


def _now_eastern():
    """ISO timestamp in America/New_York (the project's time zone); UTC if no tz database."""
    import datetime

    try:
        from zoneinfo import ZoneInfo

        return datetime.datetime.now(ZoneInfo("America/New_York")).replace(microsecond=0).isoformat()
    except Exception:  # noqa: BLE001 (no zoneinfo / tzdata): an explicit UTC offset instead
        return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _shard_label(shard):
    directory = Path(shard["dir"] if isinstance(shard, dict) else shard)
    return f"{directory.parent.name}/{directory.name}"


def _listing(entries):
    """{count, sha256_of_listing} of '<run dir>/<shard>/<path in shard> <sha256>' lines (sorted)."""
    lines = sorted(f"{_shard_label(shard)}/{Path(path).relative_to(shard['dir']).as_posix()} {_file_sha256(path)}"
                   for shard, path in entries)
    return OrderedDict([("count", len(lines)), ("sha256_of_listing", _sha("\n".join(lines) + "\n"))])


def _write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _one_probe_run(shards, what):
    runs, duplicates = probe_records(shards)
    if len(runs) != 1:
        raise ReportError(f"{what}: expected exactly one probe run, found {sorted(runs) or 'none'}")
    run, table = next(iter(runs.items()))
    return run, table, duplicates.get(run, [])


def _out_dir(path):
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _json_ready(value):
    return json.loads(json.dumps(value))


# ----------------------------------------------------------------------------- probe-stats

def paired_counts(a, b):
    """Paired 0/1 counts of two {uid: bool} maps on their shared uids, with the exact McNemar p."""
    common = sorted(set(a) & set(b))
    a_only = sum(1 for u in common if a[u] and not b[u])
    b_only = sum(1 for u in common if b[u] and not a[u])
    return OrderedDict([("n", len(common)), ("a", sum(1 for u in common if a[u])),
                        ("b", sum(1 for u in common if b[u])), ("a_only", a_only), ("b_only", b_only),
                        ("mcnemar_p", summarize.mcnemar_exact(a_only, b_only))])


def check_grades_against_raw(run, groups, rows):
    """grades.jsonl must hold exactly one row per (run, uid, group) whose raw group status is ok, with
    the same parse outcome as the raw response; returns the {(run, uid, group): row} index."""
    index = grade_index(rows)
    expected = set()
    for group, stats in groups.items():
        for raw in stats["_rows"]:
            if raw["status"] != "ok":
                continue
            key = (run, raw["uid"], group)
            expected.add(key)
            graded = index.get(key)
            if graded is None:
                raise ReportError(f"grades: no row for {run} {raw['uid']} {group}")
            if graded.get("status") != "ok" or bool(graded.get("parsed")) is not raw["parsed"]:
                raise ReportError(f"grades: {run} {raw['uid']} {group} parsed {graded.get('parsed')!r}, "
                                  f"but the raw response gives {raw['parsed']}")
    extra = sorted(set(index) - expected, key=str)
    if extra:
        raise ReportError(f"grades: {len(extra)} rows without an ok probe group (first {extra[0]})")
    return index


def parsed_only_metrics(members, comparable):
    """Metrics over the parsed rows only (k = parsed); non-comparable across models when the group
    fails the gate."""
    parsed = [r for r in members if r.get("parsed")]
    if not parsed:
        return None
    s = _group_summary(parsed)
    out = OrderedDict([("k", len(parsed)), ("board_exact", s["board_exact"]), ("p_star", s["p_star"])])
    for key in MEAN_KEYS:
        out[key] = s[key]
    out["comparable"] = bool(comparable)
    out["label"] = "comparable" if comparable else "non-comparable"
    return out


def paired_contrast(groups, members, a, b, label, caveat=None):
    """P* (and board_exact) of group b against group a, paired by uid; N/A unless both are valid."""
    for group in (a, b):
        stats = groups.get(group)
        if stats is None or stats["valid"] is not True:
            out = OrderedDict([("valid", None), ("na_reason", f"input_na:{group}"), ("a_group", a), ("b_group", b)])
            break
    else:
        out = OrderedDict([("valid", True), ("na_reason", None), ("a_group", a), ("b_group", b)])
        flags = {g: {r["uid"]: bool(r.get("p_star")) for r in members[g]} for g in (a, b)}
        out.update(paired_counts(flags[a], flags[b]))
        out["board_exact"] = paired_counts({r["uid"]: bool(r.get("board_exact")) for r in members[a]},
                                           {r["uid"]: bool(r.get("board_exact")) for r in members[b]})
    out["label"] = label
    if caveat:
        out["caveat"] = caveat
    return out


def pstar_vs_episode(groups, v_off, episodes):
    """2x2 of V-off P* against strict V solved, by case; N/A unless V-off is valid and --episodes given."""
    stats = groups.get("V-off")
    if stats is None or stats["valid"] is not True:
        out = OrderedDict([("valid", None), ("na_reason", "input_na:V-off")])
    elif episodes is None:
        out = OrderedDict([("valid", None), ("na_reason", "no_episodes")])
    else:
        pstar = {r.get("case") or case_of(r["uid"]): bool(r.get("p_star")) for r in v_off}
        common = sorted(set(pstar) & set(episodes))
        out = OrderedDict([("valid", True), ("na_reason", None), ("n", len(common))])
        for key in ("probe_pstar_true_V_solved", "probe_pstar_true_V_failed", "probe_pstar_false_V_solved",
                    "probe_pstar_false_V_failed"):
            out[key] = 0
        for case in common:
            out[f"probe_pstar_{str(pstar[case]).lower()}_V_{'solved' if episodes[case] else 'failed'}"] += 1
    out["caveat"] = PSTAR_CAVEAT
    return out


def solved_by_case(dirs, queries, condition="V"):
    """{case: strict solved} of the canonical non-infra episodes of one condition."""
    shards = load_shards(dirs, queries)
    canonical = canonical_episodes(shards)
    assert_canonical_matches_summarize(shards, canonical)
    out = {}
    for table in canonical.values():
        for uid, (shard, _, record) in table.items():
            query = _query(shard, uid, queries)
            if condition_of(uid, query) == condition and _scored_or_model_failure(record["result"]):
                out[case_of(uid, query)] = bool((record["result"].get("score") or {}).get("solved"))
    return out


def probe_validity_report(run, table, grade_rows, queries, episodes=None, inputs=None):
    """The kit.probe-validity/1 report of one canonical probe run."""
    probes = [entry[2] for entry in table.values()]
    groups, not_run = probe_run_stats(probes)
    run_rows = [r for r in grade_rows if r.get("run") == run]
    if not run_rows:
        raise ReportError(f"grades: no rows for run {run}")
    index = check_grades_against_raw(run, groups, run_rows)
    members = {g: [r for r in run_rows if r.get("group") == g] for g in groups}  # grades.jsonl order
    out_groups = OrderedDict()
    for group, stats in groups.items():
        entry = _public(stats)
        entry["metrics"] = _group_summary(members[group]) if stats["valid"] is True else None
        entry["parsed_only"] = parsed_only_metrics(members[group], stats["valid"] is True)
        out_groups[group] = entry
    default = probe_default_item(run, groups, index)
    derived = OrderedDict([
        ("image_dependence", default["image_dependence"]),
        ("scale_effect_pstar", paired_contrast(groups, members, "V-off", "V2-off", SCALE_LABEL)),
        ("v_on_vs_v_off", paired_contrast(groups, members, "V-off", "V-on", "diagnostic arm, exploratory",
                                          V_ON_CAVEAT)),
        ("pstar_vs_V_episode", pstar_vs_episode(groups, members.get("V-off", []), episodes)),
    ])
    v_uids = {uid for uid, row in queries.items() if condition_of(uid, VP.query_of(row)) == "V"}
    return OrderedDict([
        ("schema", PROBE_VALIDITY_SCHEMA), ("run", run), ("model", model_of(run)), ("generated_at", _now_eastern()),
        ("gate", OrderedDict([("rule", "parsed >= ceil(7n/8) and truncated <= n - ceil(7n/8)"),
                              ("n_definition", "ok + http_error records of the run that requested the group"),
                              ("truncation", "finish_reason == 'length'"),
                              ("core_groups", list(CORE_PROBE_GROUPS)),
                              ("provenance", "7/8 is the plan's threshold (section 6 #8, probe gate item 2); "
                                             "applying it to every model, to S-off and to the non-core groups "
                                             "is a uniform extension adopted after the 10-22 design review"),
                              ("metrics_denominator", "metrics are grade-probe's _group_summary over the graded "
                                                      "ok rows; http_error rows are not graded and are counted "
                                                      "under http_error")])),
        ("inputs", inputs or OrderedDict()),
        ("uids", OrderedDict([("probe_records", len(table)), ("query_v_rows", len(v_uids)),
                              ("missing", sorted(v_uids - set(table))), ("extra", sorted(set(table) - v_uids))])),
        ("groups", out_groups), ("not_run", not_run),
        ("run_level", OrderedDict([("probe_default_valid", default["valid"]),
                                   ("format_control_failed", default["format_control_failed"]),
                                   ("reasons", default["reasons"])])),
        ("derived", derived),
    ])


def _cell(entry, key, digits=3):
    if entry["valid"] is False:
        return f"N/A ({_na_words(entry['na_reason'])})"
    metrics = entry.get("metrics")
    if not metrics:
        return "--"
    value = metrics.get(key)
    return _fmt(value, digits) if isinstance(value, float) else str(value)


def write_probe_validity(out, report):
    out = _out_dir(out)
    VP.write_json(out / "probe_validity.json", report)
    fields = ["run", "group", "role", "requested", "skipped", "http_error", "n", "parsed", "truncated", "at_cap",
              "unparsed_not_truncated", "content_empty", "reasoning_nonempty", "need", "max_truncated", "valid",
              "na_reason", "thinking", "temperature", "max_tokens", "completion_tokens_median", "board_exact",
              "p_star", "cells_all_layers_acc", "parsed_only_k", "parsed_only_board_exact", "parsed_only_p_star",
              "parsed_only_cells_all_layers_acc", "parsed_only_comparable"]
    rows = []
    for group, g in report["groups"].items():
        row = {k: g.get(k) for k in fields}
        row.update(run=report["run"], group=group,
                   thinking="|".join(str(v) for v in g["sampling"]["thinking"]),
                   temperature="|".join(str(v) for v in g["sampling"]["temperature"]),
                   max_tokens="|".join(str(v) for v in g["sampling"]["max_tokens"]),
                   completion_tokens_median=(g["completion_tokens"] or {}).get("median"))
        for key in ("board_exact", "p_star", "cells_all_layers_acc"):
            row[key] = (g["metrics"] or {}).get(key)
            row["parsed_only_" + key] = (g["parsed_only"] or {}).get(key)
        row["parsed_only_k"] = (g["parsed_only"] or {}).get("k")
        row["parsed_only_comparable"] = (g["parsed_only"] or {}).get("comparable")
        rows.append(row)
    _write_csv(out / "probe_validity.csv", fields, rows)
    lines = [f"# Probe measurement validity: {report['run']}", "",
             f"Generated {report['generated_at']}. Gate: {report['gate']['rule']} (n = ok + http_error). "
             f"{report['gate']['provenance']}.", "",
             "| Group | Role | Parsed k/n | Truncated k/n | Need | Status | board_exact | P* | "
             "cells_all_layers_acc (mean over k parsed of n) | Parsed-only (k; P*; cells) |",
             "|---|---|---|---|---:|---|---:|---:|---:|---|"]
    for group, g in report["groups"].items():
        status = "valid" if g["valid"] else f"N/A ({_na_words(g['na_reason'])})"
        cells = _cell(g, "cells_all_layers_acc")
        if g["valid"]:
            cells += f" (k {g['parsed']} of n {g['n']})"
        po = g["parsed_only"]
        po_text = "--" if not po else (f"k {po['k']}; {po['p_star']}; {_fmt(po['cells_all_layers_acc'])}"
                                       + ("" if po["comparable"] else " (non-comparable)"))
        lines.append(f"| {group} | {g['role']} | {g['parse_rate']} | {g['truncation_rate']} | {g['need']} | {status} | "
                     f"{_cell(g, 'board_exact')} | {_cell(g, 'p_star')} | {cells} | {po_text} |")
    rl = report["run_level"]
    lines += ["", f"Default probe valid: {_flag_text(rl['probe_default_valid'])}; format control failed: "
                  f"{rl['format_control_failed']}."]
    lines += [f"- {reason}" for reason in rl["reasons"]]
    lines += ["", "## Derived contrasts (exploratory)", ""]
    for name, d in report["derived"].items():
        if d.get("valid") is None:
            lines.append(f"- {name}: N/A ({d.get('na_reason')})")
        elif name == "image_dependence":
            lines.append(f"- {name}: V>S {d['v_gt_s']}/{d['n']} (both parsed k={d['k']}), need {d['need']}: "
                         f"{'pass' if d['valid'] else 'fail'}")
        elif name == "pstar_vs_V_episode":
            lines.append(f"- {name}: P* true & V solved {d['probe_pstar_true_V_solved']}, P* true & failed "
                         f"{d['probe_pstar_true_V_failed']}, P* false & solved {d['probe_pstar_false_V_solved']}, "
                         f"P* false & failed {d['probe_pstar_false_V_failed']} ({d['caveat']})")
        else:
            lines.append(f"- {name}: {d['a_group']} P* {d['a']}/{d['n']} vs {d['b_group']} {d['b']}/{d['n']} "
                         f"({d['a_only']} only {d['a_group']}, {d['b_only']} only {d['b_group']}; McNemar p "
                         f"{_fmt(d['mcnemar_p'])}){'; ' + d['caveat'] if d.get('caveat') else ''}")
    (out / "probe_validity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_probe_stats(args):
    queries = load_query_index(args.queries)
    shards = load_shards(args.dirs, queries)
    run, table, duplicates = _one_probe_run(shards, "probe-stats")
    if duplicates:
        raise ReportError(f"{run}: {len(duplicates)} uids have more than one probe record (first {duplicates[0]})")
    unknown = sorted(uid for uid in table if uid not in queries)
    if unknown:
        raise ReportError(f"{len(unknown)} probe uids are not in --queries (first {unknown[0]})")
    episodes = solved_by_case(args.episodes, queries) if args.episodes else None
    inputs = OrderedDict([("grades", OrderedDict([("path", str(args.grades)), ("sha256", _file_sha256(args.grades))])),
                          ("queries", OrderedDict([("path", str(args.queries)), ("sha256", _file_sha256(args.queries))])),
                          ("episodes", [str(d) for d in args.episodes or []]),
                          ("probe_records", _listing([(e[0], e[1]) for e in table.values()]))])
    report = probe_validity_report(run, table, _read_grades(args.grades), queries, episodes, inputs)
    write_probe_validity(args.out, report)
    for group, g in report["groups"].items():
        print(f"{run} {group}: parsed {g['parse_rate']}, truncated {g['truncation_rate']}, "
              + ("valid" if g["valid"] else f"N/A ({g['na_reason']})"))
    print(f"probe_default_valid: {_flag_text(report['run_level']['probe_default_valid'])}")
    print(f"wrote {args.out}/probe_validity.json, probe_validity.md and probe_validity.csv")
    return 0


# ----------------------------------------------------------------------------- image-stats

PROBE_IMAGE_GROUPS = (("probe V-off", "V-off", "published PNG, no resize"),
                      ("probe V2-off", "V2-off", "2x nearest-neighbour upscale of the published PNG"),
                      ("probe V-on", "V-on", "published PNG, no resize"),
                      ("probe S-off", "S-off", "published PNG of another puzzle of the same size"))
PIXEL_LIMITS_NOTE = "min/max pixel limits not recorded in synced files"


def _size_key(text):
    try:
        return tuple(int(x) for x in text.split("x"))
    except ValueError:
        return (10 ** 9, 0)


def image_summary(images, scale, source):
    """images: [(width, height, tokens)] (one per puzzle or episode)."""
    sizes = Counter(f"{w}x{h}" for w, h, _ in images)
    by_size = defaultdict(set)
    for w, h, tokens in images:
        by_size[f"{w}x{h}"].add(tokens)
    tokens = _median_range(t for _, _, t in images)
    if tokens is not None:
        tokens["source"] = source
    out = OrderedDict([("n", len(images)),
                       ("png_sizes", OrderedDict(sorted(sizes.items(), key=lambda kv: _size_key(kv[0])))),
                       ("scale", scale), ("tokens", tokens),
                       ("tokens_by_size", OrderedDict((k, sorted(by_size[k])[0] if len(by_size[k]) == 1
                                                       else sorted(by_size[k])) for k in sorted(by_size, key=_size_key)))])
    valid = [(w * h / 1e6, t) for w, h, t in images if _is_number(t) and w and h]
    if valid:
        mp = [m for m, _ in valid]
        tpm = [t / m for m, t in valid]
        toks = [t for _, t in valid]
        out["observation"] = OrderedDict([
            ("megapixels", OrderedDict([("min", round(min(mp), 4)), ("max", round(max(mp), 4))])),
            ("tokens_per_megapixel", OrderedDict([("min", round(min(tpm), 2)), ("max", round(max(tpm), 2))])),
            ("pixel_range_ratio", round(max(mp) / min(mp), 4)),
            ("token_range_ratio", round(max(toks) / min(toks), 4) if min(toks) else None)])
    return out


def _one(values):
    values = _distinct(values)
    return values[0] if len(values) == 1 else values


def image_stats_report(shards, queries, receipt=None, inputs=None):
    run, table, duplicates = _one_probe_run(shards, "image-stats")
    probes = [entry[2] for entry in table.values()]
    by_case = {}
    for uid, (_, _, probe) in table.items():
        by_case[probe.get("paired_case_id") or case_of(uid)] = probe
    conditions = OrderedDict()
    for label, group, scale in PROBE_IMAGE_GROUPS:
        images, canary = [], 0
        for probe in probes:
            rec = (probe.get("groups") or {}).get(group) or {}
            image = rec.get("image")
            if rec.get("status") != "ok" or not isinstance(image, dict):
                continue
            images.append((image.get("width"), image.get("height"), image.get("expected_tokens")))
            check = ((probe.get("canary") or {}).get("checks") or {}).get(group) or {}
            canary += check.get("measured") is not None and check.get("measured") == check.get("expected")
        entry = image_summary(images, scale, "processor (probe canary)")
        if group in CANARY_GROUPS:
            entry["canary_measured_eq_expected"] = canary
        conditions[label] = entry
    canonical = canonical_episodes(shards)
    assert_canonical_matches_summarize(shards, canonical)
    used, episode_runs = OrderedDict(), defaultdict(list)
    per_cond = defaultdict(lambda: {"images": [], "eq": 0, "url": 0, "v_on": 0, "v_on_compared": 0,
                                    "receipt": 0, "frames": 0, "with_frames": 0, "missing_audits": [],
                                    "first_turn": [], "infra_skipped": 0, "no_probe": []})
    for erun, etable in canonical.items():
        for uid, (shard, _, record) in etable.items():
            query = _query(shard, uid, queries)
            cond = condition_of(uid, query)
            if cond not in ("V", "VT"):
                continue
            acc = per_cond[cond]
            if not _scored_or_model_failure(record["result"]):
                acc["infra_skipped"] += 1
                continue
            if erun not in episode_runs[cond]:
                episode_runs[cond].append(erun)
            urls = VP.image_urls(query) if query else []
            if not urls:
                raise ReportError(f"{uid}: no image URL in its query row (pass --queries)")
            case = case_of(uid, query)
            probe = by_case.get(case)
            if probe is None:  # a case the probe did not cover: listed, not joined (none in S1)
                acc["no_probe"].append(uid)
                continue
            v_off = (probe.get("groups") or {}).get("V-off") or {}
            image = v_off.get("image") or {}
            if urls[0] != image.get("source"):
                raise ReportError(f"{uid}: image {urls[0]} is not the probe V-off image {image.get('source')} of {case}")
            acc["url"] += 1
            sha = image.get("sha256")
            v_on = (((probe.get("groups") or {}).get("V-on") or {}).get("image") or {})
            if v_on.get("source") == image.get("source") and v_on.get("sha256"):
                acc["v_on_compared"] += 1
                if v_on["sha256"] != sha:
                    raise ReportError(f"{uid}: probe V-on and V-off sha256 of {urls[0]} differ")
                acc["v_on"] += 1
            if receipt is not None:
                if receipt.get(urls[0]) != sha:
                    raise ReportError(f"{uid}: receipt sha256 of {urls[0]} differs from the probe V-off image")
                acc["receipt"] += 1
            size = f"{image.get('width')}x{image.get('height')}"
            tokens = ((shard["preflight"] or {}).get("expected_tokens") or {}).get(size)
            if not _is_number(tokens):
                raise ReportError(f"{uid}: the vision preflight of {_shard_label(shard)} has no tokens for {size}")
            acc["images"].append((image.get("width"), image.get("height"), tokens))
            acc["eq"] += tokens == image.get("expected_tokens")
            audit = shard["audits"].get(uid)
            if audit is None:
                acc["missing_audits"].append(uid)
            else:
                acc["frames"] += audit.get("frames") or 0
                acc["with_frames"] += bool(audit.get("frames"))
            events = record.get("events") or []
            acc["first_turn"].append((events[0].get("usage") or {}).get("prompt_tokens") if events else None)
            used[_shard_label(shard)] = shard
    for cond in ("V", "VT"):
        if cond not in per_cond:
            continue
        acc = per_cond[cond]
        n = len(acc["images"])
        entry = image_summary(acc["images"], "published PNG, no resize",
                              "processor (vision preflight of the episode's own shard)")
        entry["runs"] = episode_runs[cond]
        entry["join"] = OrderedDict([("no_probe_record", acc["no_probe"]),
                                     ("url_eq_probe_v_off_source", _rate(acc["url"], n)),
                                     ("sha_v_on_eq_v_off", _rate(acc["v_on"], acc["v_on_compared"])),
                                     ("sha_receipt_eq_v_off", _rate(acc["receipt"], n) if receipt is not None else None)])
        entry["tokens_equal_probe_v_off"] = acc["eq"]
        entry["frames"] = OrderedDict([("total", acc["frames"]), ("episodes_with_frames", acc["with_frames"]),
                                       ("missing_audits", acc["missing_audits"])])
        entry["first_turn_prompt_tokens"] = _median_range(acc["first_turn"])
        entry["infrastructure_records_skipped"] = acc["infra_skipped"]
        conditions[cond] = entry
    pres = [(label, shard["preflight"]) for label, shard in sorted(used.items()) if shard["preflight"]]
    infos = [p.get("expected_info") or {} for _, p in pres]
    grids = OrderedDict()
    for info in infos:
        for size, grid in sorted((info.get("grids") or {}).items(), key=lambda kv: _size_key(kv[0])):
            if size in grids and grids[size] != grid:
                raise ReportError(f"preflight grids for {size} differ between shards")
            grids[size] = grid
    revision = _one(i.get("revision") for i in infos)
    probe_shards = {_shard_label(e[0]): e[0] for e in table.values()}
    processor = OrderedDict([
        ("model", _one(i.get("model") for i in infos)), ("revision", revision),
        ("processor_class", _one(i.get("processor_class") for i in infos)),
        ("transformers", _one(i.get("transformers") for i in infos)),
        ("merge_size", _one(i.get("merge_size") for i in infos)),
        ("grids", grids),
        ("formula_matches_processor", OrderedDict((label, p.get("formula_matches_processor")) for label, p in pres)),
        ("expected_source", _one(p.get("expected_source") for _, p in pres)),
        ("pixel_limits", None), ("pixel_limits_note", PIXEL_LIMITS_NOTE),
        ("revision_matches_probe_manifest", bool(infos) and all(
            s["manifest"].get("revision") == revision for s in probe_shards.values())),
        ("source", "native vision_preflight.json of the episode shards (probe runs have no preflight)"),
    ])
    versions = OrderedDict([
        ("probe", _one(s["manifest"].get("versions") for s in probe_shards.values())),
        ("native", _one(s["manifest"].get("versions") for s in used.values())),
    ])
    observations = OrderedDict((label, entry.get("observation")) for label, entry in conditions.items())
    return OrderedDict([
        ("schema", IMAGE_STATS_SCHEMA), ("probe_run", run), ("model", model_of(run)),
        ("generated_at", _now_eastern()), ("inputs", inputs or OrderedDict()),
        ("duplicate_probe_records", duplicates), ("conditions", conditions), ("processor", processor),
        ("versions", versions), ("observations", observations),
        ("observations_note", "machine-computed; any reading of them (for example a processor pixel cap) is "
                              "an inference"),
    ])


def write_image_stats(out, report):
    out = _out_dir(out)
    VP.write_json(out / "image_stats.json", report)
    lines = [f"# Image sizes and vision tokens: {report['model']}", "", f"Generated {report['generated_at']}.", "",
             "| Condition | n | PNG sizes (kinds: range) | Scale | Tokens median [min, max] | Source | Joins / checks |",
             "|---|---:|---|---|---|---|---|"]
    for label, c in report["conditions"].items():
        sizes = list(c["png_sizes"])
        size_text = f"{len(sizes)}: {sizes[0]} .. {sizes[-1]}" if sizes else "--"
        t = c["tokens"] or {}
        tok = f"{_whole(t.get('median'))} [{t.get('min')}, {t.get('max')}]" if t else "--"
        extra = []
        if "canary_measured_eq_expected" in c:
            extra.append(f"canary measured == expected {c['canary_measured_eq_expected']}/{c['n']}")
        if "join" in c:
            extra.append(f"URL join {c['join']['url_eq_probe_v_off_source']}, preflight tokens == probe "
                         f"{c['tokens_equal_probe_v_off']}/{c['n']}, frames {c['frames']['total']} in "
                         f"{c['frames']['episodes_with_frames']} episodes")
        lines.append(f"| {label} | {c['n']} | {size_text} | {c['scale']} | {tok} | {t.get('source', '--')} | "
                     f"{'; '.join(extra) or '--'} |")
    p = report["processor"]
    lines += ["", f"Processor: {p['processor_class']}, transformers {p['transformers']}, merge_size {p['merge_size']}, "
                  f"revision {p['revision']}; pixel limits: {p['pixel_limits_note']}.",
              "", "PNG sizes (probe V-off): " + ", ".join(
                  f"{k}:{v}" for k, v in report["conditions"].get("probe V-off", {}).get("png_sizes", {}).items())]
    (out / "image_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_image_stats(args):
    queries = load_query_index(args.queries)
    shards = load_shards(args.dirs, queries)
    receipt = None
    inputs = OrderedDict([("queries", OrderedDict([("path", str(args.queries)), ("sha256", _file_sha256(args.queries))])),
                          ("dirs", [str(d) for d in args.dirs])])
    if args.receipt:
        receipt = (_read_json(args.receipt) or {}).get("files")
        if not isinstance(receipt, dict):
            raise ReportError(f"--receipt {args.receipt}: no 'files' map")
        inputs["receipt"] = OrderedDict([("path", str(args.receipt)), ("sha256", _file_sha256(args.receipt))])
    report = image_stats_report(shards, queries, receipt, inputs)
    write_image_stats(args.out, report)
    for label, c in report["conditions"].items():
        print(f"{label}: n {c['n']}, tokens {c['tokens']}")
    print(f"wrote {args.out}/image_stats.json and image_stats.md")
    return 0


# ----------------------------------------------------------------------------- failures

FAILURE_TYPES = ("solved", "infrastructure", "correct_placement_verdict_unparsed", "correct_placement_wrong_verdict",
                 "wrong_placement_submitted", "episode_timeout", "generation_or_context_limit",
                 "turn_limit_tool_protocol", "turn_limit_other", "unsubmitted_other")
WRONG_PLACEMENT_SUBTYPES = ("incomplete_placement", "base_rule_violation", "clue_violation",
                            "correct_verdict_wrong_grid", "wrong_complete_placement")
# One class per tool observation with an error, decided in this order. arg_validation_harness covers
# the harness's own argument checks on the murdoku and case_note tools (VALIDATION_ERRORS).
OBSERVATION_CLASSES = ("no_native_call", "unknown_tool", "after_episode_end", "python_timeout", "python_memory",
                       "python_exception", "arg_validation_harness", "arg_validation_other_tool", "other_error")
PROTOCOL_CLASSES = ("no_native_call", "unknown_tool")
ARGUMENT_HINT = "Use the provided function tools with their required arguments."
KNOWN_TOOLS = ("murdoku", "workspace", "memory", "run_python", "case_note")
COORDINATE_ANSWER = re.compile(r"^\s*[a-nA-N]\s*\d{1,2}\s*$")
VERDICT_CAVEAT = "the verdict is one of a few and guessable; verdict_correct alone overstates"


def observation_class(call, obs):
    error = str(obs.get("error"))
    if error == "No native tool call provided":
        return "no_native_call"
    if error == "unknown tool":
        return "unknown_tool"
    if error.startswith("Episode already ended"):
        return "after_episode_end"
    if error.startswith("TimeoutError: Python execution exceeded"):
        return "python_timeout"
    if error.startswith("MemoryError"):
        return "python_memory"
    if "traceback" in obs:
        return "python_exception"
    if obs.get("hint") == ARGUMENT_HINT:
        if _tool_name(call) in ("murdoku", "case_note") and error in VALIDATION_ERRORS:
            return "arg_validation_harness"
        return "arg_validation_other_tool"
    return "other_error"


def episode_profile(record, condition, audit=None):
    """Failure type, flags and counts of one episode record (section 4 of the 10-25 report fix)."""
    result = record.get("result") or {}
    score = result.get("score") if isinstance(result.get("score"), dict) else {}
    events = record.get("events") or []
    classes, unknown_names = Counter(), Counter()
    protocol_turns = stood = length_turns = no_calls = 0
    for event in events:
        no_calls += not event.get("tool_calls")
        found = []
        for _, call, obs in iter_observations({"events": [event]}):
            if isinstance(obs, dict) and obs.get("error"):
                found.append(observation_class(call, obs))
            if _tool_name(call) == "murdoku" and _arguments(call).get("action") == "check" \
                    and STOOD_ON in json.dumps(obs, ensure_ascii=False):
                stood += 1
        classes.update(found)
        protocol_turns += any(c in PROTOCOL_CLASSES for c in found)
        for call in event.get("tool_calls") or []:
            name = _tool_name(call)
            if name not in KNOWN_TOOLS:
                unknown_names[name or "<empty>"] += 1
        length_turns += event.get("finish_reason") == "length"
    validation = sum(1 for _, _, obs in iter_observations(record)
                     if isinstance(obs, dict) and obs.get("error") in VALIDATION_ERRORS) \
        if condition in ("V", "VT", "VX") else 0
    termination = result.get("termination")
    submitted = result.get("submit_turn") is not None
    turns = result.get("turns") or 0
    subtype = None
    if score.get("solved"):
        primary = "solved"
    elif termination in FAILURE_TERMINATIONS or summarize.is_infra(result):
        primary = "infrastructure"
    elif submitted:
        if score.get("placement_exact"):
            primary = ("correct_placement_verdict_unparsed" if score.get("answer_parsed") is None
                       else "correct_placement_wrong_verdict")
        else:
            primary = "wrong_placement_submitted"
            if not score.get("placement_complete"):
                subtype = "incomplete_placement"
            elif score.get("base_rule_violations"):
                subtype = "base_rule_violation"
            elif not score.get("clues_all_satisfied"):
                subtype = "clue_violation"
            elif score.get("answer_correct"):
                subtype = "correct_verdict_wrong_grid"
            else:
                subtype = "wrong_complete_placement"
    elif termination == "episode_timeout":
        primary = "episode_timeout"
    elif termination in ("generation_limit", "context_limit"):
        primary = "generation_or_context_limit"
    elif termination == "turn_limit":
        primary = ("turn_limit_tool_protocol" if turns > 0 and 2 * protocol_turns >= turns
                   else "turn_limit_other")
    else:
        primary = "unsubmitted_other"
    raw = score.get("answer_raw")
    violations = score.get("base_rule_violations")
    flags = OrderedDict([
        ("placement_exact", bool(score.get("placement_exact"))),
        ("placement_complete", bool(score.get("placement_complete"))),
        ("answer_correct", bool(score.get("answer_correct"))),
        ("answer_parsed", score.get("answer_parsed") is not None),
        ("submitted", submitted),
        ("verdict_matches_own_placement", bool(score.get("verdict_matches_own_placement"))),
        ("base_rule_violation", _is_number(violations) and violations > 0),
        ("clues_all_satisfied", bool(score.get("clues_all_satisfied"))),
        ("answer_is_coordinate", isinstance(raw, str) and bool(COORDINATE_ANSWER.match(raw))),
        ("answer_is_json_blob", isinstance(raw, str) and raw.strip().startswith("{")),
        ("turn_limit", termination == "turn_limit"),
        ("truncated_turn", bool(result.get("truncated_turns")) or length_turns > 0),
        ("reasoning_only_turn", bool(result.get("reasoning_only_turns"))),
        ("context_clear", bool(result.get("context_clears"))),
        ("cannot_stand_feedback", stood > 0),
    ])
    for name in OBSERVATION_CLASSES:
        flags[name] = classes[name] > 0
    flags["call_unknown_tool_name"] = bool(unknown_names)
    flags["new_frames"] = None if condition == "T" or audit is None else bool(audit.get("frames"))
    anomaly = None
    if primary != "infrastructure" and submitted != (termination == "terminal"):
        anomaly = f"submitted {submitted} but termination {termination!r}"
    return OrderedDict([
        ("primary", primary), ("subtype", subtype), ("flags", flags), ("error_classes", dict(classes)),
        ("turns", turns), ("protocol_error_turns", protocol_turns), ("cannot_stand_checks", stood),
        ("length_turns", length_turns), ("turns_without_tool_calls", no_calls),
        ("frames", None if condition == "T" or audit is None else audit.get("frames") or 0),
        ("vision_validation_errors", validation), ("unknown_tool_names", dict(unknown_names)),
        ("termination", termination), ("solved", bool(score.get("solved"))), ("answer_raw", raw),
        ("anomaly", anomaly),
    ])


def failure_table(profiles):
    """Aggregate [(uid, shard label, profile)] of one model x condition."""
    n = len(profiles)
    primary = OrderedDict((t, 0) for t in FAILURE_TYPES)
    subtypes = OrderedDict((t, 0) for t in WRONG_PLACEMENT_SUBTYPES)
    flags_all, flags_failed = Counter(), Counter()
    errors = OrderedDict((c, 0) for c in OBSERVATION_CLASSES)
    totals = Counter()
    unknown = Counter()
    cases = defaultdict(list)
    anomalies = []
    frames_known = False
    for uid, label, p in profiles:
        primary[p["primary"]] += 1
        if p["subtype"]:
            subtypes[p["subtype"]] += 1
        for key, value in p["flags"].items():
            flags_all[key] += bool(value)
            if not p["solved"]:
                flags_failed[key] += bool(value)
        for key, value in p["error_classes"].items():
            errors[key] += value
        for key in ("turns", "protocol_error_turns", "cannot_stand_checks", "length_turns",
                    "turns_without_tool_calls", "vision_validation_errors"):
            totals[key] += p[key]
        if p["frames"] is not None:
            frames_known = True
            totals["frames"] += p["frames"]
        totals["solved_with_cannot_stand_feedback"] += p["solved"] and p["flags"]["cannot_stand_feedback"]
        unknown.update(p["unknown_tool_names"])
        if p["primary"] != "solved":
            cases[p["primary"]].append(uid)
        if p["anomaly"]:
            anomalies.append(OrderedDict([("uid", uid), ("shard", label), ("issue", p["anomaly"])]))
    flag_names = list(profiles[0][2]["flags"]) if profiles else []
    out_totals = OrderedDict((k, totals[k]) for k in ("turns", "protocol_error_turns", "cannot_stand_checks",
                                                     "length_turns", "turns_without_tool_calls",
                                                     "solved_with_cannot_stand_feedback", "vision_validation_errors"))
    out_totals["frames"] = totals["frames"] if frames_known else None
    out_totals["error_observations"] = errors
    out_totals["unknown_tool_names"] = dict(unknown)
    return OrderedDict([
        ("n", n), ("failed", n - primary["solved"]),
        ("strict_solved", sum(p["solved"] for _, _, p in profiles)),
        ("placements_all_correct", flags_all["placement_exact"]),
        ("verdict_correct", flags_all["answer_correct"]),
        ("verdict_matches_own_placement", flags_all["verdict_matches_own_placement"]),
        ("primary", primary), ("wrong_placement_subtypes", subtypes),
        ("flags_all", OrderedDict((k, flags_all[k]) for k in flag_names)),
        ("flags_failed", OrderedDict((k, flags_failed[k]) for k in flag_names)),
        ("totals", out_totals), ("anomalies", anomalies),
        ("cases", OrderedDict((t, sorted(cases[t])) for t in FAILURE_TYPES if cases.get(t))),
    ])


def failures_report(shards, queries, inputs=None):
    canonical = canonical_episodes(shards, kinds=None)
    assert_canonical_matches_summarize(shards, canonical, kinds=None)
    grouped = defaultdict(list)
    lines = []
    for run, table in canonical.items():
        for uid, (shard, _, record) in table.items():
            query = _query(shard, uid, queries)
            cond = condition_of(uid, query)
            profile = episode_profile(record, cond, shard["audits"].get(uid))
            grouped[(shard["model"], cond)].append((uid, _shard_label(shard), profile))
            raw = profile["answer_raw"]
            lines.append(OrderedDict([
                ("model", shard["model"]), ("cond", cond), ("uid", uid), ("shard", _shard_label(shard)),
                ("primary", profile["primary"]), ("subtype", profile["subtype"]), ("flags", profile["flags"]),
                ("error_classes", profile["error_classes"]), ("turns", profile["turns"]),
                ("protocol_error_turns", profile["protocol_error_turns"]), ("termination", profile["termination"]),
                ("answer_raw", raw[:80] if isinstance(raw, str) else raw)]))
    models = OrderedDict()
    for model in sorted({m for m, _ in grouped}):
        models[model] = OrderedDict()
        for cond in sorted({c for m, c in grouped if m == model}, key=_cond_order):
            models[model][cond] = failure_table(sorted(grouped[(model, cond)], key=lambda x: x[0]))
    lines.sort(key=lambda r: (r["model"], _cond_order(r["cond"]), r["uid"]))
    report = OrderedDict([
        ("schema", FAILURES_SCHEMA), ("generated_at", _now_eastern()), ("inputs", inputs or OrderedDict()),
        ("precedence", list(FAILURE_TYPES)),
        ("rules", OrderedDict([
            ("strict_solved", "score.solved (placement_exact and answer_correct); unchanged official score"),
            ("submitted", "result.submit_turn is not None"),
            ("turn_limit_tool_protocol", "turn_limit, turns > 0 and 2 * protocol_error_turns >= turns; a protocol "
                                         "error turn has a no_native_call or unknown_tool observation"),
            ("wrong_placement_subtypes", "the lab's classify_outcome order (scoring.py at 52f85f1)"),
            ("verdict_correct", VERDICT_CAVEAT),
            ("observation_classes", list(OBSERVATION_CLASSES)),
            ("vision_validation_errors", "check #11's predicate: observations whose error is in VALIDATION_ERRORS "
                                         "(V, VT and VX only)")])),
        ("models", models),
    ])
    return report, lines


def write_failures(out, report, lines):
    out = _out_dir(out)
    VP.write_json(out / "failures.json", report)
    VP.write_lines(out / "cases.jsonl", [json.dumps(line, ensure_ascii=False) for line in lines])
    fields = ["model", "cond", "n", "strict_solved", "placements_all_correct", "verdict_correct",
              "verdict_matches_own_placement"] + list(FAILURE_TYPES) + list(WRONG_PLACEMENT_SUBTYPES)
    rows = []
    md = ["# Episode failure types", "", f"Generated {report['generated_at']}. Primary types are mutually exclusive "
          "and evaluated in this order: " + ", ".join(report["precedence"]) + ". Strict solved is the official "
          "score, unchanged. " + VERDICT_CAVEAT + ".", "",
          "| Model | Cond | n | Strict solved | Placements all correct | Verdict correct | Verdict matches own "
          "placement | " + " | ".join(FAILURE_TYPES[1:]) + " |",
          "|---|---|---:|---:|---:|---:|---:|" + "---:|" * (len(FAILURE_TYPES) - 1)]
    for model, conds in report["models"].items():
        for cond, t in conds.items():
            row = dict(model=model, cond=cond, **{k: t[k] for k in fields[2:7]})
            row.update(t["primary"])
            row.update(t["wrong_placement_subtypes"])
            rows.append(row)
            md.append(f"| {model} | {cond} | {t['n']} | {t['strict_solved']} | {t['placements_all_correct']} | "
                      f"{t['verdict_correct']} | {t['verdict_matches_own_placement']} | "
                      + " | ".join(str(t["primary"][k]) for k in FAILURE_TYPES[1:]) + " |")
    _write_csv(out / "failures.csv", fields, rows)
    flag_names = ["no_native_call", "unknown_tool", "arg_validation_harness", "arg_validation_other_tool",
                  "python_exception", "python_timeout", "truncated_turn", "cannot_stand_feedback",
                  "answer_is_coordinate", "answer_is_json_blob"]
    md += ["", "## Non-exclusive flags among failed episodes (k/failed)", "",
           "| Model | Cond | " + " | ".join(flag_names) + " |", "|---|---|" + "---:|" * len(flag_names)]
    for model, conds in report["models"].items():
        for cond, t in conds.items():
            md.append(f"| {model} | {cond} | " + " | ".join(f"{t['flags_failed'][f]}/{t['failed']}"
                                                         for f in flag_names) + " |")
    (out / "failures.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def cmd_failures(args):
    queries = load_query_index(args.queries)
    shards = load_shards(args.dirs, queries)
    if not any(s["kind"] != "probe" for s in shards):
        raise ReportError("no episode shard directories")
    inputs = OrderedDict([("queries", OrderedDict([("path", str(args.queries)), ("sha256", _file_sha256(args.queries))])),
                          ("dirs", [str(d) for d in args.dirs])])
    report, lines = failures_report(shards, queries, inputs)
    write_failures(args.out, report, lines)
    for model, conds in report["models"].items():
        for cond, t in conds.items():
            print(f"{model} {cond}: n {t['n']}, strict solved {t['strict_solved']}, "
                  + ", ".join(f"{k} {v}" for k, v in t["primary"].items() if v and k != "solved"))
    print(f"wrote {args.out}/failures.json, failures.md, failures.csv and cases.jsonl")
    return 0


# ----------------------------------------------------------------------------- revalidate

LOCAL_RECOMPUTE = (2, 3, 4, 9, 10, 11)
REPLACEMENT_KEYS = ("model", "revision", "protocol", "versions", "bench_module", "asset_root")


def retire_resolved_infra(shards):
    """An
    infrastructure-failure record leaves its shard's check input when the same run has a valid
    record of that uid with the same model, revision, protocol, versions, bench module, asset root and
    query row. Returns (shards, retired records)."""
    valid = {}
    for shard in sorted(shards, key=lambda s: (s["started_at"], s["dir"])):
        if shard["kind"] != "vision":
            continue
        for uid, entry in shard["results"].items():
            if not summarize.is_infra(entry[1]["result"]):
                valid[shard["run"], uid] = (shard, entry)
    out, retired = [], []
    for shard in shards:
        drop = set()
        if shard["kind"] == "vision":
            for uid, entry in shard["results"].items():
                if not summarize.is_infra(entry[1]["result"]) or (shard["run"], uid) not in valid:
                    continue
                selected, selected_entry = valid[shard["run"], uid]
                if any(shard["manifest"].get(k) != selected["manifest"].get(k) for k in REPLACEMENT_KEYS):
                    raise ReportError(f"{uid}: replacement model, protocol or runtime differs")
                if shard["rows"].get(uid) != selected["rows"].get(uid):
                    raise ReportError(f"{uid}: replacement query differs")
                drop.add(uid)
                retired.append(OrderedDict([("run", shard["run"]), ("uid", uid), ("failed_record", str(entry[0])),
                                            ("failed_termination", entry[1]["result"].get("termination")),
                                            ("selected_valid_record", str(selected_entry[0]))]))
        view = dict(shard)
        if drop:
            view["planned"] = [uid for uid in shard["planned"] if uid not in drop]
            for key in ("rows", "results", "frames", "tokenize", "audits"):
                view[key] = OrderedDict((uid, value) for uid, value in shard[key].items() if uid not in drop)
        out.append(view)
    return out, retired


def path_normalizer(shards):
    """A function mapping every absolute shard path inside strings and keys to '<run dir>/<shard>'
    (so a report made on the GPU host and a local recomputation compare equal)."""
    labels = sorted({_shard_label(s) for s in shards}, key=len, reverse=True)
    if not labels:
        return lambda value: value
    pattern = re.compile(r"(?<![^\s'\"(\[])[^\s'\"]*/(" + "|".join(re.escape(l) for l in labels) + r")(?=$|[/\s'\":),\]])")

    def norm(value):
        if isinstance(value, str):
            return pattern.sub(r"\1", value)
        if isinstance(value, dict):
            return {norm(k): norm(v) for k, v in value.items()}
        if isinstance(value, list):
            return [norm(v) for v in value]
        return value
    return norm


def _completion_episodes(completion, run_conditions):
    """{cond: episodes entry} from either completion.json layout (V / VT keys, or run-name keys)."""
    out = OrderedDict()
    for key, entry in ((completion or {}).get("episodes") or {}).items():
        cond = key if key in CONDITIONS else run_conditions.get(key)
        if cond is None:
            raise ReportError(f"--completion: episodes key {key!r} is neither a condition nor a given run")
        out[cond] = OrderedDict([("source_key", key), ("expected", entry.get("expected")),
                                 ("valid", entry.get("valid")), ("solved", entry.get("solved")),
                                 ("to_rerun", entry.get("to_rerun")), ("extra", entry.get("extra"))])
    return out


def revalidate_report(dirs, queries, legacy, legacy_path, completion=None, completion_path=None, grades=None,
                      grades_path=None):
    shards = load_shards(dirs, queries)
    if not shards:
        raise ReportError("no shard directories")
    resolved = legacy.get("resolved_infrastructure_failures")
    retired = []
    if resolved:
        shards, retired = retire_resolved_infra(shards)
    norm = path_normalizer(shards)

    def key(entries):
        return sorted(json.dumps(norm(dict(e)), sort_keys=True) for e in entries or [])
    if key(retired) != key(resolved):
        raise ReportError(f"retired infrastructure records {key(retired)} differ from the legacy list {key(resolved)}")
    legacy_checks = OrderedDict((c["id"], c) for c in legacy.get("checks") or [])
    if sorted(legacy_checks) != list(range(1, 20)):
        raise ReportError(f"--checks: check ids {sorted(legacy_checks)}, expected 1-19")
    flags = dict({"allow_formula_tokens": False, "allow_test_stamp": False, "selftest_rows": None},
                 **(legacy.get("flags") or {}))
    local = {2: check_2(shards), 3: check_3(shards, flags), 4: check_4(shards, flags), 9: check_9(shards),
             10: check_10(shards), 11: check_11(shards)}
    recompute, differences = OrderedDict(), OrderedDict()
    for number in LOCAL_RECOMPUTE:
        mine = norm(_json_ready(local[number]))
        theirs = norm(_json_ready(legacy_checks[number]))
        same = (mine["status"], mine["details"]) == (theirs["status"], theirs["details"])
        recompute[str(number)] = "same" if same else "differs"
        if not same:
            differences[str(number)] = OrderedDict([("legacy", theirs), ("local", mine)])
    new8 = check_8(shards)
    checks = [new8 if number == 8 else legacy_checks[number] for number in range(1, 20)]
    sources = {number: ("recomputed" if number == 8 else "carried_over") for number in range(1, 20)}
    commands = []
    for name, code in ((completion or {}).get("commands") or {}).items():
        if name == "check_raw":  # the raw check before the infra resolution; legacy postprocess skips it too
            continue
        commands.append(OrderedDict([("id", f"command:{name}"), ("name", f"exit {code}"),
                                     ("status", "PASS" if code == 0 else "FAIL"), ("source", "carried_over")]))
    report = acceptance_report(shards, checks, queries=queries, grades=grades, flags=legacy.get("flags"),
                               sources=sources, commands=commands)
    report["vx_status"] = legacy.get("vx_status", [])
    canonical = canonical_episodes(shards)
    run_conditions = {}
    for run, table in canonical.items():
        conds = {condition_of(uid, _query(s, uid, queries)) for uid, (s, _, _) in table.items()}
        if len(conds) == 1:
            run_conditions[run] = conds.pop()
    report["generated_at"] = _now_eastern()
    report["check_sources"] = OrderedDict((str(k), v) for k, v in sources.items())
    report["local_recompute"] = recompute
    report["local_recompute_differences"] = differences
    report["legacy"] = OrderedDict([
        ("checks_path", str(legacy_path)), ("checks_sha256", _file_sha256(legacy_path)),
        ("schema", legacy.get("schema")), ("ok", legacy.get("ok")),
        ("check_8_status", legacy_checks[8]["status"]),
        ("resolved_infrastructure_failures", resolved or []),
        ("completion_path", str(completion_path) if completion_path else None),
        ("completion_sha256", _file_sha256(completion_path) if completion_path else None),
        ("completion_complete", (completion or {}).get("complete") if completion is not None else None),
        ("commands", (completion or {}).get("commands") if completion is not None else None),
        ("episodes", _completion_episodes(completion, run_conditions) if completion is not None else None),
        ("probe", (completion or {}).get("probe") if completion is not None else None),
        ("note", "legacy ok / complete keep their old meaning (no blocking check failed / commands exited 0 "
                 "and nothing was missing); they are not measurement validity"),
    ])
    report["inputs"] = OrderedDict([("grades", OrderedDict([("path", str(grades_path)),
                                                            ("sha256", _file_sha256(grades_path))])
                                     if grades_path else None)])
    report["retired_infrastructure_records"] = [norm(dict(r)) for r in retired]
    return report


def cmd_revalidate(args):
    out = Path(args.out).resolve()
    checks_path = Path(args.checks).resolve()
    inputs = [checks_path, Path(args.queries).resolve()]
    inputs += [Path(p).resolve() for p in (args.completion, args.grades) if p]
    if out in inputs:
        raise ReportError(f"--out {out} is one of the inputs")
    if checks_path.parent in out.parents:
        raise ReportError(f"--out {out} lies inside the folder of --checks ({checks_path.parent}); old reports are "
                          "never rewritten")
    try:
        legacy = _read_json(checks_path)
        completion = _read_json(args.completion) if args.completion else None
    except (OSError, ValueError) as exc:
        raise ReportError(f"unreadable input: {exc}")
    if not str(legacy.get("schema", "")).startswith("kit.vision-check/"):
        raise ReportError(f"--checks: schema {legacy.get('schema')!r} is not a kit.vision-check report")
    queries = load_query_index(args.queries)
    grades = grade_index(_read_grades(args.grades)) if args.grades else None
    report = revalidate_report(args.dirs, queries, legacy, checks_path, completion,
                               Path(args.completion).resolve() if args.completion else None, grades,
                               Path(args.grades).resolve() if args.grades else None)
    VP.write_json(out, report)
    print(f"legacy ok {report['legacy']['ok']}, legacy #8 {report['legacy']['check_8_status']}, "
          f"legacy complete {report['legacy']['completion_complete']}")
    print(f"#8 recomputed: {next(c for c in report['checks'] if c['id'] == 8)['status']}; local recompute "
          + ", ".join(f"#{k} {v}" for k, v in report["local_recompute"].items()))
    print_acceptance(report)
    print(f"ok (new #8): {_flag_text(report['ok'])}")
    print(f"wrote {out}")
    return 0


# ----------------------------------------------------------------------------- CLI

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="acceptance checks of plan section 6")
    c.add_argument("dirs", nargs="*", help="shard result directories (manifest.json, done.json, attempts/) "
                   "or run directories holding them")
    c.add_argument("--vx", nargs="+", default=[], help="vx_status.<run>.<mode>.json files (vision_prep.py vx)")
    c.add_argument("--queries", help="query JSONL holding the input rows when a manifest's input is not readable")
    c.add_argument("--allow-formula-tokens", action="store_true",
                   help="accept expected image tokens from the formula instead of the processor (local tests)")
    c.add_argument("--allow-test-stamp", action="store_true",
                   help="accept a lab commit from KIT_LAB_COMMIT_STAMP instead of git (local tests)")
    c.add_argument("--selftest-rows", type=int,
                   help="#13: a selftest vx_status must cover exactly this many rows (106 for gate G3)")
    c.add_argument("--grades", help="grades.jsonl of the probe runs (grade-probe): adds the image-dependence "
                   "condition to the default probe's measurement validity (without it: unknown)")
    c.add_argument("--out", help="write the kit.vision-check/2 report here")
    c.set_defaults(func=cmd_check)
    m = sub.add_parser("compare", help="T / VT / VX / VX-T / V paired by paired_case_id")
    m.add_argument("dirs", nargs="+")
    m.add_argument("--queries", required=True, help="query JSONL with every compared row (for paired_case_id)")
    m.add_argument("--vx", nargs="+", default=[], help="vx_status files (fallback rows are filled from V)")
    m.add_argument("--out", required=True)
    m.set_defaults(func=cmd_compare)
    g = sub.add_parser("grade-probe", help="grade perception probe results (needs the pinned lab)")
    g.add_argument("dirs", nargs="+", help="probe shard directories or run directories holding them")
    g.add_argument("--queries", required=True, help="query JSONL holding the probed vision rows")
    g.add_argument("--out", required=True)
    g.add_argument("--time-limit", type=float, default=20.0, help="CP-SAT seconds per transcription for P*")
    g.set_defaults(func=cmd_grade_probe)
    ps = sub.add_parser("probe-stats", help="probe measurement validity: parse/truncation counts, the uniform "
                        "7/8 gate, N/A metrics, image dependence and derived contrasts (standard library)")
    ps.add_argument("dirs", nargs="+", help="probe shard directories or the probe run directory (one run)")
    ps.add_argument("--grades", required=True, help="grades.jsonl of these probe files (grade-probe output); "
                    "the metric source")
    ps.add_argument("--queries", required=True, help="query JSONL holding the probed vision (V) rows")
    ps.add_argument("--episodes", nargs="+", help="V episode run or shard directories (P* vs strict V solved)")
    ps.add_argument("--out", required=True, help="output directory (probe_validity.json, .md, .csv)")
    ps.set_defaults(func=cmd_probe_stats)
    im = sub.add_parser("image-stats", help="PNG sizes, scaling, processor image tokens per probe group and per "
                        "V / VT episode, frames, processor info (standard library)")
    im.add_argument("dirs", nargs="+", help="the probe run and the V and VT episode runs of one model")
    im.add_argument("--queries", required=True, help="query JSONL with the V and VT rows (image URLs)")
    im.add_argument("--receipt", help="the dataset receipt.json (files: {path: sha256}); checks the image sha256")
    im.add_argument("--out", required=True, help="output directory (image_stats.json, image_stats.md)")
    im.set_defaults(func=cmd_image_stats)
    fa = sub.add_parser("failures", help="mutually exclusive failure types, flags and error classes of T / V / "
                        "VT episodes (standard library)")
    fa.add_argument("dirs", nargs="+", help="episode run or shard directories (text and screenshot)")
    fa.add_argument("--queries", required=True, help="query JSONL with every episode row")
    fa.add_argument("--out", required=True, help="output directory (failures.json, .md, .csv, cases.jsonl)")
    fa.set_defaults(func=cmd_failures)
    rv = sub.add_parser("revalidate", help="a kit.vision-check/2 report from an existing checks.json: #8 "
                        "recomputed, checks that need the GPU host's logs carried over, coverage and measurement added")
    rv.add_argument("dirs", nargs="+", help="the probe, V and VT run directories the old report covered")
    rv.add_argument("--queries", required=True, help="query JSONL with every planned row (planned uids)")
    rv.add_argument("--checks", required=True, help="the existing checks.json (read only)")
    rv.add_argument("--completion", help="the existing completion.json (read only; either layout)")
    rv.add_argument("--grades", help="grades.jsonl of the probe run (enables the image-dependence condition)")
    rv.add_argument("--out", required=True, help="the new report; must not be an input and must not lie in the "
                    "folder of --checks")
    rv.set_defaults(func=cmd_revalidate)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
