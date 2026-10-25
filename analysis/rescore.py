#!/usr/bin/env python3
"""Strict versus format-tolerant scoring of every counted episode, by replaying its tool calls.

Each counted episode (the record the canonical merge keeps, as in bench/summarize.py) is replayed on a
fresh scratchpad with Murdoku Lab's own action code at the commit the runs used (extracted with
git archive into a temporary folder): every murdoku tool call in order, until the first accepted submit.

- strict: the calls as sent. This must reproduce the recorded score of every episode; mismatches are
  listed, and the script exits with an error if there are any.
- tolerant: before a call reaches the environment, the cell of a place call and the cells of a submit
  are normalised: quotes, brackets and spaces stripped; row-first cells such as 4f, 4 f, 4-f or 5,e
  read as f4 / e5; a placements object sent as a JSON string decoded; a person key such as
  "Adrian (A)" read by its first known name. A submit without a usable placements object takes its
  arrangement from another argument that holds one (a misspelt key such as placerments, or answer).
  Numeric tuples such as (4, 4) stay unreadable (their order and base are ambiguous). Nothing else
  changes: the arrangement and the named murderer must both be right.
- arrangement only (reference): a submitted episode whose tolerant arrangement is exactly right,
  whatever murderer it named. The arrangement determines the murderer, so this adds the episodes lost
  only in the verdict field.
Episodes that never submitted stay unsolved under every rule. The strict score is the benchmark's
score; the tolerant rule is a format-sensitivity analysis on the same trajectories.

Usage:
    python analysis/rescore.py --murdoku-lab /path/to/murdoku-lab [--runs-dir runs] > rescore.txt
Writes results/text/scoring_episodes.csv (one row per counted episode).
"""

import argparse
import atexit
import csv
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402
from common import (DEFAULT_LARGE, DEFAULT_RUNS, DEFAULT_VALIDATION, RESULTS, counted_records,  # noqa: E402
                    load_queries)

CELL = re.compile(r"^[a-z][0-9]+$")
ROW_FIRST = re.compile(r"^([0-9]+)[\s,;:\-]*([a-z])$")
COL_FIRST_SPLIT = re.compile(r"^([a-z])[\s,;:\-]+([0-9]+)$")
KEYS = ("solved", "placement_exact", "placement_cells_correct", "placement_cells_claimed", "answer_correct")
LAB = {}  # the Murdoku Lab names this script uses, imported from the pinned commit


def import_murdoku_lab(checkout, commit):
    """Import the scoring code of Murdoku Lab at `commit`, extracted from the git checkout."""
    tmp = tempfile.mkdtemp(prefix=f"murdoku-lab-{commit}-")
    atexit.register(shutil.rmtree, tmp, True)
    archive = subprocess.run(["git", "-C", str(checkout), "archive", commit, "murdoku_lab"], check=True,
                             capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(archive)).extractall(tmp)
    sys.path.insert(0, tmp)
    from murdoku_lab.core.instance import Case
    from murdoku_lab.core.theme import Theme, canonical_theme
    from murdoku_lab.environment.actions import apply_structured_action
    from murdoku_lab.environment.scoring import score_episode
    from murdoku_lab.environment.state import Scratchpad
    LAB.update(Case=Case, Theme=Theme, canonical_theme=canonical_theme, Scratchpad=Scratchpad,
               apply_structured_action=apply_structured_action, score_episode=score_episode)


def new_pad(q):
    case = LAB["Case"].from_json(q["murdoku_case"])
    theme = LAB["Theme"].from_json(q["murdoku_theme"]) if q.get("murdoku_theme") else LAB["canonical_theme"](case)
    theme.validate(case)
    return LAB["Scratchpad"](case, theme)


def murdoku_calls(record):
    for event in record.get("events") or []:
        for call in event.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") != "murdoku":
                continue
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                continue  # unparseable arguments never reached the environment
            if isinstance(args, dict):
                yield args


def tolerant_cell(value):
    if not isinstance(value, str):
        return value
    s = value.strip().strip("\"'`").strip().strip("()[]{}").strip().lower()
    if CELL.match(s):
        return s
    m = ROW_FIRST.match(s)
    if m:
        return m.group(2) + m.group(1)
    m = COL_FIRST_SPLIT.match(s)
    if m:
        return m.group(1) + m.group(2)
    return value


def tolerant_person(name, pad):
    if not isinstance(name, str) or pad.sym(name) is not None:
        return name
    s = name.strip().strip("\"'`").strip()
    if pad.sym(s) is not None:
        return s
    for token in re.findall(r"[A-Za-z][A-Za-z'\-]*", s):
        if pad.sym(token) is not None:
            return token
    return name


def as_mapping(value):
    """A person -> cell mapping given as an object or as a JSON string (also {"placements": {...}})."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if isinstance(value, dict) and isinstance(value.get("placements"), dict):
        value = value["placements"]
    return value if isinstance(value, dict) and value else None


def tolerant_args(args, pad):
    a = dict(args)
    if a.get("action") == "place":
        a["person"] = tolerant_person(a.get("person"), pad)
        a["cell"] = tolerant_cell(a.get("cell"))
    elif a.get("action") == "submit":
        placements = as_mapping(a.get("placements"))
        if placements is None:
            # The arrangement under a misspelt key (placerments) or in answer; keys naming "place" first.
            for key in sorted(a, key=lambda k: ("place" not in k.lower(), k)):
                if key not in ("action", "placements", "murderer"):
                    placements = as_mapping(a[key])
                    if placements is not None:
                        break
        if placements is not None:
            a["placements"] = {tolerant_person(k, pad): tolerant_cell(v) for k, v in placements.items()
                               if isinstance(v, str)}
    return a


def replay(q, record, tolerant):
    pad = new_pad(q)
    for args in murdoku_calls(record):
        if tolerant:
            args = tolerant_args(args, pad)
        try:
            out = LAB["apply_structured_action"](pad, args, q.get("allow_check", True), q.get("murdoku_reward"))
        except Exception:  # the harness returned these as errors; any placements already applied stay applied
            continue
        if out.get("done"):
            return out["score"], True
    return LAB["score_episode"](pad.case, pad.theme, pad, None), False


def rescore(runs_dir, run, queries, group, rows, mismatches, no_score):
    for uid, (r, record) in counted_records(runs_dir, run).items():
        q = queries[uid]
        strict, _ = replay(q, record, False)
        tol, _ = replay(q, record, True)
        recorded = r.get("score") or {}
        if not recorded:  # an episode stopped by its time limit keeps no score; it counts as unsolved
            no_score.append((run, uid, r.get("termination")))
            if strict.get("solved"):
                mismatches.append((run, uid, {"solved": (None, True)}))
        elif any(strict.get(k) != recorded.get(k) for k in KEYS):
            mismatches.append((run, uid, {k: (recorded.get(k), strict.get(k)) for k in KEYS
                                          if strict.get(k) != recorded.get(k)}))
        submitted = r.get("submit_turn") is not None
        rows.append({
            "group": group, "run": run, "prompt_uid": uid,
            "board": "%dx%d" % (q["murdoku_case"]["scene"]["W"], q["murdoku_case"]["scene"]["H"]),
            "submitted": int(submitted), "strict": int(bool(recorded.get("solved"))),
            "strict_replay": int(bool(strict.get("solved"))), "tolerant": int(bool(tol.get("solved")) and submitted),
            "arrangement_only": int(bool(tol.get("placement_exact")) and submitted),
            "strict_cells_claimed": strict.get("placement_cells_claimed"),
            "tolerant_cells_claimed": tol.get("placement_cells_claimed"),
            "answer_correct": int(bool(recorded.get("answer_correct"))),
            "answer_raw": (recorded.get("answer_raw") or "")[:80], "answer_parsed": recorded.get("answer_parsed") or "",
            "answer_key": q["murdoku_case"].get("answer_key", ""), "victim": q["murdoku_case"].get("victim", ""),
        })


def report(rows, mismatches, no_score):
    print("== replay check: strict replay against the recorded score (%s)" % ", ".join(KEYS))
    print("episodes replayed %d, mismatches %d; without a recorded score %d (%s), all unsolved in the replay too" % (
        len(rows), len(mismatches), len(no_score), dict(Counter(t for _, _, t in no_score))))
    for m in mismatches[:20]:
        print("   ", m)

    print("\n== validation runs: strict / tolerant / arrangement only (solved of valid)")
    by_run = OrderedDict()
    for row in rows:
        by_run.setdefault(row["run"], []).append(row)
    for run, rs in by_run.items():
        if rs[0]["group"] not in ("validation", "reference"):
            continue
        s, t, a = (sum(x[k] for x in rs) for k in ("strict", "tolerant", "arrangement_only"))
        note = "" if rs[0]["group"] == "validation" else "   (reference, outside the main tables)"
        print("%-36s n %3d | strict %3d | tolerant %3d (+%d) | arrangement only %3d (+%d)%s" % (
            run, len(rs), s, t, t - s, a, a - s, note))

    print("\n== large boards per model (8 episodes = 2 boards x 4 replicates): strict / tolerant / arrangement only")
    for model in study.LARGE_MODELS + study.LARGE_SUPPLEMENT + study.LARGE_REFERENCE:
        rs = [x for x in rows if x["run"].startswith(model + ".native.large-r")]
        s, t, a = (sum(x[k] for x in rs) for k in ("strict", "tolerant", "arrangement_only"))
        p4 = {k: sum(any(x[k] for x in rs if x["prompt_uid"] == u) for u in {x["prompt_uid"] for x in rs})
              for k in ("strict", "tolerant")}
        print("%-26s n %d | strict %d | tolerant %d (+%d) | arrangement only %d | pass@4 strict %d/2, tolerant %d/2%s" % (
            model, len(rs), s, t, t - s, a, p4["strict"], p4["tolerant"],
            "" if model in study.LARGE_MODELS else "   (outside the main tables)"))

    print("\n== totals")
    for group in ("validation", "large"):
        rs = [x for x in rows if x["group"] == group]
        print("%-10s episodes %d | strict %d | tolerant %d (+%d) | arrangement only %d (+%d)" % (
            group, len(rs), sum(x["strict"] for x in rs), sum(x["tolerant"] for x in rs),
            sum(x["tolerant"] - x["strict"] for x in rs), sum(x["arrangement_only"] for x in rs),
            sum(x["arrangement_only"] - x["strict"] for x in rs)))
    print("tolerant never loses an episode: %s" % all(x["tolerant"] >= x["strict"] for x in rows))

    print("\n== validation episodes with the exact arrangement that the tolerant rule still leaves unsolved: "
          "what the verdict said")
    kinds, per_run = Counter(), Counter()
    for x in rows:
        if x["group"] != "validation" or not x["arrangement_only"] or x["tolerant"]:
            continue
        raw = x["answer_raw"].strip()
        if not raw:
            kind = "no murderer given"
        elif raw.startswith("{"):
            kind = "the arrangement as JSON"
        elif CELL.match(raw.lower()):
            kind = "a cell (the victim-cell task's answer form)"
        elif x["answer_parsed"] == x["victim"]:
            kind = "the victim"
        elif x["answer_parsed"]:
            kind = "another person"
        else:
            kind = "unreadable text"
        kinds[kind] += 1
        per_run[x["run"]] += 1
    print("%d episodes: %s" % (sum(kinds.values()), dict(kinds)))
    print("by run: %s" % dict(per_run))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--murdoku-lab", required=True, help="Murdoku Lab git checkout (any branch)")
    parser.add_argument("--commit", default="52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd",
                        help="the Murdoku Lab commit the runs used (v0.2.0)")
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--validation", default=str(DEFAULT_VALIDATION), help="validation.text.jsonl")
    parser.add_argument("--large", default=str(DEFAULT_LARGE), help="large.text.jsonl")
    parser.add_argument("--out", default=str(RESULTS / "scoring_episodes.csv"))
    args = parser.parse_args(argv)

    import_murdoku_lab(args.murdoku_lab, args.commit)
    qv, ql = load_queries(args.validation), load_queries(args.large)
    rows, mismatches, no_score = [], [], []
    for run in study.VALIDATION:
        rescore(args.runs_dir, run, qv, "validation", rows, mismatches, no_score)
    for run in study.VALIDATION_REFERENCE + list(study.NOCAP.values()):
        rescore(args.runs_dir, run, qv, "reference", rows, mismatches, no_score)
    for model in study.LARGE_MODELS + study.LARGE_SUPPLEMENT + study.LARGE_REFERENCE:
        group = "large" if model in study.LARGE_MODELS else "large-reference"
        for run in study.large_runs(model):
            rescore(args.runs_dir, run, ql, group, rows, mismatches, no_score)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report(rows, mismatches, no_score)
    print(f"\nwrote {args.out}")
    if mismatches:
        raise SystemExit(f"{len(mismatches)} episodes do not replay to their recorded score")


if __name__ == "__main__":
    main()
