#!/usr/bin/env python3
"""Self-test of the perception probe's grading and rebuild on the true transcriptions.

Exercises probe_grading.py (the code that grade-probe, P* and vision_prep.py vx actually run) against
the pinned Murdoku Lab commit (asserted at start-up, lab_commit.py).

Per case (text row <case> paired with its screenshot row <case>-vision), the true transcription
probe_grading.truth() must
  1. re-derive every layer of the text view's scene (areas, objects, ground, blocked, doors) with
     no format problem;
  2. rebuild (probe_grading.rebuild, REBUILD_VERSION) to the identical Scene JSON (scene_equal);
  3. grade perfect (board_exact, area/object/door scores 1) and be solvable (P*: the true clues
     prove the recorded solution and verdict on the rebuilt scene; CP-SAT).
Then 11 simulated reading errors are applied to every case, and their effect on the grades must
match the pre-registered expectations below (EXPECTATIONS). "multi_cell_sprites_read_as_one_cell"
finds the sprites drawn across several squares with Murdoku Lab's own merge rule on the public
observation (murdoku_lab/visual/art.py:365-382, connected_components at :254, the merge tuple at
:368).

Exit 0 when every case passes every check and every expectation holds, 1 otherwise, 2 for
unusable input. The report goes to OUT/selftest_report.json (schema kit.probe-selftest/1).

Usage, from the repository root ($PYTHON is the grader's Python, at the pinned commit):
    $PYTHON -I vision/perception_probe_selftest.py data/hf/query_rollouts.jsonl \\
        --asset-root data/hf --expect 106 --out probe_selftest
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

SCHEMA = "kit.probe-selftest/1"
CHECKS = ("area", "obj", "ground", "blocked", "doors", "no_format_problem", "rebuild_identical",
          "grade_perfect", "solvable")
# Murdoku Lab 52f85f1 murdoku_lab/visual/art.py:368-377: arts drawn as one sprite over a filled
# rectangle of same-area cells.
MERGE_ART = ("table", "carpet", "bed", "car", "golf_cart", "water", "sand", "generic")
KINDS = ["fenced_with_thinking", "swap_two_area_numbers", "areas_shifted_one_column", "drop_one_door",
         "drop_all_doors", "one_object_cell_moved", "two_object_names_swapped",
         "multi_cell_sprites_read_as_one_cell", "one_legend_name_paraphrased", "ground_shading_ignored",
         "one_blocked_mark_missed"]
SCORES = ("area_acc", "area_acc_perm", "wall_f1", "object_acc", "object_f1", "blocked_f1", "door_f1",
          "cells_all_layers_acc")


class InputError(Exception):
    pass


def read_rows(path, split):
    text, vision = {}, {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            q = row.get("query", row)
            if split and q.get("split", split) != split:
                continue
            case = q.get("paired_case_id")
            if q.get("murdoku_observation", "text") == "text" and q.get("prompt_uid") == case:
                text[case] = q
            elif q.get("prompt_uid") == f"{case}-vision" and q.get("murdoku_view", "board") == "board":
                vision[case] = q
    return text, vision


# ----------------------------------------------------------------------------- sprites (lab merge rule)

def merged_sprites(query):
    """[[cell labels of one sprite drawn over 2+ squares], ...] by the lab's own merge rule."""
    from murdoku_lab.core.instance import Case
    from murdoku_lab.core.theme import Theme
    from murdoku_lab.environment.state import Scratchpad
    from murdoku_lab.visual.art import connected_components
    from murdoku_lab.visual.projection import public_observation

    case = Case.from_json(query["murdoku_case"])
    theme = Theme.from_json(query["murdoku_theme"])
    scene = public_observation(Scratchpad(case, theme))["scene"]
    by_label = {c["cell"]: c for c in scene["cells"]}
    out, total = [], 0
    for prop in scene["props"]:
        for group in connected_components(prop["cells"], by_label):
            rows = {c["row"] for c in group}
            cols = {c["col"] for c in group}
            merge = len(group) == len(rows) * len(cols) and prop["art"] in MERGE_ART
            if merge:
                total += 1
                if len(group) > 1:
                    out.append([c["cell"] for c in sorted(group, key=lambda c: (c["row"], c["col"]))])
            else:
                total += len(group)
    return out, total


# ----------------------------------------------------------------------------- perturbations

def perturb(G, gt, kind, W, H, query, rng):
    g = copy.deepcopy(gt)
    if kind == "swap_two_area_numbers":
        rows = [r.split() for r in g["areas"]]
        g["areas"] = [" ".join("2" if x == "1" else "1" if x == "2" else x for x in r) for r in rows]
    elif kind == "areas_shifted_one_column":
        g["areas"] = [" ".join([r.split()[0]] + r.split()[:-1]) for r in g["areas"]]
    elif kind == "drop_one_door":
        g["doors"] = g["doors"][1:]
    elif kind == "drop_all_doors":
        g["doors"] = []
    elif kind == "one_object_cell_moved":
        name = rng.choice(sorted(g["objects"]))
        cells = g["objects"][name]["cells"]
        used = {c for o in g["objects"].values() for c in o["cells"]}
        free = [G.cell_name(k, W) for k in range(W * H) if G.cell_name(k, W) not in used]
        cells[rng.randrange(len(cells))] = rng.choice(free)
    elif kind == "two_object_names_swapped":
        a, b = rng.sample(sorted(g["objects"]), 2)
        g["objects"][a]["cells"], g["objects"][b]["cells"] = g["objects"][b]["cells"], g["objects"][a]["cells"]
    elif kind == "multi_cell_sprites_read_as_one_cell":
        comps, _ = merged_sprites(query)
        drop = {label for comp in comps for label in comp[1:]}  # keep the top-left square only
        for o in g["objects"].values():
            o["cells"] = [c for c in o["cells"] if c not in drop]
    elif kind == "one_legend_name_paraphrased":
        multi = sorted(nm for nm in g["objects"] if " " in nm) or sorted(g["objects"])
        nm = multi[0]
        g["objects"][nm.split()[-1] + "s" if " " not in nm else nm.split()[-1]] = g["objects"].pop(nm)
    elif kind == "ground_shading_ignored":
        first = next(iter(g["ground"]))
        g["ground"] = {first: {"standable": g["ground"][first]["standable"], "cells": "*"}}
    elif kind == "one_blocked_mark_missed":
        if g["blocked"]:
            g["blocked"] = g["blocked"][1:]
    elif kind == "fenced_with_thinking":
        return "<think>Let me look at the board...</think>\nHere it is:\n```json\n" + json.dumps(g, indent=2) + "\n```"
    return json.dumps(g)


def _all(rows, key, value=True):
    return all(r[key] == value for r in rows)


def _none(rows, key):
    return not any(r[key] for r in rows)


# Pre-registered reactions, stated per case so they hold on any subset of the validation cases. Rates of
# P* under the errors are reported, not asserted: they depend on the clues.
EXPECTATIONS = OrderedDict([
    ("fenced_with_thinking", ("parsed through <think> and ``` fences: board exact and solvable everywhere",
                              lambda rs: _all(rs, "board_exact") and _all(rs, "solvable"))),
    ("swap_two_area_numbers", ("never exact; the partition and walls stay perfect",
                               lambda rs: _none(rs, "board_exact") and _all(rs, "area_acc_perm", 1.0)
                               and _all(rs, "wall_f1", 1.0))),
    ("areas_shifted_one_column", ("never exact; walls are wrong", lambda rs: _none(rs, "board_exact")
                                  and all(r["wall_f1"] < 1.0 for r in rs))),
    ("drop_one_door", ("never exact; only the door layer drops", lambda rs: _none(rs, "board_exact")
                       and all(r["door_f1"] < 1.0 for r in rs) and _all(rs, "object_f1", 1.0)
                       and _all(rs, "area_acc", 1.0))),
    ("drop_all_doors", ("never exact; door F1 is 0", lambda rs: _none(rs, "board_exact")
                        and _all(rs, "door_f1", 0.0))),
    ("one_object_cell_moved", ("never exact; object F1 below 1", lambda rs: _none(rs, "board_exact")
                               and all(r["object_f1"] < 1.0 for r in rs))),
    ("two_object_names_swapped", ("never exact", lambda rs: _none(rs, "board_exact"))),
    ("multi_cell_sprites_read_as_one_cell", ("not exact exactly where a sprite spans 2+ squares",
                                             lambda rs: all(r["board_exact"] == (r["multi_cell_sprites"] == 0)
                                                            for r in rs))),
    ("one_legend_name_paraphrased", ("never exact; the paraphrase is an unknown name",
                                     lambda rs: _none(rs, "board_exact") and all(r["unknown_names"] for r in rs))),
    ("ground_shading_ignored", ("exact exactly on all-floor boards", lambda rs: all(
        r["board_exact"] == r["ground_trivial"] for r in rs))),
    ("one_blocked_mark_missed", ("never exact; still solvable (legends carry standability)",
                                 lambda rs: _none(rs, "board_exact") and _all(rs, "solvable")
                                 and _none(rs, "blocked_self_consistent"))),
])


# ----------------------------------------------------------------------------- run

def run(args):
    from lab_commit import assert_lab_commit

    lab = assert_lab_commit("perception_probe_selftest")
    import image_tokens
    import probe_grading as G
    from murdoku_lab.core.board import Scene

    text, vision = read_rows(args.queries, args.split)
    cases = sorted(set(text) & set(vision))
    unpaired = sorted(set(text) ^ set(vision))
    if args.expect is not None and len(cases) != args.expect:
        raise InputError(f"{len(cases)} paired cases in {args.queries} (split {args.split!r}), expected {args.expect}")
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
        missing = [c for c in wanted if c not in cases]
        if missing:
            raise InputError(f"cases without both rows in {args.queries}: {missing}")
        cases = wanted
    if not cases:
        raise InputError(f"no paired text and screenshot rows in {args.queries}")

    started = time.monotonic()
    checks, failures, per_case = Counter(), [], OrderedDict()
    for case in cases:
        qt, qv = text[case], vision[case]
        if qt["murdoku_case"] != qv["murdoku_case"]:
            failures.append({"case": case, "error": "murdoku_case differs between the views"})
            continue
        s = qt["murdoku_case"]["scene"]
        W, H = s["W"], s["H"]
        gt = G.truth(qt)
        if G.truth(qv) != gt:
            failures.append({"case": case, "error": "truth differs between the views (theme names)"})
            continue
        gt_json = json.dumps(gt)
        L = G.layers(json.loads(gt_json), W, H)
        scene = Scene.from_json(s)
        theme = qt["murdoku_theme"]
        result = OrderedDict()
        result["area"] = [a - 1 for a in L["area"]] == list(s["area_of"])
        result["obj"] = L["obj"] == [G.norm_name(G.theme_obj(theme, o)) if o else None for o in s["obj_of"]]
        terrain = s["terrain_of"] or ["floor"] * (W * H)
        result["ground"] = L["ground"] == [G.norm_name(G.theme_obj(theme, t)) for t in terrain]
        result["blocked"] = L["blocked"] == set(scene.info.blocked)
        result["doors"] = L["doors"] == {frozenset(d) for d in s["doors"]}
        result["no_format_problem"] = not L["problems"]
        rebuilt = G.rebuild(json.loads(gt_json), qv)
        result["rebuild_identical"] = bool(G.scene_equal(rebuilt.case, qv))
        g = G.grade(json.loads(gt_json), qv)
        result["grade_perfect"] = bool(g.get("board_exact") and g["area_acc"] == 1 and g["object_f1"] == 1
                                       and g["door_f1"] == 1)
        sv = G.solvable(json.loads(gt_json), qv, time_limit_s=args.time_limit)
        result["solvable"] = bool(sv["solvable"])
        for key, ok in result.items():
            checks[key] += bool(ok)
        if not all(result.values()):
            failures.append({"case": case, "checks": dict(result), "rebuild_notes": rebuilt.notes,
                             "rebuild_code": rebuilt.code, "solvable": {k: sv.get(k) for k in ("reason", "code")}})
        comps, sprites = merged_sprites(qv)
        image = None
        url = next((p["image_url"]["url"] for m in qv["messages"] if isinstance(m.get("content"), list)
                    for p in m["content"] if p.get("type") == "image_url"), None)
        if url and args.asset_root and not url.startswith("data:"):
            path = Path(args.asset_root) / url
            if path.is_file():
                w, h = image_tokens.png_size(path.read_bytes())
                image = {"px": f"{w}x{h}", "formula_tokens": image_tokens.formula_tokens(w, h)}
        per_case[case] = OrderedDict([
            ("size", f"{W}x{H}"), ("band", qt["murdoku_case"].get("target_band")),
            ("areas", len(set(s["area_of"]))), ("object_kinds", len(s["props"])),
            ("object_cells", sum(len(p["cells"]) for p in s["props"])), ("sprites", sprites),
            ("multi_cell_sprites", len(comps)), ("blocked", len(gt["blocked"])), ("doors", len(gt["doors"])),
            ("ground_kinds", len(gt["ground"])), ("image", image), ("gt_json_chars", len(gt_json)),
            ("rebuild_notes", rebuilt.notes),
        ])

    rng = random.Random(0)
    perturbations, expectations = OrderedDict(), OrderedDict()
    for kind in KINDS:
        rows, reasons = [], Counter()
        for case in cases:
            q = vision[case]
            W, H = q["murdoku_case"]["scene"]["W"], q["murdoku_case"]["scene"]["H"]
            obj, _ = G.parse_response(perturb(G, G.truth(q), kind, W, H, q, rng))
            g = G.grade(obj, q)
            sv = G.solvable(obj, q, time_limit_s=args.time_limit)
            if not sv["solvable"]:
                reasons[str(sv.get("code"))] += 1
            rows.append({**{k: g.get(k, 0) for k in SCORES}, "board_exact": bool(g.get("board_exact")),
                         "blocked_self_consistent": bool(g.get("blocked_self_consistent")),
                         "ground_trivial": bool(g.get("ground_trivial")), "ground_acc": g.get("ground_acc"),
                         "unknown_names": g.get("object_unknown_names") or [], "solvable": bool(sv["solvable"]),
                         "multi_cell_sprites": per_case.get(case, {}).get("multi_cell_sprites", 0)})
        summary = OrderedDict((k, round(statistics.mean(r[k] for r in rows), 4)) for k in SCORES)
        for key in ("board_exact", "blocked_self_consistent", "solvable"):
            summary[key] = round(statistics.mean(r[key] for r in rows), 4)
        nontrivial = [r["ground_acc"] for r in rows if not r["ground_trivial"]]
        summary["ground_acc_nontrivial"] = round(statistics.mean(nontrivial), 4) if nontrivial else None
        summary["unsolvable_codes"] = reasons.most_common()
        perturbations[kind] = summary
        text_, test = EXPECTATIONS[kind]
        expectations[kind] = {"expected": text_, "ok": bool(test(rows))}

    n = len(cases)
    base_ok = not failures and all(checks[k] == n for k in CHECKS)
    reactions_ok = all(e["ok"] for e in expectations.values())
    report = OrderedDict([
        ("schema", SCHEMA), ("ok", base_ok and reactions_ok), ("lab", lab),
        ("rebuild_version", G.REBUILD_VERSION), ("rebuild_sha256", G.source_sha256()),
        ("queries", str(Path(args.queries).resolve())), ("split", args.split), ("cases", n),
        ("unpaired", unpaired), ("checks", OrderedDict((k, checks[k]) for k in CHECKS)),
        ("failures", failures), ("expectations", expectations), ("perturbations", perturbations),
        ("per_case", per_case), ("seconds", round(time.monotonic() - started, 1)),
    ])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "selftest_report.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"lab {lab['commit'][:12]} ({lab['source']}), {G.REBUILD_VERSION}, {n} cases, {report['seconds']}s")
    print("checks: " + ", ".join(f"{k} {checks[k]}/{n}" for k in CHECKS))
    for kind, entry in expectations.items():
        print(f"  {'ok  ' if entry['ok'] else 'FAIL'} {kind}: {entry['expected']} "
              f"(board_exact {perturbations[kind]['board_exact']}, P* {perturbations[kind]['solvable']})")
    for failure in failures[:10]:
        print("failure: " + json.dumps(failure)[:400], file=sys.stderr)
    print(f"wrote {path}")
    print("SELFTEST PASSED" if report["ok"] else "SELFTEST FAILED")
    return 0 if report["ok"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queries", help="query JSONL holding the text and screenshot rows (data/hf/query_rollouts.jsonl)")
    parser.add_argument("--out", required=True, help="directory for selftest_report.json")
    parser.add_argument("--asset-root", help="directory with images/ (image sizes in the report only)")
    parser.add_argument("--split", default="validation", help="'' keeps every split")
    parser.add_argument("--expect", type=int, help="required number of paired cases in the file (106 for validation)")
    parser.add_argument("--cases", help="comma-separated case ids (default: every paired case)")
    parser.add_argument("--time-limit", type=float, default=20.0, help="CP-SAT seconds per solve")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
