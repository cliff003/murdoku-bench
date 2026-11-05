"""Perception probe: ground truth, prompts, response parsing, grading and the board rebuild.

The core (truth, prompts,
parsing, per-layer grading) is standard library only (Python 3.9+). The functions that need the
Murdoku Lab package (scene_block, rebuild, scene_equal, solvable, truth_full) import it lazily,
so vision_report.py and the stdlib tests can import this module without the lab.

The probe asks a model to transcribe the board picture into a fixed JSON object that holds
exactly the information the vision view puts ONLY in the image (the vision text part already
gives the title, board size, people, area names, clues and rules):

  areas    H strings of W area numbers (the number printed on each room plaque)
  objects  {legend name: {"standable": bool, "cells": [...]}}      (OBJECT KEY + sprites)
  ground   {legend name: {"standable": bool, "cells": [...] | "*"}} (GROUND KEY + shading)
  blocked  [cells with the crossed-circle mark]
  doors    [[cell, cell], ...]                                     (dashed wall openings)

The VF group (murdoku.perception-full/1) reads the whole-case image instead and adds
area_names, people and clues, which that image carries and its text part does not.

Cells are named like the environment: column letter a.. + 1-based row from the top ("c4").

rebuild() is shared by P* (grade-probe), VX and VX-T (vision_prep.py vx); its version is
REBUILD_VERSION and source_sha256() hashes this file. Changes from the prototype rebuild
(kit-rebuild/1), pre-registered before the first probe run:
  1. an unknown object name becomes pid = norm_name(name) (no "unk:" prefix), so the compact
     legend shows the model's own word; a pid that equals a true pid, a theme object key, a
     terrain id or another rebuilt pid is refused (code name_collision), because Theme.obj would
     otherwise print the true theme name for a word the model wrote;
  2. missing ground is filled with floor (with a note) instead of failing;
  3. allow_disconnected_areas is not set, so a disconnected area fails (code area_disconnected).
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
from collections import Counter, namedtuple
from pathlib import Path

PROBE_SCHEMA = "murdoku.perception/1"
FULL_SCHEMA = "murdoku.perception-full/1"
REBUILD_VERSION = "kit-rebuild/2"  # prototype solvable.rebuild = kit-rebuild/1


# ----------------------------------------------------------------------------- cells
def cell_name(k: int, W: int) -> str:
    r, c = divmod(k, W)
    return f"{chr(ord('a') + c)}{r + 1}"


def parse_cell(s, W: int, H: int):
    if not isinstance(s, str):
        return None
    m = re.fullmatch(r"\s*([A-Za-z])\s*(\d{1,2})\s*", s)
    if not m:
        return None
    c = ord(m.group(1).lower()) - ord("a")
    r = int(m.group(2)) - 1
    if not (0 <= c < W and 0 <= r < H):
        return None
    return r * W + c


def norm_name(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def theme_obj(theme: dict, sym):
    """Same fallback as murdoku_lab.core.theme.Theme.obj (theme.py:99-100)."""
    return "" if sym is None else theme.get("objects", {}).get(sym, sym)


TERRAIN_STANDABLE = {  # murdoku_lab/core/board.py:89-99
    "floor": True, "fairway": True, "rough": True, "sand": True,
    "water": False, "tile": True, "rug": True,
}


def _size(query):
    s = query["murdoku_case"]["scene"]
    return s["W"], s["H"]


# ----------------------------------------------------------------------------- ground truth
def truth(query: dict) -> dict:
    """The exact transcription a perfect reader of the image would write."""
    case, theme = query["murdoku_case"], query["murdoku_theme"]
    s = case["scene"]
    W, H = s["W"], s["H"]
    n = W * H
    areas = [" ".join(str(s["area_of"][r * W + c] + 1) for c in range(W)) for r in range(H)]
    objects = {}
    for p in sorted(s["props"], key=lambda p: min(p["cells"])):
        name = theme_obj(theme, p["pid"])
        if name in objects:
            raise ValueError(f"{case['id']}: two props share the legend name {name!r}")
        objects[name] = {
            "standable": bool(p["standable"]),
            "cells": [cell_name(k, W) for k in sorted(p["cells"])],
        }
    terr = s["terrain_of"] or ["floor"] * n
    counts = Counter(terr)
    default = counts.most_common(1)[0][0]
    ground = {}
    for t in sorted(counts, key=lambda t: (t != default, t)):
        name = theme_obj(theme, t)
        if name in ground:
            raise ValueError(f"{case['id']}: two terrains share the legend name {name!r}")
        ground[name] = {
            "standable": TERRAIN_STANDABLE[t],
            "cells": "*" if t == default else [cell_name(k, W) for k in range(n) if terr[k] == t],
        }
    prop_std = {}
    for p in s["props"]:
        for k in p["cells"]:
            prop_std[k] = bool(p["standable"])
    blocked = [cell_name(k, W) for k in range(n)
               if not prop_std.get(k, True) or not TERRAIN_STANDABLE[terr[k]]]
    doors = sorted([sorted(cell_name(k, W) for k in d) for d in s["doors"]],
                   key=lambda d: [parse_cell(x, W, H) for x in d])
    return {"areas": areas, "objects": objects, "ground": ground,
            "blocked": blocked, "doors": doors}


# ----------------------------------------------------------------------------- prompts
SYSTEM = "You transcribe puzzle boards into JSON exactly. Reply with one JSON object and nothing else."

_FORMAT = """Return ONE JSON object with exactly these keys:
- "areas": a list of {H} strings, row 1 first. Each string holds {W} area numbers separated by single spaces, column a first. {area_hint}
- "objects": one entry per object kind shown on the board, keyed by its name{obj_hint}: {{"standable": true or false, "cells": [every cell it covers]}}. A picture that spans several squares covers all of them. List cells row by row.
- "ground": one entry per ground kind, keyed by its name{ground_hint}: {{"standable": true or false, "cells": [...]}}. For the most common ground write "cells": "*", meaning every cell not listed under another ground.
- "blocked": every blocked cell (a square nobody may stand on){blocked_hint}.
- "doors": every door or window as the pair of cells it joins, e.g. ["d1","e1"].
Format example for a different 3x2 board: {{"areas": ["1 1 2", "1 2 2"], "objects": {{"lamp": {{"standable": false, "cells": ["c1"]}}, "bench": {{"standable": true, "cells": ["a2", "b2"]}}}}, "ground": {{"floor": {{"standable": true, "cells": "*"}}}}, "blocked": ["c1"], "doors": [["a1", "a2"]]}}
Do not solve the puzzle and do not explain. Output only the JSON object."""

# VF (murdoku.perception-full/1): the board keys of _FORMAT plus what only the whole-case image shows.
_FULL_FORMAT = """Return ONE JSON object with exactly these keys:
- "areas": a list of {H} strings, row 1 first. Each string holds {W} area numbers separated by single spaces, column a first. Area numbers are the two-digit numbers on the room plaques and in the area list (03 means area 3).
- "objects": one entry per object kind shown on the board, keyed by its name exactly as written in the OBJECT KEY: {{"standable": true or false, "cells": [every cell it covers]}}. A picture that spans several squares covers all of them. List cells row by row.
- "ground": one entry per ground kind, keyed by its name exactly as written in the TERRAIN KEY: {{"standable": true or false, "cells": [...]}}. For the most common ground write "cells": "*", meaning every cell not listed under another ground.
- "blocked": every blocked cell (a square nobody may stand on): it carries a small crossed-circle mark.
- "doors": every door or window as the pair of cells it joins, e.g. ["d1","e1"].
- "area_names": every area number with its name as written in the area list, e.g. {{"1": "name of area 1", "2": "name of area 2"}}.
- "people": everyone shown under THE PEOPLE, in order: [{{"id": "A", "name": "the full name", "victim": true or false}}, ...].
- "clues": every witness statement keyed by its printed number, with its text copied exactly; join wrapped lines with single spaces, e.g. {{"01": "...", "02": "..."}}.
Format example for a different 3x2 board: {{"areas": ["1 1 2", "1 2 2"], "objects": {{"lamp": {{"standable": false, "cells": ["c1"]}}, "bench": {{"standable": true, "cells": ["a2", "b2"]}}}}, "ground": {{"floor": {{"standable": true, "cells": "*"}}}}, "blocked": ["c1"], "doors": [["a1", "a2"]], "area_names": {{"1": "Study", "2": "Porch"}}, "people": [{{"id": "A", "name": "Ann Lee", "victim": false}}, {{"id": "B", "name": "Bo Ray", "victim": true}}], "clues": {{"01": "Ann Lee was beside the lamp."}}}}
Do not solve the puzzle and do not explain. Output only the JSON object."""


def _coords(W, H):
    last = chr(ord("a") + W - 1)
    return (f"Columns are lettered a-{last} from left to right and rows are numbered 1-{H} from "
            f"top to bottom. A cell is named by column letter + row number, e.g. \"c4\".")


def _area_names(query):
    """The vision row's AREA NAMES block: one line per area of the scene (queries.py:41-42)."""
    n_areas = max(query["murdoku_case"]["scene"]["area_of"]) + 1
    areas = query["murdoku_theme"]["areas"]
    return "\n".join(f"{i + 1}: {areas[i] if i < len(areas) else f'Area {i + 1}'}"
                     for i in range(n_areas))


def vision_text(query: dict) -> str:
    """Probe text for the image groups (V, V2, S) and, unchanged, for the no-image group N."""
    W, H = _size(query)
    return "\n".join([
        f"The image shows a Murdoku crime-scene board of {W} columns x {H} rows. "
        "Transcribe what the board shows; read everything from the image.",
        _coords(W, H) + " Every square also has its name printed in a corner.",
        "",
        "AREA NAMES (number: name)",
        _area_names(query),
        "",
        _FORMAT.format(
            W=W, H=H,
            area_hint="Area numbers are the two-digit numbers on the room plaques (a plaque starting 03 marks area 3).",
            obj_hint=" exactly as written in the OBJECT KEY",
            ground_hint=" exactly as written in the GROUND KEY",
            blocked_hint=": it carries a small crossed-circle mark",
        ),
    ])


def text_text(query: dict, block: str) -> str:
    """Control group T: same task and output, the board given as the text view's SCENE block."""
    W, H = _size(query)
    return "\n".join([
        f"Below is the text description of a Murdoku crime-scene board of {W} columns x {H} rows. "
        "Transcribe it into the JSON format described after it.",
        _coords(W, H),
        "",
        block,
        "",
        _FORMAT.format(
            W=W, H=H,
            area_hint="Use the area numbers: A3 is area 3.",
            obj_hint=" as written in the PROP LEGEND",
            ground_hint=" as written in the TERRAIN section",
            blocked_hint=" (a blocked prop or blocked terrain)",
        ),
    ])


def full_text(query: dict) -> str:
    """VF group: only the board size and the cell naming; names, people and clues come from the image."""
    W, H = _size(query)
    return "\n".join([
        f"The image shows a complete Murdoku case: a crime-scene board of {W} columns x {H} rows "
        "with its keys, the people and the witness statements. "
        "Transcribe what the image shows; read everything from the image.",
        _coords(W, H),
        "",
        _FULL_FORMAT.format(W=W, H=H),
    ])


def messages(text: str, image_url=None) -> list:
    """Chat messages of one probe request; the image part (when given) comes before the text."""
    content = []
    if image_url is not None:
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


# ----------------------------------------------------------------------------- parsing
_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_response(text: str):
    """Return (obj, error). Accepts a bare object or one inside ``` fences; ignores <think>."""
    if text is None:
        return None, "empty"
    t = _THINK.sub("", text)
    if "</think>" in t:  # reasoning parser off and an unterminated opening tag
        t = t.split("</think>")[-1]
    fences = re.findall(r"```(?:json)?\s*(.*?)```", t, re.S)
    candidates = fences[::-1] + [t]
    dec = json.JSONDecoder()
    for cand in candidates:
        for i in [m.start() for m in re.finditer(r"\{", cand)]:
            try:
                obj, _ = dec.raw_decode(cand[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "areas" in obj:
                return obj, None
    return None, "no JSON object with an 'areas' key"


# ----------------------------------------------------------------------------- layers
def layers(obj: dict, W: int, H: int) -> dict:
    """Turn a transcription into per-cell layers; never raises, counts problems instead."""
    n = W * H
    prob = Counter()
    area = [None] * n
    rows = obj.get("areas")
    if isinstance(rows, list):
        if len(rows) != H:
            prob["areas_wrong_row_count"] += 1
        for r, row in enumerate(rows[:H]):
            toks = re.findall(r"\d+", row) if isinstance(row, str) else (
                [str(x) for x in row] if isinstance(row, list) else [])
            if len(toks) != W:
                prob["areas_wrong_row_length"] += 1
            for c, tok in enumerate(toks[:W]):
                try:
                    area[r * W + c] = int(tok)
                except ValueError:
                    prob["areas_bad_token"] += 1
    else:
        prob["areas_missing"] += 1

    obj_of = [None] * n
    obj_std = {}
    objs = obj.get("objects")
    if isinstance(objs, dict):
        for name, spec in objs.items():
            nm = norm_name(name)
            cells = spec.get("cells") if isinstance(spec, dict) else spec
            if isinstance(spec, dict) and isinstance(spec.get("standable"), bool):
                obj_std[nm] = spec["standable"]
            for x in cells if isinstance(cells, list) else []:
                k = parse_cell(x, W, H)
                if k is None:
                    prob["objects_bad_cell"] += 1
                elif obj_of[k] is not None and obj_of[k] != nm:
                    prob["objects_double_booked"] += 1
                else:
                    obj_of[k] = nm
    else:
        prob["objects_missing"] += 1

    ground = [None] * n
    ground_std = {}
    star = []
    gr = obj.get("ground")
    if isinstance(gr, dict):
        for name, spec in gr.items():
            nm = norm_name(name)
            if not isinstance(spec, dict):
                prob["ground_bad_entry"] += 1
                continue
            if isinstance(spec.get("standable"), bool):
                ground_std[nm] = spec["standable"]
            cells = spec.get("cells")
            if cells == "*":
                star.append(nm)
                continue
            for x in cells if isinstance(cells, list) else []:
                k = parse_cell(x, W, H)
                if k is None:
                    prob["ground_bad_cell"] += 1
                elif ground[k] is not None and ground[k] != nm:
                    prob["ground_double_booked"] += 1
                else:
                    ground[k] = nm
        if len(star) > 1:
            prob["ground_several_defaults"] += 1
        if star:
            ground = [g if g is not None else star[0] for g in ground]
    else:
        prob["ground_missing"] += 1

    blocked = set()
    for x in obj.get("blocked") or []:
        k = parse_cell(x, W, H)
        if k is None:
            prob["blocked_bad_cell"] += 1
        else:
            blocked.add(k)

    doors = set()
    for d in obj.get("doors") or []:
        ks = [parse_cell(x, W, H) for x in d] if isinstance(d, list) else []
        if len(ks) != 2 or None in ks:
            prob["doors_bad_pair"] += 1
            continue
        doors.add(frozenset(ks))
    return {"area": area, "obj": obj_of, "obj_std": obj_std, "ground": ground,
            "ground_std": ground_std, "blocked": blocked, "doors": doors,
            "problems": dict(prob)}


# ----------------------------------------------------------------------------- matching
def best_bijection(pairs, labels_true, labels_pred) -> int:
    """Max number of cells kept by a one-to-one relabelling (Hungarian, O(n^3))."""
    lt, lp = sorted(set(labels_true)), sorted(set(labels_pred), key=str)
    n = max(len(lt), len(lp))
    if n == 0:
        return 0
    it, ip = {x: i for i, x in enumerate(lt)}, {x: j for j, x in enumerate(lp)}
    gain = [[0] * n for _ in range(n)]
    for a, b in pairs:
        gain[it[a]][ip[b]] += 1
    big = max(max(r) for r in gain)
    cost = [[big - g for g in row] for row in gain]
    # Hungarian algorithm (e-maxx formulation), 1-indexed.
    INF = float("inf")
    u, v, p, way = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return sum(gain[p[j] - 1][j - 1] for j in range(1, n + 1) if p[j])


def _f1(pred: set, true: set):
    tp = len(pred & true)
    if not pred and not true:
        return 1.0, 1.0, 1.0
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(true) if true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def _walls(area, W, H):
    """Internal edges whose two cells lie in different areas (None counts as its own label)."""
    out = set()
    for r in range(H):
        for c in range(W):
            k = r * W + c
            if c + 1 < W and area[k] != area[k + 1]:
                out.add((k, k + 1))
            if r + 1 < H and area[k] != area[k + W]:
                out.add((k, k + W))
    return out


# ----------------------------------------------------------------------------- grading
def grade(pred_obj, query: dict) -> dict:
    """Deterministic grade of one transcription against the record's murdoku_case."""
    W, H = _size(query)
    n = W * H
    out = {"uid": query.get("prompt_uid"), "size": f"{W}x{H}", "parsed": pred_obj is not None}
    if pred_obj is None:
        return out
    gt = layers(truth(query), W, H)
    pr = layers(pred_obj, W, H)
    out["format_problems"] = pr["problems"]

    # areas: literal numbers (what the clues need) and up to relabelling (pure partition)
    ta, pa = gt["area"], pr["area"]
    out["area_acc"] = sum(ta[k] == pa[k] for k in range(n)) / n
    out["area_acc_perm"] = best_bijection([(ta[k], pa[k]) for k in range(n)], ta, pa) / n
    out["area_exact"] = ta == pa
    out["partition_exact"] = out["area_acc_perm"] == 1.0
    _, _, out["wall_f1"] = _f1(_walls(pa, W, H), _walls(ta, W, H))

    # objects: per-cell identity by legend name, including "no object"
    to, po = gt["obj"], pr["obj"]
    out["object_acc"] = sum(to[k] == po[k] for k in range(n)) / n
    tset = {(k, to[k]) for k in range(n) if to[k]}
    pset = {(k, po[k]) for k in range(n) if po[k]}
    out["object_p"], out["object_r"], out["object_f1"] = _f1(pset, tset)
    _, _, out["object_loc_f1"] = _f1({k for k, _ in pset}, {k for k, _ in tset})
    out["object_exact"] = to == po
    known = set(gt["obj_std"])
    out["object_unknown_names"] = sorted((set(pr["obj_std"]) | {x for x in po if x}) - known)
    std_hits = [pr["obj_std"].get(nm) == v for nm, v in gt["obj_std"].items() if nm in pr["obj_std"]]
    out["legend_std_acc"] = sum(std_hits) / len(std_hits) if std_hits else None

    # blocked marks
    out["blocked_p"], out["blocked_r"], out["blocked_f1"] = _f1(pr["blocked"], gt["blocked"])
    out["blocked_exact"] = pr["blocked"] == gt["blocked"]
    # do the model's own marks agree with its own legends? (the rebuild uses the legends)
    implied = set()
    for k in range(n):
        if po[k] and pr["obj_std"].get(po[k]) is False:
            implied.add(k)
        if pr["ground"][k] and pr["ground_std"].get(pr["ground"][k]) is False:
            implied.add(k)
    out["blocked_self_consistent"] = implied == pr["blocked"]

    # ground layer (all-floor boards are trivial; report separately in summaries)
    tg, pg = gt["ground"], pr["ground"]
    out["ground_trivial"] = len(set(tg)) == 1
    out["ground_acc"] = sum(tg[k] == pg[k] for k in range(n)) / n
    out["ground_exact"] = tg == pg and all(
        pr["ground_std"].get(nm) == v for nm, v in gt["ground_std"].items())

    # doors
    out["door_p"], out["door_r"], out["door_f1"] = _f1(pr["doors"], gt["doors"])
    out["door_exact"] = pr["doors"] == gt["doors"]

    # whole-board: identical to the text view's scene, layer by layer
    std_ok = all(pr["obj_std"].get(nm) == v for nm, v in gt["obj_std"].items())
    out["board_exact"] = all([out["area_exact"], out["object_exact"], std_ok,
                              out["blocked_exact"], out["ground_exact"], out["door_exact"]])
    out["cells_all_layers_acc"] = sum(
        ta[k] == pa[k] and to[k] == po[k] and tg[k] == pg[k]
        and ((k in gt["blocked"]) == (k in pr["blocked"])) for k in range(n)) / n
    return out


# ----------------------------------------------------------------------------- VF: clues, people, area names
def norm_text(s) -> str:
    """Whitespace runs collapse to one space; leading and trailing space is dropped."""
    return re.sub(r"\s+", " ", str(s)).strip()


def clue_key(key):
    """Printed clue number ("01", "1", 1, "clue-01") -> "clue-<int>"; None if it is not a number."""
    m = re.fullmatch(r"\s*(?:clue[-_ ]?)?0*(\d+)\s*", str(key), re.I)
    return f"clue-{int(m.group(1))}" if m else None


def _clue_map(clues):
    """{"clue-<n>": normalised text}; accepts a dict keyed by number or a list of {id, text} / strings."""
    out = {}
    if isinstance(clues, dict):
        items = list(clues.items())
    elif isinstance(clues, list):
        items = []
        for i, c in enumerate(clues):
            if isinstance(c, dict):
                items.append((c.get("id", c.get("number", i + 1)), c.get("text")))
            else:
                items.append((i + 1, c))
    else:
        return out
    for key, text in items:
        k = clue_key(key)
        if k is not None and isinstance(text, str) and k not in out:
            out[k] = norm_text(text)
    return out


def _area_name_map(names):
    out = {}
    if isinstance(names, dict):
        items = list(names.items())
    elif isinstance(names, list):
        items = list(enumerate(names, 1))
    else:
        return out
    for key, name in items:
        m = re.fullmatch(r"\s*0*(\d+)\s*", str(key))
        if m and isinstance(name, str):
            out.setdefault(int(m.group(1)), norm_text(name))
    return out


def _people_set(people):
    out = set()
    for p in people if isinstance(people, list) else []:
        if isinstance(p, dict) and isinstance(p.get("name"), str):
            out.add((norm_text(p.get("id", "")).upper(), norm_text(p["name"]), p.get("victim") is True))
    return out


def truth_full(query: dict) -> dict:
    """truth() plus the area names, people and clue texts exactly as the whole-case image prints them."""
    from murdoku_lab.core.instance import Case
    from murdoku_lab.core.theme import Theme
    from murdoku_lab.environment.state import Scratchpad
    from murdoku_lab.visual.projection import public_observation

    obs = public_observation(Scratchpad(Case.from_json(query["murdoku_case"]),
                                        Theme.from_json(query["murdoku_theme"])))
    out = truth(query)
    out["area_names"] = {str(a["number"]): a["name"] for a in obs["scene"]["areas"]}
    out["people"] = [{"id": p["id"], "name": p["name"], "victim": bool(p["victim"])} for p in obs["people"]]
    out["clues"] = {f"{c['number']:02d}": c["text"] for c in obs["clues"]}
    return out


def grade_full(pred_obj, query: dict, *, true_full=None, p_star=None) -> dict:
    """grade() plus the VF scores: CE (all clues exact), PE (people), AE (area names).

    true_full defaults to truth_full(query), which needs the lab; pass it to grade without one.
    p_star is the solvable() verdict of the board part; when given, p_star_s2 = P* and CE and PE and AE.
    """
    out = grade(pred_obj, query)
    if pred_obj is None:
        out.update(clue_all_exact=False, people_exact=False, area_names_exact=False,
                   clue_exact_rate=0.0, clue_nows_rate=0.0, clue_char_similarity=0.0,
                   p_star_s2=False if p_star is not None else None)
        return out
    tf = truth_full(query) if true_full is None else true_full
    tc, pc = _clue_map(tf["clues"]), _clue_map(pred_obj.get("clues"))
    exact = [pc.get(k) == v for k, v in tc.items()]
    nows = [k in pc and re.sub(r"\s+", "", pc[k]) == re.sub(r"\s+", "", v) for k, v in tc.items()]
    sim = [difflib.SequenceMatcher(None, pc.get(k, ""), v, autojunk=False).ratio() for k, v in tc.items()]
    n = len(tc) or 1
    out["clue_all_exact"] = tc == pc
    out["clue_exact_rate"] = sum(exact) / n
    out["clue_nows_rate"] = sum(nows) / n
    out["clue_char_similarity"] = sum(sim) / n
    out["clue_extra"] = sorted(set(pc) - set(tc))
    out["people_exact"] = _people_set(pred_obj.get("people")) == _people_set(tf["people"])
    out["area_names_exact"] = _area_name_map(pred_obj.get("area_names")) == _area_name_map(tf["area_names"])
    out["p_star_s2"] = (None if p_star is None else bool(
        p_star and out["clue_all_exact"] and out["people_exact"] and out["area_names_exact"]))
    return out


# ----------------------------------------------------------------------------- lab: compact block, rebuild, solver
def _lab_case_theme(query):
    from murdoku_lab.core.instance import Case
    from murdoku_lab.core.theme import Theme

    return Case.from_json(query["murdoku_case"]), Theme.from_json(query["murdoku_theme"])


def scene_block(query: dict, case=None) -> str:
    """The text view's COMPACT SCENE block (render_scene_compact) for the record's case.

    With case (a murdoku_lab Case, e.g. RebuildResult.case) it renders that case with the
    record's theme instead: the VX block of a transcription.
    """
    from murdoku_lab.core.render import render_scene_compact

    true_case, theme = _lab_case_theme(query)
    return render_scene_compact(true_case if case is None else case, theme)


RebuildResult = namedtuple("RebuildResult", "case notes reason code")


def _connected_areas(area_of, W, H):
    """True when every area label forms one 4-connected patch."""
    seen = {}
    for k, a in enumerate(area_of):
        seen.setdefault(a, []).append(k)
    for cells in seen.values():
        todo, stack = set(cells[1:]), [cells[0]]
        while stack:
            u = stack.pop()
            r, c = divmod(u, W)
            for v in (u - W if r else -1, u + W if r + 1 < H else -1, u - 1 if c else -1, u + 1 if c + 1 < W else -1):
                if v in todo:
                    todo.discard(v)
                    stack.append(v)
        if todo:
            return False
    return True


def rebuild(pred_obj, query: dict) -> RebuildResult:
    """Rebuild a Case on the transcribed scene with the record's true cast, clues and solution."""
    from murdoku_lab.core.board import TERRAINS
    from murdoku_lab.core.instance import Case

    if pred_obj is None:
        return RebuildResult(None, [], "unparsed", "unparsed")
    case_j, theme = query["murdoku_case"], query["murdoku_theme"]
    s = case_j["scene"]
    W, H = s["W"], s["H"]
    n = W * H
    L = layers(pred_obj, W, H)
    notes = []
    if any(a is None for a in L["area"]):
        return RebuildResult(None, notes, "area grid incomplete", "area_grid_incomplete")
    ids = sorted(set(L["area"]))
    if ids != list(range(1, len(ids) + 1)):
        return RebuildResult(None, notes, f"area numbers not 1..m: {ids}", "area_ids_not_1_m")
    area_of = [a - 1 for a in L["area"]]
    if not _connected_areas(area_of, W, H):
        return RebuildResult(None, notes, "an area is not 4-connected", "area_disconnected")

    by_name = {norm_name(theme_obj(theme, p["pid"])): p for p in s["props"]}
    reserved = ({p["pid"] for p in s["props"]} | set(theme.get("objects", {}))
                | set(TERRAINS) | set(TERRAIN_STANDABLE))
    cells_of = {}
    for k, nm in enumerate(L["obj"]):
        if nm:
            cells_of.setdefault(nm, []).append(k)
    props, pids = [], set()
    for nm, ks in sorted(cells_of.items()):
        true = by_name.get(nm)
        if nm in L["obj_std"]:
            std = L["obj_std"][nm]
        else:
            std = not all(k in L["blocked"] for k in ks)
            notes.append(f"standability of {nm!r} inferred from marks")
        if true is None:
            pid = norm_name(nm)
            notes.append(f"unknown object {nm!r}")
            if pid in reserved or pid in pids:
                return RebuildResult(None, notes, f"object name {nm!r} collides with pid {pid!r}",
                                     "name_collision")
        else:
            pid = true["pid"]
        pids.add(pid)
        props.append({"pid": pid, "standable": std, "cells": sorted(ks),
                      "landmark": bool(true and true.get("landmark"))})
    obj_of = [None] * n
    for p in props:
        for k in p["cells"]:
            obj_of[k] = p["pid"]

    terr_ids = set(s["terrain_of"]) | set(TERRAINS)
    t_by_name = {}
    for t in sorted(terr_ids, key=lambda t: (t not in s["terrain_of"], t)):
        t_by_name.setdefault(norm_name(theme_obj(theme, t)), t)
    terrain_of = []
    missing = 0
    for g in L["ground"]:
        if g is None:
            missing += 1
            terrain_of.append("floor")
            continue
        t = t_by_name.get(g)
        if t is None:
            std = L["ground_std"].get(g, True)
            t = "floor" if std else "water"
            notes.append(f"unknown ground {g!r} -> {t}")
        terrain_of.append(t)
    if missing:
        notes.append(f"ground missing -> floor ({missing} cells)")

    doors = []
    for d in L["doors"]:
        u, v = sorted(d)
        if v - u in (1, W) and (v - u != 1 or u // W == v // W):
            doors.append([u, v])
        else:
            notes.append("dropped non-adjacent door")
    new = copy.deepcopy(case_j)
    new["scene"] = {"W": W, "H": H, "area_of": area_of, "obj_of": obj_of, "props": props,
                    "terrain_of": terrain_of, "doors": sorted(doors)}
    try:
        return RebuildResult(Case.from_json(new), notes, None, None)
    except Exception as e:  # invalid scene or clue/scene mismatch
        code = "area_disconnected" if "not 4-connected" in str(e) else "invalid_scene"
        return RebuildResult(None, notes, f"invalid scene: {type(e).__name__}: {e}", code)


def scene_equal(case, query: dict) -> bool:
    """Is the rebuilt case's scene the record's true scene (Scene JSON, so pid order is canonical)?"""
    from murdoku_lab.core.board import Scene

    return case is not None and case.scene.to_json() == Scene.from_json(query["murdoku_case"]["scene"]).to_json()


def solvable(pred_obj, query: dict, time_limit_s: float = 20.0) -> dict:
    """P*: on the transcribed scene, do the TRUE clues still prove the recorded solution and verdict?"""
    from murdoku_lab.solver.exact import unique_solution

    res = rebuild(pred_obj, query)
    if res.case is None:
        return {"solvable": False, "reason": res.reason, "code": res.code, "notes": res.notes}
    case, notes = res.case, res.notes
    truth_pl = {x: int(k) for x, k in query["murdoku_case"]["solution"].items()}
    try:
        legal = case.satisfies(truth_pl)
        sol = unique_solution(case, time_limit_s=time_limit_s)
    except Exception as e:
        return {"solvable": False, "reason": f"solver error: {e}", "code": "solver_error", "notes": notes}
    same = sol is not None and {x: int(k) for x, k in sol.items()} == truth_pl
    verdict = case.answer_key if same else None
    want = query["murdoku_case"]["answer_key"]
    ok = same and (verdict == want or str(verdict) == str(want))
    if ok:
        reason = code = None
    elif not legal:
        reason, code = "truth violates a clue on this scene", "truth_violates_clue"
    elif sol is None:
        reason, code = "no unique solution", "no_unique_solution"
    elif not same:
        reason, code = "different unique solution", "different_solution"
    else:
        reason, code = "different verdict", "different_verdict"
    return {"solvable": ok, "truth_legal": legal, "unique": sol is not None,
            "reason": reason, "code": code, "notes": notes}


def source_sha256() -> str:
    """sha256 of this file: the rebuild and grading version recorded next to REBUILD_VERSION."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
