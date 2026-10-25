#!/usr/bin/env python3
"""Per-episode behaviour features of the validation runs, and their per-run aggregates.

Reads the counted episode records (bench/summarize.py's merge: the latest valid attempt of each puzzle)
and writes:
  results/text/behavior_episodes.csv  one row per counted episode: outcome, cost, tool calls by function,
                                      murdoku actions, tool errors, Python timeouts, and code patterns in
                                      the model's Python (OR-Tools / CP-SAT written or executed, other
                                      solver libraries, brute force with itertools.permutations or
                                      itertools.product, recursion)
  results/text/behavior_runs.csv      one row per run: the same features aggregated (counts of episodes
                                      with a pattern, means and medians, submission precision, ...)

Code patterns are detected with regular expressions on the code the model sent (run_python code and
files written with the workspace tool). A CP-SAT program counts as executed when run_python ran inline
code that builds one, or ran a file the episode had written with one. A Python timeout is a run_python
result that mentions TimeoutError or "timed out".

Usage:
    python analysis/behavior.py [--runs-dir runs] [--queries data/validation.text.jsonl]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import sys
from collections import Counter, OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402
from common import DEFAULT_RUNS, DEFAULT_VALIDATION, RESULTS, counted_records, load_queries  # noqa: E402

KNOWN_ARG_KEYS = {"action", "path", "content", "old_text", "new_text", "new_content", "timeout", "title",
                  "code", "placements", "murderer", "answer", "person", "cell"}
CODE_KEYS = ("code", "content", "new_text", "new_content")
CANON_FUNCS = ("murdoku", "run_python", "workspace", "memory")

RE_ORTOOLS_IMPORT = re.compile(r"\b(?:from|import)\s+ortools\b")
RE_CPSAT = re.compile(r"\bcp_model\b|\bCpModel\b|\bCpSolver\b")
RE_ORTOOLS_OTHER = re.compile(r"\bpywraplp\b|\blinear_solver\b|\bpywrapcp\b")
RE_Z3 = re.compile(r"\b(?:from|import)\s+z3\b")
RE_OTHER_SOLVER = re.compile(r"\b(?:from|import)\s+(?:z3|constraint|pulp|pysat|pycosat)\b")
RE_DEF = re.compile(r"^([ \t]*)def\s+(\w+)\s*\(", re.M)
RE_IT_IMPORT = re.compile(r"^\s*import\s+itertools(?:\s+as\s+(\w+))?", re.M)
RE_IT_FROM = re.compile(r"^\s*from\s+itertools\s+import\s+([^\n]+)", re.M)
RE_TIMEOUT = re.compile(r"TimeoutError|timed out", re.I)
RE_PLACED = re.compile(r"([A-Z][A-Za-z'\-]*) placed at ([A-Za-z]+[0-9]+)")


def cell_patterns(cell):
    """Regexes for algebraic cell 'e3' written as e3 / e 3 / 3 e / (3, 'e') / ('e', 3)."""
    m = re.fullmatch(r"([a-z]+)([0-9]+)", cell)
    if not m:
        return []
    col, row = re.escape(m.group(1)), m.group(2)
    return [rf"(?<![A-Za-z0-9]){col}\s?{row}(?![0-9])",
            rf"(?<![0-9]){row}\s*[, ]\s*['\"]?{col}['\"]?(?![A-Za-z0-9])",
            rf"['\"]{col}['\"]\s*,\s*{row}(?![0-9])"]


def pair_in_text(person, cell, text):
    """True if the person (full name or initial) is followed within 15 chars on the same line by the cell."""
    names = {re.escape(person)}
    if person:
        names.add(re.escape(person[0]))
    for name in names:
        for cp in cell_patterns(cell):
            if re.search(rf"(?<![A-Za-z]){name}(?![a-z])[^\n]{{0,15}}?{cp}", text, re.I if len(name) > 1 else 0):
                return True
    return False


def norm_path(p):
    return Path(str(p).strip().strip("'\"")).name if p else ""


def brute_force(code: str) -> set:
    """Return {'permutations','product'} subset used from itertools in this code."""
    found = set()
    aliases = set()
    for m in RE_IT_IMPORT.finditer(code):
        aliases.add(m.group(1) or "itertools")
    if "itertools." in code:
        aliases.add("itertools")
    for alias in aliases:
        for fn in ("permutations", "product"):
            if re.search(rf"\b{re.escape(alias)}\s*\.\s*{fn}\s*\(", code):
                found.add(fn)
    for m in RE_IT_FROM.finditer(code):
        names = m.group(1).replace("(", " ").replace(")", " ")
        for part in names.split(","):
            bits = part.split()
            if not bits:
                continue
            fn = bits[0]
            alias = bits[2] if len(bits) >= 3 and bits[1] == "as" else fn
            if fn in ("permutations", "product") and re.search(rf"\b{re.escape(alias)}\s*\(", code):
                found.add(fn)
    return found


def recursive_search(code: str) -> bool:
    """True if some function defined in the code calls itself inside its own body."""
    for m in RE_DEF.finditer(code):
        indent, name = len(m.group(1).expandtabs()), m.group(2)
        body = []
        for line in code[m.end():].split("\n")[1:]:
            stripped = line.strip()
            if stripped and len(line) - len(line.lstrip()) <= indent and not stripped.startswith("#"):
                break
            body.append(line)
        if re.search(rf"\b{re.escape(name)}\s*\(", "\n".join(body)):
            return True
    return False


def parse_args(raw):
    """Return (args_dict_or_None, code_text, malformed)."""
    if isinstance(raw, dict):
        args = raw
    else:
        try:
            args = json.loads(raw or "{}")
        except Exception:
            args = None
    if isinstance(args, dict) and set(args) <= KNOWN_ARG_KEYS:
        code = "\n".join(str(args[k]) for k in CODE_KEYS if isinstance(args.get(k), str))
        return args, code, False
    text = raw if isinstance(raw, str) else json.dumps(raw)
    text = text.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
    return (args if isinstance(args, dict) else None), text, True


def norm_action(args):
    if not isinstance(args, dict):
        return ""
    return str(args.get("action", "")).strip().strip("'\"").rstrip(">").lower()


def episode_features(record, result):
    events = record.get("events") or []
    f = Counter()
    murdoku_actions = Counter()
    files_cpsat, files_ortools = set(), set()
    flags = {k: False for k in ("ortools_written", "cpsat_written", "ortools_other_written", "z3_written",
                                "brute_written", "perm_written", "product_written",
                                "cpsat_executed", "cpsat_exec_before_submit", "cpsat_exec_ok",
                                "ortools_import_error", "submit_in_python_output",
                                "other_solver_lib_written", "recursion_written", "other_solver_import_error",
                                "py_output_solution_marker")}
    first_python_turn = None
    first_cpsat_exec_turn = None
    submit_turn = result.get("submit_turn")
    malformed_calls = 0
    # locate the accepted submission (murdoku observation with done and score); submit_turn == its turn + 1
    submit_idx, submit_cells = None, []
    for i, e in enumerate(events):
        obs_ = e.get("observations") or []
        for j, tc in enumerate(e.get("tool_calls") or []):
            o = obs_[j] if j < len(obs_) else None
            if (tc.get("function") or {}).get("name") == "murdoku" and isinstance(o, dict) and o.get("done") \
                    and "score" in o:
                submit_idx = i
                submit_cells = RE_PLACED.findall(" ".join(map(str, o.get("observations") or [])))
    py_outputs_before_submit = []
    for ei, e in enumerate(events):
        before_submit = submit_idx is None or ei < submit_idx
        turn = e.get("turn")
        calls = e.get("tool_calls") or []
        obs = e.get("observations")
        if obs is None:
            obs = [e.get("observation")]
        if not calls:
            f["no_call_turns"] += 1
            o = obs[0] if obs else None
            if isinstance(o, dict) and "error" in o:
                f["err_no_call"] += 1
        if e.get("finish_reason") == "length":
            f["length_finish_turns"] += 1
        for i, tc in enumerate(calls):
            fn = (tc.get("function") or {})
            name = fn.get("name") or ""
            bucket = name if name in CANON_FUNCS else "other"
            f[f"calls_{bucket}"] += 1
            f["calls_total"] += 1
            args, code, malformed = parse_args(fn.get("arguments"))
            malformed_calls += malformed
            o = obs[i] if i < len(obs) else None
            o_err = isinstance(o, dict) and "error" in o
            if o_err:
                f[f"err_{bucket}"] += 1
            if before_submit and bucket != "murdoku":
                f["nonmurdoku_calls_before_submit"] += 1
            if before_submit and bucket == "run_python":
                f["py_calls_before_submit"] += 1
                if isinstance(o, dict) and not o_err:
                    f["py_ok_before_submit"] += 1
                    py_outputs_before_submit.append(str(o.get("output") or ""))
            if bucket == "murdoku":
                murdoku_actions[norm_action(args)] += 1
                continue
            if bucket == "memory":
                continue
            # python-bearing tools: run_python, workspace, other
            if code:
                if RE_ORTOOLS_IMPORT.search(code):
                    flags["ortools_written"] = True
                if RE_CPSAT.search(code):
                    flags["cpsat_written"] = True
                if RE_ORTOOLS_OTHER.search(code):
                    flags["ortools_other_written"] = True
                if RE_Z3.search(code):
                    flags["z3_written"] = True
                if RE_OTHER_SOLVER.search(code):
                    flags["other_solver_lib_written"] = True
                if not flags["recursion_written"] and recursive_search(code):
                    flags["recursion_written"] = True
                bf = brute_force(code)
                if bf:
                    flags["brute_written"] = True
                    flags["perm_written"] |= "permutations" in bf
                    flags["product_written"] |= "product" in bf
            if bucket == "run_python":
                if first_python_turn is None:
                    first_python_turn = turn
                inline = isinstance(args, dict) and isinstance(args.get("code"), str) and not malformed
                path = norm_path(args.get("path")) if isinstance(args, dict) else ""
                runs_cpsat = bool(RE_CPSAT.search(code or "")) if (inline or malformed) else False
                if path and path in files_cpsat:
                    runs_cpsat = True
                if inline and any(fn_ and fn_ in args["code"] for fn_ in files_cpsat):
                    runs_cpsat = True
                if runs_cpsat:
                    flags["cpsat_executed"] = True
                    if first_cpsat_exec_turn is None:
                        first_cpsat_exec_turn = turn
                    if submit_turn is None or (turn is not None and turn <= submit_turn):
                        flags["cpsat_exec_before_submit"] = True
                    if isinstance(o, dict) and not o_err:
                        flags["cpsat_exec_ok"] = True
                    f["cpsat_exec_calls"] += 1
                text = str(o)
                if RE_TIMEOUT.search(text):
                    f["py_timeout_mentions"] += 1
                if isinstance(o, dict) and RE_TIMEOUT.search(str(o.get("error", ""))):
                    f["py_timeout_errors"] += 1
                if "ModuleNotFoundError" in text and "ortools" in text:
                    flags["ortools_import_error"] = True
                if "ModuleNotFoundError" in text and re.search(r"z3|constraint|pulp|pysat|pycosat", text):
                    flags["other_solver_import_error"] = True
            elif bucket in ("workspace", "other"):
                act = norm_action(args)
                path = norm_path(args.get("path")) if isinstance(args, dict) else ""
                if path and act in ("write", "replace", ""):
                    if RE_CPSAT.search(code or ""):
                        files_cpsat.add(path)
                    if RE_ORTOOLS_IMPORT.search(code or ""):
                        files_ortools.add(path)
    f["malformed_calls"] = malformed_calls
    pairs = {(p_, c.lower()) for p_, c in submit_cells}
    f["submit_cells"] = len(pairs)
    flags["py_output_solution_marker"] = any(re.search(r"solution|murderer", out, re.I)
                                             for out in py_outputs_before_submit)
    f["py_outputs_empty_before_submit"] = sum(1 for out in py_outputs_before_submit
                                              if not out.strip() or out.strip() == "(no stdout)")
    flags["submit_in_python_output"] = bool(pairs) and any(
        all(pair_in_text(p_, c, out) for p_, c in pairs) for out in py_outputs_before_submit)
    return f, murdoku_actions, flags, first_python_turn, first_cpsat_exec_turn, len(events)


FIELDS = [
    "run", "tier", "profile", "prompt_uid", "size", "band",
    "termination", "submitted", "submit_turn", "solved", "placement_exact", "placement_accuracy",
    "placement_cells_claimed", "placement_complete", "n_people",
    "answer_correct", "implied_murderer_correct", "verdict_matches_own_placement",
    "turns", "events", "generated_tokens", "seconds", "valid_calls", "errors", "execution_errors",
    "truncated_turns", "reasoning_only_turns", "context_clears", "memory_calls",
    "calls_total", "calls_murdoku", "calls_run_python", "calls_workspace", "calls_memory", "calls_other",
    "malformed_calls", "no_call_turns", "length_finish_turns",
    "murdoku_submit", "murdoku_place", "murdoku_unplace", "murdoku_board", "murdoku_check",
    "err_no_call", "err_murdoku", "err_run_python", "err_workspace", "err_memory", "err_other",
    "py_timeout_mentions", "py_timeout_errors",
    "ortools_written", "cpsat_written", "ortools_other_written", "z3_written",
    "brute_written", "perm_written", "product_written",
    "cpsat_executed", "cpsat_exec_before_submit", "cpsat_exec_ok", "cpsat_exec_calls", "ortools_import_error",
    "first_python_turn", "first_cpsat_exec_turn",
    "nonmurdoku_calls_before_submit", "py_calls_before_submit", "py_ok_before_submit", "submit_cells",
    "submit_in_python_output", "other_solver_lib_written", "other_solver_import_error", "recursion_written",
    "py_output_solution_marker", "py_outputs_empty_before_submit",
]
COUNTERS = ("malformed_calls", "no_call_turns", "length_finish_turns", "cpsat_exec_calls",
            "nonmurdoku_calls_before_submit", "py_calls_before_submit", "py_ok_before_submit", "submit_cells",
            "py_outputs_empty_before_submit")


def episode_row(run, uid, result, record, query):
    f, mact, flags, fpt, fct, n_events = episode_features(record, result)
    score = result.get("score") or {}
    case = query["murdoku_case"]
    model = study.model_of(run)
    row = {
        "run": run, "tier": study.MODELS[model][2], "profile": study.profile_of(run), "prompt_uid": uid,
        "size": f"{case['scene']['W']}x{case['scene']['H']}", "band": case.get("target_band") or "unbanded",
        "termination": result.get("termination"),
        "submitted": int(result.get("submit_turn") is not None),
        "submit_turn": result.get("submit_turn"),
        "solved": int(bool(score.get("solved"))),
        "placement_exact": int(bool(score.get("placement_exact"))),
        "placement_accuracy": score.get("placement_accuracy", 0.0),
        "placement_cells_claimed": score.get("placement_cells_claimed"),
        "placement_complete": int(bool(score.get("placement_complete"))),
        "n_people": len(case.get("solution") or {}),
        "answer_correct": int(bool(score.get("answer_correct"))),
        "implied_murderer_correct": int(score.get("murderer_implied_by_placement") is not None
                                        and score.get("murderer_implied_by_placement") == case.get("answer_key")),
        "verdict_matches_own_placement": int(bool(score.get("verdict_matches_own_placement"))),
        "events": n_events,
        "first_python_turn": fpt, "first_cpsat_exec_turn": fct,
    }
    for k in ("turns", "generated_tokens", "seconds", "valid_calls", "errors", "execution_errors",
              "truncated_turns", "reasoning_only_turns", "context_clears", "memory_calls"):
        row[k] = result.get(k)
    for k in FIELDS:
        if k.startswith(("calls_", "err_", "py_timeout")) or k in COUNTERS:
            row[k] = f.get(k, 0)
    for a in ("submit", "place", "unplace", "board", "check"):
        row[f"murdoku_{a}"] = mact.get(a, 0)
    for k, v in flags.items():
        row[k] = int(v)
    return row


# ---- per-run aggregates -------------------------------------------------------------------------------
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs):
    xs = list(xs)
    return st.median(xs) if xs else float("nan")


def nn(xs):
    return [x for x in xs if x is not None]


def ratio(a, b):
    return a / b if b else float("nan")


def run_metrics(eps):
    n = len(eps)
    sub = [e for e in eps if e["submitted"]]
    wrong = [e for e in sub if not e["solved"]]
    solved = sum(e["solved"] for e in eps)
    m = OrderedDict()
    m["n_valid"] = n
    m["solved"] = solved
    m["solve_rate"] = ratio(solved, n)
    m["submitted"] = len(sub)
    m["submission_rate"] = ratio(len(sub), n)
    m["precision"] = ratio(solved, len(sub))
    m["wrong_submissions"] = len(wrong)
    m["wrong_answer_correct"] = sum(e["answer_correct"] for e in wrong)
    m["wrong_answer_correct_share"] = ratio(m["wrong_answer_correct"], len(wrong))
    m["wrong_implied_murderer_correct"] = sum(e["implied_murderer_correct"] for e in wrong)
    m["wrong_verdict_consistent"] = sum(e["verdict_matches_own_placement"] for e in wrong)
    m["wrong_placement_exact"] = sum(e["placement_exact"] for e in wrong)
    m["wrong_mean_placement_acc"] = mean(e["placement_accuracy"] for e in wrong)
    m["answer_correct_all"] = sum(e["answer_correct"] for e in eps)
    m["mean_placement_acc"] = mean(e["placement_accuracy"] for e in eps)
    m["mean_turns"] = mean(e["turns"] for e in eps)
    m["median_turns"] = median(e["turns"] for e in eps)
    m["mean_tokens_k"] = mean(e["generated_tokens"] / 1000 for e in eps)
    m["median_tokens_k"] = median(e["generated_tokens"] / 1000 for e in eps)
    m["mean_minutes"] = mean(e["seconds"] / 60 for e in eps)
    m["median_minutes"] = median(e["seconds"] / 60 for e in eps)
    m["median_submit_turn"] = median(e["submit_turn"] for e in sub)
    m["mean_submit_turn"] = mean(e["submit_turn"] for e in sub)
    # tool use per episode
    for fn in ("murdoku", "run_python", "workspace", "memory", "other", "total"):
        vals = [e[f"calls_{fn}"] for e in eps]
        m[f"mean_calls_{fn}"] = mean(vals)
        m[f"median_calls_{fn}"] = median(vals)
        m[f"sum_calls_{fn}"] = sum(vals)
    m["eps_with_python"] = sum(1 for e in eps if e["calls_run_python"] > 0)
    m["eps_no_python_no_workspace"] = sum(1 for e in eps if e["calls_run_python"] == 0 and e["calls_workspace"] == 0)
    m["eps_with_memory"] = sum(1 for e in eps if e["calls_memory"] > 0)
    m["sum_murdoku_submit_calls"] = sum(e["murdoku_submit"] for e in eps)
    m["sum_murdoku_place_calls"] = sum(e["murdoku_place"] for e in eps)
    m["sum_murdoku_check_calls"] = sum(e["murdoku_check"] for e in eps)
    m["sum_murdoku_board_calls"] = sum(e["murdoku_board"] for e in eps)
    m["sum_malformed_calls"] = sum(e["malformed_calls"] for e in eps)
    # code patterns
    for k in ("ortools_written", "cpsat_written", "cpsat_executed", "cpsat_exec_ok", "ortools_other_written",
              "z3_written", "brute_written", "perm_written", "product_written", "ortools_import_error",
              "other_solver_lib_written", "other_solver_import_error", "recursion_written"):
        m[f"eps_{k}"] = sum(e[k] for e in eps)
    m["eps_ortools_or_cpsat_written"] = sum(1 for e in eps if e["ortools_written"] or e["cpsat_written"])
    # timeouts and errors
    m["py_timeout_mentions"] = sum(e["py_timeout_mentions"] for e in eps)
    m["py_timeout_errors"] = sum(e["py_timeout_errors"] for e in eps)
    m["eps_py_timeout"] = sum(1 for e in eps if e["py_timeout_mentions"] > 0)
    m["eps_missing_result_counters"] = sum(1 for e in eps if e["errors"] is None)
    m["sum_errors"] = sum(nn(e["errors"] for e in eps))
    m["mean_errors"] = mean(nn(e["errors"] for e in eps))
    m["sum_execution_errors"] = sum(nn(e["execution_errors"] for e in eps))
    for k in ("err_no_call", "err_murdoku", "err_run_python", "err_workspace", "err_memory", "err_other"):
        m[f"sum_{k}"] = sum(e[k] for e in eps)
    m["sum_err_obs"] = sum(m[f"sum_{k}"] for k in ("err_no_call", "err_murdoku", "err_run_python",
                                                      "err_workspace", "err_memory", "err_other"))
    m["sum_truncated_turns"] = sum(nn(e["truncated_turns"] for e in eps))
    m["eps_truncated"] = sum(1 for e in eps if (e["truncated_turns"] or 0) > 0)
    m["sum_length_finish_turns_events"] = sum(e["length_finish_turns"] for e in eps)
    m["sum_reasoning_only_turns"] = sum(nn(e["reasoning_only_turns"] for e in eps))
    m["eps_reasoning_only"] = sum(1 for e in eps if (e["reasoning_only_turns"] or 0) > 0)
    m["sum_no_call_turns_events"] = sum(e["no_call_turns"] for e in eps)
    m["sum_turns"] = sum(e["turns"] for e in eps)
    m["sum_context_clears"] = sum(nn(e["context_clears"] for e in eps))
    m["eps_context_clear"] = sum(1 for e in eps if (e["context_clears"] or 0) > 0)
    m["sum_memory_calls_result"] = sum(nn(e["memory_calls"] for e in eps))
    m["terminations"] = json.dumps(dict(sorted(Counter(e["termination"] for e in eps).items())))
    return m


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--queries", default=str(DEFAULT_VALIDATION), help="validation.text.jsonl")
    parser.add_argument("--out-dir", default=str(RESULTS))
    args = parser.parse_args(argv)

    queries = load_queries(args.queries)
    episodes, table = [], []
    for run in study.VALIDATION:
        eps = [episode_row(run, uid, result, record, queries[uid])
               for uid, (result, record) in counted_records(args.runs_dir, run).items()]
        episodes += eps
        table.append(OrderedDict([("run", run), ("tier", eps[0]["tier"]), ("profile", eps[0]["profile"])]
                                 + list(run_metrics(eps).items())))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "behavior_episodes.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(episodes)
    write_csv(out / "behavior_runs.csv", table, list(table[0]))
    print(f"wrote {len(episodes)} episodes of {len(table)} runs to {out}/behavior_episodes.csv and behavior_runs.csv")


if __name__ == "__main__":
    main()
