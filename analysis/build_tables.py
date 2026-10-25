#!/usr/bin/env python3
"""Build the result tables of the text study from the episode records.

Uses bench/summarize.py for merging (the latest valid attempt of each puzzle), Wilson intervals and the
exact McNemar test, so every number agrees with the summarizer's own reports, which this script also
writes for the validation and large-board runs. Run lists, labels and test families: analysis/study.py.

Writes into --out-dir (default results/text/):
  runs.csv            one row per validation run: solve rate with Wilson 95% interval, tolerant-scoring
                      count, submissions, cost, terminations and tool-use summaries
  groups.csv          solve rate per run and board size / difficulty band
  episodes.csv        one row per run and puzzle: outcome, termination, cost, strict and tolerant score
  tests.csv           the paired tests (exact McNemar) with their Holm corrections
  large.csv           one row per large-board episode
  large_summary.csv   large-board results per model
  nocap.csv           the no-cap control: lab episodes that hit the generation cap, rerun without it
  summary/validation, summary/large   bench/summarize.py reports (summary.md, table.tex, paired.md, ...)
Tolerant-scoring columns need scoring_episodes.csv from analysis/rescore.py in --out-dir; without it
they stay empty.

Usage:
    python analysis/build_tables.py [--runs-dir runs] [--validation ...] [--large ...]
"""

import argparse
import csv
import re
import statistics
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behavior  # noqa: E402
import study  # noqa: E402
from common import (DEFAULT_LARGE, DEFAULT_RUNS, DEFAULT_VALIDATION, RESULTS, S, counted_records,  # noqa: E402
                    load_queries, merged_cases, shard_dirs, solved)

SOLVER = re.compile(r"ortools|cp_model|CpModel|CpSolver")


def r4(x):
    return None if x is None else round(x, 4)


def outcome(result):
    if result is None:
        return "missing"
    if S.is_infra(result):
        return "invalid"
    if solved(result):
        return "solved"
    return "wrong" if result.get("submit_turn") is not None else "no_submit"


def failure_mode(rate, submit_rate, precision):
    """A one-word description of how a run fails; the thresholds are stated in docs/metrics.md."""
    if rate >= 0.9:
        return "solves reliably"
    if submit_rate < 0.5:
        return "rarely submits"
    if precision is not None and precision < 0.1:
        return "submits mostly wrong"
    return "partly solves"


def load_scoring(path):
    """{(run, prompt_uid): row} of analysis/rescore.py's scoring_episodes.csv, or {} when it is missing."""
    if not Path(path).exists():
        print(f"note: {path} not found; tolerant-scoring columns stay empty (run analysis/rescore.py)")
        return {}
    with open(path, encoding="utf-8") as handle:
        return {(r["run"], r["prompt_uid"]): r for r in csv.DictReader(handle)}


def run_row(run, role, cases, records, queries, scoring):
    model = study.model_of(run)
    label, org, tier, params = study.MODELS[model]
    valid = OrderedDict((u, r) for u, r in cases.items() if not S.is_infra(r))
    n = len(valid)
    n_solved = sum(1 for r in valid.values() if solved(r))
    lo, hi = S.wilson(n_solved, n)
    submitted = [r for r in valid.values() if r.get("submit_turn") is not None]
    wrong = [r for r in submitted if not solved(r)]
    term = Counter(r.get("termination") for r in valid.values())
    calls, solver_eps, brute_eps, timeout_eps = Counter(), 0, 0, 0
    for uid, (result, record) in records.items():
        args_text = []
        for event in record.get("events", []):
            for call in event.get("tool_calls") or []:
                fn = call.get("function") or {}
                calls[fn.get("name", "?")] += 1
                args_text.append(str(fn.get("arguments", "")))
        solver_eps += bool(SOLVER.search("\n".join(args_text)))
        features, _, flags, _, _, _ = behavior.episode_features(record, result)
        brute_eps += flags["brute_written"]
        timeout_eps += features.get("py_timeout_mentions", 0) > 0
    row = OrderedDict([
        ("run", run), ("model", model), ("label", label), ("organisation", org), ("tier", tier), ("role", role),
        ("profile", study.profile_of(run)), ("thinking", model.endswith("-think")), ("params_b", params),
        ("size_class", study.SIZE_CLASS[model]),
        ("planned", len(queries)), ("valid", n), ("infra_excluded", sum(1 for r in cases.values() if S.is_infra(r))),
        ("solved", n_solved), ("solve_rate", r4(n_solved / n)), ("ci_low", r4(lo)), ("ci_high", r4(hi)),
        ("tolerant_solved", None), ("tolerant_gain", None), ("arrangement_only", None),
        ("submitted", len(submitted)), ("submit_rate", r4(len(submitted) / n)),
        ("precision", r4(n_solved / len(submitted)) if submitted else None),
        ("wrong_submissions", len(wrong)),
        ("murderer_right_when_wrong", r4(sum(1 for r in wrong if (r.get("score") or {}).get("answer_correct"))
                                         / len(wrong)) if wrong else None),
        ("placement_accuracy", r4(statistics.mean((r.get("score") or {}).get("placement_accuracy") or 0
                                                  for r in valid.values()))),
        ("mean_turns", round(statistics.mean(r.get("turns") or 0 for r in valid.values()), 1)),
        ("mean_tokens_k", round(statistics.mean((r.get("generated_tokens") or 0) / 1000 for r in valid.values()), 1)),
        ("mean_minutes", round(statistics.mean((r.get("seconds") or 0) / 60 for r in valid.values()), 1)),
        ("end_submitted", term.get("terminal", 0)), ("end_turn_limit", term.get("turn_limit", 0)),
        ("end_generation_limit", term.get("generation_limit", 0)), ("end_episode_timeout", term.get("episode_timeout", 0)),
        ("python_calls_mean", round(calls.get("run_python", 0) / n, 1)),
        ("murdoku_calls_mean", round(calls.get("murdoku", 0) / n, 1)),
        ("memory_calls_mean", round(calls.get("memory", 0) / n, 1)),
        ("solver_share", r4(solver_eps / n)), ("bruteforce_share", r4(brute_eps / n)),
        ("python_timeout_share", r4(timeout_eps / n)),
    ])
    row["failure_mode"] = failure_mode(row["solve_rate"], row["submit_rate"], row["precision"])
    if scoring:
        rows = [scoring[(run, u)] for u in valid]
        strict = sum(int(r["strict"]) for r in rows)
        if strict != n_solved:
            raise SystemExit(f"{run}: scoring_episodes.csv has {strict} strict solves, the records {n_solved}")
        row["tolerant_solved"] = sum(int(r["tolerant"]) for r in rows)
        row["tolerant_gain"] = row["tolerant_solved"] - n_solved
        row["arrangement_only"] = sum(int(r["arrangement_only"]) for r in rows)
    return row


def mcnemar(a, b):
    shared = [u for u in a if u in b and not S.is_infra(a[u]) and not S.is_infra(b[u])]
    sa = {u: solved(a[u]) for u in shared}
    sb = {u: solved(b[u]) for u in shared}
    only_a = sum(1 for u in shared if sa[u] and not sb[u])
    only_b = sum(1 for u in shared if sb[u] and not sa[u])
    return len(shared), sum(sa.values()), sum(sb.values()), only_a, only_b, S.mcnemar_exact(only_a, only_b)


def holm(ps):
    """Holm step-down adjusted p values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def test_rows(cases_of):
    rows = []

    def add(test_id, family, holm_family, comparison, profile, a, b, ca=None):
        n, sa, sb, oa, ob, p = mcnemar(ca if ca is not None else cases_of(a), cases_of(b))
        rows.append(OrderedDict([("test_id", test_id), ("family", family), ("holm_family", holm_family),
                                 ("comparison", comparison), ("profile", profile), ("run_a", a), ("run_b", b),
                                 ("shared", n), ("solved_a", sa), ("solved_b", sb), ("only_a", oa), ("only_b", ob),
                                 ("p", p), ("p_holm", None), ("holm_family_size", None), ("significant", None),
                                 ("p_holm_46", None), ("p_holm_61", None)]))

    for i, (family, comparison, profile, a, b) in enumerate(study.primary_tests(), 1):
        add(f"p{i}", family, "primary", comparison, profile, a, b)
    for i, (a, b) in enumerate(study.SMALL_TESTS, 1):
        pa, pb = study.profile_of(a), study.profile_of(b)
        add(f"s{i}", "small models", "small", f"{study.label(study.model_of(a))} vs {study.label(study.model_of(b))}",
            pa if pa == pb else f"{pa} vs {pb}", a, b)
    for test_id, a, b in study.ADDED_TESTS:
        pa, pb = study.profile_of(a), study.profile_of(b)
        if study.model_of(a) == study.model_of(b):
            comparison, profile = f"{study.label(study.model_of(a))}: lab vs native", "lab vs native"
        else:
            comparison, profile = f"{study.label(study.model_of(a))} vs {study.label(study.model_of(b))}", pa
        add(test_id, "added models", "added", comparison, profile, a, b)
    # Sensitivity: lab with the capped episodes replaced by their no-cap reruns, against native. Not corrected.
    for i, (model, nocap_run) in enumerate(study.NOCAP.items(), 1):
        fixed = dict(cases_of(f"{model}.lab"))
        fixed.update(cases_of(nocap_run))
        add(f"x{i}", "sensitivity", "", f"{study.label(model)}: lab (no-cap reruns swapped in) vs native",
            "lab vs native", f"{model}.lab + {nocap_run}", f"{model}.native", ca=fixed)

    for family in ("primary", "small", "added"):
        members = [t for t in rows if t["holm_family"] == family]
        for t, p in zip(members, holm([t["p"] for t in members])):
            t["p_holm"], t["holm_family_size"], t["significant"] = p, len(members), p < 0.05
    for families, key in ((("primary", "small"), "p_holm_46"), (("primary", "small", "added"), "p_holm_61")):
        members = [t for t in rows if t["holm_family"] in families]
        for t, p in zip(members, holm([t["p"] for t in members])):
            t[key] = p
    return rows


def large_outcome(result):
    """outcome(), with a submission the scorer could not read a single cell of split out as 'format'."""
    o = outcome(result)
    if o == "wrong" and (result.get("score") or {}).get("placement_cells_claimed") == 0:
        return "format"
    return o


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else f"{v:.6g}" if isinstance(v, float) else v)
                             for k, v in row.items()})
    print(f"{path.name}: {len(rows)} rows")


def write_summaries(runs_dir, out, runs, queries, sizes, paired=True):
    dirs = [str(d) for run in runs for d in shard_dirs(runs_dir, run)]
    S.main(dirs + ["--queries", str(queries), "--out", str(out), "--sizes", sizes])
    if not paired:
        (out / "paired.md").unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--validation", default=str(DEFAULT_VALIDATION), help="validation.text.jsonl")
    parser.add_argument("--large", default=str(DEFAULT_LARGE), help="large.text.jsonl")
    parser.add_argument("--out-dir", default=str(RESULTS))
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    qv, ql = load_queries(args.validation), load_queries(args.large)
    scoring = load_scoring(out / "scoring_episodes.csv")
    cache = {}

    def cases_of(run):
        if run not in cache:
            cache[run] = merged_cases(args.runs_dir, run)
        return cache[run]

    runs, groups, episodes = [], [], []
    for role, run_list in (("main", study.VALIDATION), ("reference", study.VALIDATION_REFERENCE)):
        for run in run_list:
            cases = cases_of(run)
            runs.append(run_row(run, role, cases, counted_records(args.runs_dir, run), qv, scoring))
            for uid, q in qv.items():
                result = cases.get(uid)
                score = scoring.get((run, uid), {})
                episodes.append(OrderedDict([
                    ("run", run), ("role", role), ("prompt_uid", uid), ("size", f"{q['murdoku_case']['scene']['W']}x"
                                                                       f"{q['murdoku_case']['scene']['H']}"),
                    ("band", q["murdoku_case"].get("target_band") or "unbanded"), ("outcome", outcome(result)),
                    ("termination", (result or {}).get("termination") or "missing"),
                    ("turns", (result or {}).get("turns")), ("generated_tokens", (result or {}).get("generated_tokens")),
                    ("seconds", r4((result or {}).get("seconds"))),
                    ("submitted", int((result or {}).get("submit_turn") is not None)),
                    ("strict", score.get("strict")), ("tolerant", score.get("tolerant")),
                    ("arrangement_only", score.get("arrangement_only"))]))
            if role != "main":
                continue
            for field in ("size", "band"):
                buckets = defaultdict(lambda: [0, 0])
                for uid, r in cases.items():
                    if S.is_infra(r):
                        continue
                    q = qv[uid]["murdoku_case"]
                    key = f"{q['scene']['W']}x{q['scene']['H']}" if field == "size" else (q.get("target_band") or "unbanded")
                    buckets[key][0] += 1
                    buckets[key][1] += solved(r)
                for key, (n, k) in sorted(buckets.items(), key=lambda kv: S.size_order(kv[0]) if field == "size" else kv[0]):
                    lo, hi = S.wilson(k, n)
                    groups.append(OrderedDict([("run", run), ("profile", study.profile_of(run)), ("kind", field),
                                               ("group", key), ("valid", n), ("solved", k), ("solve_rate", r4(k / n)),
                                               ("ci_low", r4(lo)), ("ci_high", r4(hi))]))

    large, large_summary = [], []
    for role, models in (("main", study.LARGE_MODELS), ("supplement", study.LARGE_SUPPLEMENT),
                         ("reference", study.LARGE_REFERENCE)):
        for model in models:
            rows = []
            for rep, run in zip(study.REPLICATES, study.large_runs(model)):
                cases = cases_of(run)
                for uid, q in ql.items():
                    result = cases.get(uid)
                    score = scoring.get((run, uid), {})
                    rows.append(OrderedDict([
                        ("model", model), ("label", study.label(model)), ("role", role), ("prompt_uid", uid),
                        ("board", f"{q['murdoku_case']['scene']['W']}x{q['murdoku_case']['scene']['H']}"),
                        ("replicate", rep), ("outcome", large_outcome(result) if result else "missing"),
                        ("termination", (result or {}).get("termination") or "missing"),
                        ("turns", (result or {}).get("turns")),
                        ("tokens_k", round((result or {}).get("generated_tokens", 0) / 1000, 1) if result else None),
                        ("minutes", round((result or {}).get("seconds", 0) / 60, 1) if result else None),
                        ("strict", score.get("strict")), ("tolerant", score.get("tolerant"))]))
            large += rows
            valid = [r for r in rows if r["outcome"] not in ("invalid", "missing")]
            tolerant = [r for r in valid if r["tolerant"] not in (None, "")]
            large_summary.append(OrderedDict([
                ("model", model), ("label", study.label(model)), ("role", role), ("episodes", len(rows)),
                ("valid", len(valid)), ("solved", sum(r["outcome"] == "solved" for r in valid)),
                ("solved_16x16", sum(r["outcome"] == "solved" and r["board"] == "16x16" for r in valid)),
                ("solved_24x24", sum(r["outcome"] == "solved" and r["board"] == "24x24" for r in valid)),
                ("puzzles_solved", len({r["prompt_uid"] for r in valid if r["outcome"] == "solved"})),
                ("tolerant_solved", sum(int(r["tolerant"]) for r in tolerant) if tolerant else None)]))

    nocap = []
    for model, nocap_run in study.NOCAP.items():
        lab, native = cases_of(f"{model}.lab"), cases_of(f"{model}.native")
        for uid, res in cases_of(nocap_run).items():
            q = qv[uid]["murdoku_case"]
            nocap.append(OrderedDict([
                ("model", model), ("label", study.label(model)), ("prompt_uid", uid),
                ("size", f"{q['scene']['W']}x{q['scene']['H']}"), ("band", q.get("target_band") or "unbanded"),
                ("lab_termination", lab[uid].get("termination")), ("lab_outcome", outcome(lab[uid])),
                ("nocap_outcome", outcome(res)), ("nocap_termination", res.get("termination")),
                ("nocap_tokens_k", round(res.get("generated_tokens", 0) / 1000, 1)),
                ("nocap_minutes", round(res.get("seconds", 0) / 60, 1)), ("nocap_turns", res.get("turns")),
                ("native_outcome", outcome(native.get(uid)))]))

    for name, rows in (("runs", runs), ("groups", groups), ("episodes", episodes), ("tests", test_rows(cases_of)),
                       ("large", large), ("large_summary", large_summary), ("nocap", nocap)):
        write_csv(out / f"{name}.csv", rows)

    large_run_names = [run for model in study.LARGE_MODELS for run in study.large_runs(model)]
    write_summaries(args.runs_dir, out / "summary" / "validation", study.VALIDATION, args.validation, "6x6,7x7,8x8,9x9")
    # Two puzzles per pair of replicate runs: no paired test of the large boards is informative.
    write_summaries(args.runs_dir, out / "summary" / "large", large_run_names, args.large, "16x16,24x24", paired=False)


if __name__ == "__main__":
    main()
