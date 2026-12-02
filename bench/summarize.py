#!/usr/bin/env python3
"""Summarize Murdoku baseline runs into metrics, a report table and rerun lists.

Each result directory is one shard written by run_shard.sh: a manifest.json and an
attempts/ directory with one <prompt_uid>.json per finished episode. Shards with
the same run name are merged. When a puzzle was run more than once (a rerun after
an infrastructure failure), the latest valid attempt counts.

Attempts that ended in an infrastructure failure (the model server or the tool
environment failed, not the model) and puzzles that never finished are excluded
from every rate and written to reruns/<run>.jsonl for another pass.

Outputs in --out:
  summary.csv     one row per run and group (all, each board size, each band)
  summary.md      the same as readable tables, plus termination reasons
  table.tex       LaTeX tabular for the report: strict solve rate with Wilson 95%
                  intervals, overall and per board size, placement accuracy,
                  turns and generated tokens
  paired.md       exact McNemar tests between runs on their shared puzzles
  replicates.md   for runs named <base>-r1, <base>-r2, ...: mean strict solve rate
                  over replicates, pass@k, and per-puzzle solve counts
  reruns/*.jsonl  query rows to evaluate again for each run

Example:
    python summarize.py results/baselines/*/* --queries data/validation.text.jsonl --out summary
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

INFRA_TERMINATIONS = {"request_or_environment_failure", "invalid_input", "infrastructure_failure"}
REPLICATE = re.compile(r"^(?P<base>.+)-r(?P<index>\d+)$")
SKIP_SUFFIXES = (".partial.json", ".workspace.json", ".memory.json")
Z95 = 1.959963984540054


def wilson(successes, n, z=Z95):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_queries(path):
    queries = OrderedDict()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            query = row.get("query", row)
            case = query["murdoku_case"]
            queries[query["prompt_uid"]] = {
                "row": row,
                "size": f"{case['scene']['W']}x{case['scene']['H']}",
                "band": case.get("target_band") or "unbanded",
            }
    return queries


def input_uids(path):
    uids = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                uids.append(row.get("query", row)["prompt_uid"])
    return uids


def is_infra(result):
    return result.get("termination") in INFRA_TERMINATIONS or result.get("reward") is None


def load_shard(directory):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    run = manifest.get("run_name") or directory.parent.name
    planned = []
    # The input may be a path on the machine that ran the shard: one that cannot be read here counts as absent.
    if manifest.get("input") and os.access(manifest["input"], os.R_OK):
        planned = input_uids(manifest["input"])
    results = {}
    attempts = directory / "attempts"
    # Flat layout (one harness call for the shard) or one subdirectory per puzzle (run_episodes.py).
    for path in sorted(attempts.rglob("*.json")) if attempts.is_dir() else []:
        if path.name in ("summary.json", "episodes.json") or path.name.endswith(SKIP_SUFFIXES):
            continue
        record = json.loads(path.read_text())
        result = record.get("result")
        if not isinstance(result, dict) or "case_id" not in result or path.stem != result["case_id"]:
            continue
        results[result["case_id"]] = result
    return {
        "dir": str(directory),
        "run": run,
        "manifest": manifest,
        "started_at": manifest.get("started_at", ""),
        "planned": planned,
        "results": results,
    }


def merge_runs(shards):
    """Merge shards per run; prefer valid attempts, then the latest shard."""
    runs = OrderedDict()
    for shard in sorted(shards, key=lambda s: (s["run"], s["started_at"], s["dir"])):
        run = runs.setdefault(
            shard["run"], {"manifest": shard["manifest"], "planned": set(), "cases": {}, "attempts": Counter()}
        )
        run["planned"].update(shard["planned"])
        for uid, result in shard["results"].items():
            run["attempts"][uid] += 1
            previous = run["cases"].get(uid)
            if previous is None or is_infra(previous) or not is_infra(result):
                run["cases"][uid] = result
    return runs


def metrics(results):
    valid = [r for r in results if not is_infra(r)]
    n = len(valid)
    solved = sum(1 for r in valid if (r.get("score") or {}).get("solved"))
    low, high = wilson(solved, n)
    terminations = Counter(r.get("termination") for r in valid)

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else float("nan")

    return {
        "valid": n,
        "solved": solved,
        "solve_rate": solved / n if n else float("nan"),
        "ci_low": low,
        "ci_high": high,
        "placement_accuracy": mean((r.get("score") or {}).get("placement_accuracy", 0.0) for r in valid),
        "submitted": sum(1 for r in valid if r.get("submit_turn") is not None),
        "mean_turns": mean(r.get("turns") for r in valid),
        "mean_tokens_k": mean((r.get("generated_tokens") or 0) / 1000 for r in valid),
        "mean_minutes": mean((r.get("seconds") or 0) / 60 for r in valid),
        "mean_tool_errors": mean(r.get("errors") for r in valid),
        "terminations": dict(terminations),
    }


def group_key(uid, queries, field):
    info = queries.get(uid)
    return info[field] if info else "unknown"


def size_order(label):
    try:
        return int(label.split("x")[0])
    except ValueError:
        return 10**6


def fmt_pct(x):
    return "--" if x != x else f"{100 * x:.1f}"


def summarize(runs, queries):
    table = []
    for name, run in runs.items():
        cases = run["cases"]
        groups = [("all", "all", list(cases.values()))]
        for field in ("size", "band"):
            buckets = defaultdict(list)
            for uid, result in cases.items():
                buckets[group_key(uid, queries, field)].append(result)
            order = sorted(buckets, key=size_order) if field == "size" else sorted(buckets)
            groups.extend((field, key, buckets[key]) for key in order)
        for field, key, members in groups:
            row = {"run": name, "group": field, "value": key}
            row.update(metrics(members))
            table.append(row)
    return table


def rerun_uids(run):
    pending = {uid for uid in run["planned"] if uid not in run["cases"]}
    pending |= {uid for uid, r in run["cases"].items() if is_infra(r)}
    return sorted(pending)


def write_csv(path, table):
    fields = ["run", "group", "value", "valid", "solved", "solve_rate", "ci_low", "ci_high",
              "placement_accuracy", "submitted", "mean_turns", "mean_tokens_k", "mean_minutes",
              "mean_tool_errors", "terminations"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in table:
            out = dict(row)
            out["terminations"] = json.dumps(row["terminations"], sort_keys=True)
            writer.writerow(out)


def write_markdown(path, table, runs):
    lines = ["# Baseline summary", ""]
    lines.append("| Run | Group | Valid | Solved | Strict % [95% CI] | Placement acc. | Submitted | Turns | Tokens (k) | Minutes |")
    lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for row in table:
        label = "all" if row["group"] == "all" else row["value"]
        ci = f"{fmt_pct(row['solve_rate'])} [{fmt_pct(row['ci_low'])}, {fmt_pct(row['ci_high'])}]"
        lines.append(
            f"| {row['run']} | {label} | {row['valid']} | {row['solved']} | {ci} | "
            f"{row['placement_accuracy']:.2f} | {row['submitted']} | {row['mean_turns']:.1f} | "
            f"{row['mean_tokens_k']:.1f} | {row['mean_minutes']:.1f} |"
        )
    lines += ["", "## Terminations and reruns", ""]
    for name, run in runs.items():
        overall = next(r for r in table if r["run"] == name and r["group"] == "all")
        infra = sum(1 for r in run["cases"].values() if is_infra(r))
        missing = len([u for u in run["planned"] if u not in run["cases"]])
        lines.append(f"- **{name}**: terminations {json.dumps(overall['terminations'], sort_keys=True)}; "
                     f"infrastructure failures {infra}; unfinished {missing}; "
                     f"puzzles run more than once {sum(1 for n in run['attempts'].values() if n > 1)}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def latex_escape(text):
    return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def latex_size(label):
    width, _, height = label.partition("x")
    return "$" + width + r"\times" + height + "$"


def write_latex(path, table, runs, sizes):
    columns = "@{}l" + "c" * (1 + len(sizes)) + "ccc@{}"
    header_sizes = " & ".join(latex_size(s) for s in sizes)
    lines = [
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        f"Run & All & {header_sizes} & Acc. & Turns & Tokens (k) \\\\",
        "\\midrule",
    ]
    for name in runs:
        rows = {(r["group"], r["value"]): r for r in table if r["run"] == name}
        overall = rows[("all", "all")]
        cells = [f"{fmt_pct(overall['solve_rate'])} [{fmt_pct(overall['ci_low'])}, {fmt_pct(overall['ci_high'])}]"]
        for size in sizes:
            r = rows.get(("size", size))
            cells.append(fmt_pct(r["solve_rate"]) if r else "--")
        lines.append(
            f"{latex_escape(name)} & " + " & ".join(cells)
            + f" & {overall['placement_accuracy']:.2f} & {overall['mean_turns']:.1f} & {overall['mean_tokens_k']:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paired(path, runs):
    names = list(runs)
    lines = ["# Paired comparisons (exact McNemar, shared valid puzzles)", "",
             "| Run A | Run B | Shared | A only solved | B only solved | p-value |",
             "|---|---|---:|---:|---:|---:|"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ca, cb = runs[a]["cases"], runs[b]["cases"]
            shared = [u for u in ca if u in cb and not is_infra(ca[u]) and not is_infra(cb[u])]
            solved = lambda r: bool((r.get("score") or {}).get("solved"))
            only_a = sum(1 for u in shared if solved(ca[u]) and not solved(cb[u]))
            only_b = sum(1 for u in shared if solved(cb[u]) and not solved(ca[u]))
            lines.append(f"| {a} | {b} | {len(shared)} | {only_a} | {only_b} | {mcnemar_exact(only_a, only_b):.3g} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def solved(result):
    return bool((result.get("score") or {}).get("solved"))


def replicate_groups(runs):
    groups = defaultdict(dict)
    for name, run in runs.items():
        match = REPLICATE.match(name)
        if match:
            groups[match["base"]][int(match["index"])] = run
    return {base: reps for base, reps in sorted(groups.items()) if len(reps) >= 2}


def write_replicates(path, groups, queries):
    lines = ["# Replicated runs", ""]
    if not groups:
        lines.append("No run has two or more replicates (run names ending in -r1, -r2, ...).")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    lines += ["| Run | Replicates | Puzzles | Mean strict % | pass@k % | Strict % per replicate |",
              "|---|---:|---:|---:|---:|---|"]
    details = []
    for base, reps in groups.items():
        attempted, hits, rates = Counter(), Counter(), []
        for index in sorted(reps):
            valid = {uid: r for uid, r in reps[index]["cases"].items() if not is_infra(r)}
            count = sum(1 for r in valid.values() if solved(r))
            rates.append((index, count, len(valid)))
            for uid, r in valid.items():
                attempted[uid] += 1
                hits[uid] += solved(r)
        puzzles = len(attempted)
        mean = sum(c / n for _, c, n in rates if n) / max(1, sum(1 for _, _, n in rates if n))
        pass_k = sum(1 for uid in attempted if hits[uid]) / puzzles if puzzles else float("nan")
        per = ", ".join(f"r{i}: {c}/{n}" for i, c, n in rates)
        lines.append(f"| {base} | {len(reps)} | {puzzles} | {fmt_pct(mean)} | {fmt_pct(pass_k)} | {per} |")
        for uid in sorted(attempted):
            size = queries[uid]["size"] if uid in queries else "unknown"
            details.append(f"| {base} | {uid} | {size} | {hits[uid]}/{attempted[uid]} |")
    lines += ["", "## Per puzzle", "", "| Run | Puzzle | Board | Solved / attempts |", "|---|---|---|---:|"]
    lines += details
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dirs", nargs="+", help="shard result directories (each with manifest.json and attempts/)")
    parser.add_argument("--queries", required=True, help="the full evaluation JSONL, for board size, band and reruns")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--sizes", default="6x6,7x7,8x8,9x9", help="board sizes shown as columns in table.tex")
    args = parser.parse_args(argv)

    queries = load_queries(args.queries)
    shards = [load_shard(d) for d in args.dirs if (Path(d) / "attempts").is_dir() or (Path(d) / "manifest.json").exists()]
    if not shards:
        raise SystemExit("no shard directories with results found")
    runs = merge_runs(shards)
    for run in runs.values():
        if not run["planned"]:
            run["planned"] = set(run["cases"])
    table = summarize(runs, queries)

    out = Path(args.out)
    (out / "reruns").mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", table)
    write_markdown(out / "summary.md", table, runs)
    write_latex(out / "table.tex", table, runs, [s for s in args.sizes.split(",") if s])
    write_paired(out / "paired.md", runs)
    write_replicates(out / "replicates.md", replicate_groups(runs), queries)
    for name, run in runs.items():
        uids = rerun_uids(run)
        if uids:
            with open(out / "reruns" / f"{name}.jsonl", "w", encoding="utf-8") as handle:
                for uid in uids:
                    if uid in queries:
                        handle.write(json.dumps(queries[uid]["row"], ensure_ascii=False) + "\n")
        overall = next(r for r in table if r["run"] == name and r["group"] == "all")
        print(f"{name}: {overall['solved']}/{overall['valid']} solved "
              f"({fmt_pct(overall['solve_rate'])}% [{fmt_pct(overall['ci_low'])}, {fmt_pct(overall['ci_high'])}]); "
              f"{len(uids)} to rerun")
    print(f"wrote {out}/summary.csv, summary.md, table.tex, paired.md, replicates.md and reruns/")


if __name__ == "__main__":
    main()
