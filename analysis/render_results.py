#!/usr/bin/env python3
"""Render the result tables as Markdown: results/text/RESULTS.md and the table in README.md.

Reads only the CSV files written by analysis/build_tables.py, so the Markdown always matches them.
README.md gets its table between the markers <!-- results:start --> and <!-- results:end -->.

Usage:
    python analysis/render_results.py
"""

import csv
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402
from common import REPO, RESULTS, S  # noqa: E402

START, END = "<!-- results:start -->", "<!-- results:end -->"


def read(name):
    with open(RESULTS / f"{name}.csv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pct(numerator, denominator):
    """A percentage from counts. The CSV rates are rounded to four decimals; rounding them again misprints values."""
    return f"{100 * int(numerator) / int(denominator):.1f}"


def share(row, field):
    """A share of the valid episodes as a percentage, recomputed from the count behind the rounded CSV value."""
    valid = int(row["valid"])
    return pct(round(float(row[field]) * valid), valid)


def cell(row):
    if row is None:
        return "—"
    solved, valid = int(row["solved"]), int(row["valid"])
    low, high = S.wilson(solved, valid)
    return f"{solved}/{valid} ({pct(solved, valid)}% [{100 * low:.1f}, {100 * high:.1f}])"


def p_text(p):
    p = float(p)
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def main_table(runs, roles=("main",)):
    by = {(r["model"], r["profile"]): r for r in runs if r["role"] in roles}
    lines = ["| Model | Organisation | Parameters | native: solved (%, 95% CI) | lab: solved (%, 95% CI) |",
             "|---|---|---:|---|---|"]
    for model, (label, org, _, params) in study.MODELS.items():
        native, lab = by.get((model, "native")), by.get((model, "lab"))
        if native is None and lab is None:
            continue
        lines.append(f"| {label} | {org} | {params:g}B | {cell(native)} | {cell(lab)} |")
    return lines


def large_table(summary):
    lines = ["| Model | 16×16 solved / 4 | 24×24 solved / 4 | Total / 8 | Puzzles solved at least once | Tolerant total / 8 |",
             "|---|---:|---:|---:|---:|---:|"]
    for role in ("main", "supplement", "reference"):
        for r in summary:
            if r["role"] != role:
                continue
            note = {"main": "", "supplement": " (supplement)", "reference": " (reference)"}[role]
            lines.append(f"| {r['label']}{note} | {r['solved_16x16']} | {r['solved_24x24']} | {r['solved']} | "
                         f"{r['puzzles_solved']}/2 | {r['tolerant_solved'] or '—'} |")
    return lines


def tests_table(tests, family):
    lines = ["| ID | Comparison | Profile | Solved A / B | Only A / only B | p | Holm p | Significant |",
             "|---|---|---|---|---|---:|---:|:-:|"]
    for t in tests:
        if t["holm_family"] != family:
            continue
        lines.append(f"| {t['test_id']} | {t['comparison']} | {t['profile']} | {t['solved_a']} / {t['solved_b']} | "
                     f"{t['only_a']} / {t['only_b']} | {p_text(t['p'])} | {p_text(t['p_holm'])} | "
                     f"{'yes' if t['significant'] == 'True' else 'no'} |")
    return lines


def behavior_table(runs):
    lines = ["| Run | Submitted | Precision | Turns | Tokens (k) | Minutes | Ended by: submit / turns / tokens / time | "
             "Solver code | Brute force | Python timeout | Failure mode |",
             "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    for r in runs:
        if r["role"] != "main":
            continue
        precision = pct(r["solved"], r["submitted"]) + "%" if int(r["submitted"]) else "—"
        lines.append(f"| {r['run']} | {pct(r['submitted'], r['valid'])}% | {precision} | {r['mean_turns']} | {r['mean_tokens_k']} | "
                     f"{r['mean_minutes']} | {r['end_submitted']} / {r['end_turn_limit']} / {r['end_generation_limit']} / "
                     f"{r['end_episode_timeout']} | {share(r, 'solver_share')}% | {share(r, 'bruteforce_share')}% | "
                     f"{share(r, 'python_timeout_share')}% | {r['failure_mode']} |")
    return lines


def main():
    runs, tests, large_summary, nocap = read("runs"), read("tests"), read("large_summary"), read("nocap")
    main_runs = [r for r in runs if r["role"] == "main"]
    strict = sum(int(r["solved"]) for r in main_runs)
    tolerant = sum(int(r["tolerant_solved"]) for r in main_runs)
    large_main = [r for r in large_summary if r["role"] == "main"]
    large_strict = sum(int(r["solved"]) for r in large_main)
    large_tolerant = sum(int(r["tolerant_solved"]) for r in large_main)
    sig = OrderedDict((f, sum(1 for t in tests if t["holm_family"] == f and t["significant"] == "True"))
                      for f in ("primary", "small", "added"))
    size = OrderedDict((f, sum(1 for t in tests if t["holm_family"] == f)) for f in ("primary", "small", "added"))
    nocap_lines = []
    for model in study.NOCAP:
        rows = [r for r in nocap if r["model"] == model]
        nocap_lines.append(f"- {study.label(model)}: {len(rows)} lab episodes ended at the 300k cap; without the cap "
                           f"{sum(r['nocap_outcome'] == 'solved' for r in rows)} of them were solved.")

    out = ["# Text track results", "",
           "Generated by `analysis/render_results.py` from the CSV files in this folder; do not edit by hand.",
           "Strict scoring throughout: an episode is solved when the submitted arrangement and the named murderer "
           "both match the answer key. Intervals are Wilson 95% intervals.", "",
           "## Validation set: 106 puzzles, one attempt per puzzle", ""]
    out += main_table(runs)
    out += ["", "Reference, outside the tables and tests above:", ""]
    out += main_table(runs, roles=("reference",))
    out += ["", "## Large boards: two puzzles, four attempts each (native profile, 600k-token cap)", ""]
    out += large_table(large_summary)
    out += ["", "## Format sensitivity", "",
            f"Replaying the same trajectories with format-tolerant parsing of cells and arrangement fields "
            f"(`analysis/rescore.py`; the arrangement and the murderer must still both be right): validation "
            f"{strict:,} → {tolerant:,} solved episodes over the {len(main_runs)} runs (+{tolerant - strict}), "
            f"large boards {large_strict} → {large_tolerant} (+{large_tolerant - large_strict}). Per run:", "",
            "| Run | Strict | Tolerant | Gain | Arrangement only |", "|---|---:|---:|---:|---:|"]
    for r in main_runs:
        if int(r["tolerant_gain"]):
            out.append(f"| {r['run']} | {r['solved']} | {r['tolerant_solved']} | +{r['tolerant_gain']} | {r['arrangement_only']} |")
    out += ["", "Every other run has the same count under both rules.", "",
            "## Paired tests", "",
            "Exact McNemar tests on the puzzles both runs completed, with a Holm correction within each family: "
            + ", ".join(f"{name} {sig[f]} of {size[f]} significant" for f, name in
                        (("primary", "primary family"), ("small", "small-model family"), ("added", "added-model family")))
            + ". Correcting the primary and small-model families together (46 tests) leaves "
            f"{sum(1 for t in tests if t['p_holm_46'] and float(t['p_holm_46']) < 0.05)} significant; all three "
            f"together (61 tests), {sum(1 for t in tests if t['p_holm_61'] and float(t['p_holm_61']) < 0.05)}.", "",
            "### Primary family", ""]
    out += tests_table(tests, "primary")
    out += ["", "### Small-model family", ""]
    out += tests_table(tests, "small")
    out += ["", "### Added-model family", ""]
    out += tests_table(tests, "added")
    out += ["", "### Sensitivity (no Holm correction)", "",
            "| Comparison | Solved A / B | Only A / only B | p |", "|---|---|---|---:|"]
    for t in tests:
        if t["holm_family"] == "":
            out.append(f"| {t['comparison']} | {t['solved_a']} / {t['solved_b']} | {t['only_a']} / {t['only_b']} | "
                       f"{p_text(t['p'])} |")
    out += ["", "## No-cap control (lab profile)", ""] + nocap_lines
    out += ["", "## Behaviour", "",
            "Shares are of valid episodes. Solver code: the episode's tool calls mention OR-Tools or CP-SAT. Brute force: "
            "its Python used itertools.permutations or itertools.product. Python timeout: a run_python result reported "
            "a timeout. Failure mode thresholds: docs/metrics.md.", ""]
    out += behavior_table(runs)
    (RESULTS / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    readme = REPO / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        table = "\n".join(main_table(runs))
        readme.write_text(f"{head}{START}\n{table}\n{END}{tail}", encoding="utf-8")
    print(f"wrote {RESULTS / 'RESULTS.md'}" + (" and the README table" if START in text else ""))


if __name__ == "__main__":
    main()
