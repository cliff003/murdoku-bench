#!/usr/bin/env python3
"""Render the benchmark's result tables as Markdown: results/bench/RESULTS.md and the README's tables.

Reads only the CSV files written by analysis/build_bench_tables.py, so the Markdown always matches them. The
README's tables sit between the bench-results markers and are replaced as a block.

Usage:
    python analysis/render_bench.py [--results-dir results/bench] [--readme README.md]
"""

import argparse
import csv
import json
import sys
import textwrap
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_study as study  # noqa: E402
from common import REPO, S  # noqa: E402

START, END = "<!-- bench-results:start -->", "<!-- bench-results:end -->"
MARKS = ("†", "‡", "§", "¶", "‖")
WIDTH = 118


def read(directory, name):
    with open(Path(directory) / f"{name}.csv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def cell(row):
    """Solved / planned with the rate and its Wilson 95% interval, all computed from the counts."""
    if row is None:
        return "—"
    solved, planned = int(row["solved"]), int(row["planned"])
    low, high = S.wilson(solved, planned)
    return f"{solved}/{planned} ({100 * solved / planned:.1f}% [{100 * low:.1f}, {100 * high:.1f}])"


def models_in(by, groups, sets):
    """Runs of the groups with a result on one of the sets, ordered by solves on the main test."""
    names = [run for run, (_, _, group) in study.MODELS.items()
             if group in groups and any((run, s) in by for s in sets)]
    order = {run: i for i, run in enumerate(study.MODELS)}
    return sorted(names, key=lambda run: (-int(by[(run, study.MAIN)]["solved"]) if (run, study.MAIN) in by else 1,
                                          order[run]))


class Notes:
    """Footnotes in order of first use, one mark each."""

    def __init__(self):
        self.texts = OrderedDict()

    def mark(self, text):
        if text not in self.texts:
            self.texts[text] = MARKS[len(self.texts)]
        return self.texts[text]

    def lines(self):
        out = []
        for text, mark in self.texts.items():
            out += ["", textwrap.fill(f"{mark} {text}", WIDTH)]
        return out


def model_note(run, by):
    template = study.MODEL_NOTES.get(run)
    row = by.get((run, study.MAIN))
    if template is None or row is None:
        return None
    calls = int(row["total_valid_calls"])
    return template.format(label=study.MODELS[run][0], no_result=row["no_result"],
                           with_result=int(row["planned"]) - int(row["no_result"]),
                           calls=f"{'one' if calls == 1 else calls} valid tool call{'' if calls == 1 else 's'}")


def table(by, groups, sets, notes, parameters):
    """A Markdown table of the groups' models on the sets; an empty list when none of them ran."""
    runs = models_in(by, groups, sets)
    if not runs:
        return []
    sizes = {s: next(int(r["set_size"]) for (_, name), r in by.items() if name == s) for s in sets
             if any(name == s for _, name in by)}
    sets = [s for s in sets if s in sizes]
    head = ["Model"] + (["Parameters"] if parameters else []) + [f"{study.SETS[s][3]} ({sizes[s]:,})" for s in sets]
    lines = ["| " + " | ".join(head) + " |", "|---|" + ("---:|" if parameters else "") + "---|" * len(sets)]
    for run in runs:
        label, params, _ = study.MODELS[run]
        note = model_note(run, by)
        cells = [label + (notes.mark(note) if note else "")]
        if parameters:
            cells.append("" if params is None else f"{params:g}B")
        for s in sets:
            row = by.get((run, s))
            text = cell(row)
            if (run, s) in study.PARTIAL and row is not None:
                text += notes.mark(study.PARTIAL_NOTE.format(planned=row["planned"], set_size=int(row["set_size"]),
                                                             note=study.PARTIAL[(run, s)][1]))
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main_tables(by, groups, notes):
    out = []
    for heading, sets in study.TABLES.items():
        lines = table(by, groups, sets, notes, parameters=heading == "Text")
        if lines:
            out += [f"{heading}:", ""] + lines + [""]
    return out


def readme_block(runs):
    by = {(r["run"], r["set"]): r for r in runs}
    notes = Notes()
    out = main_tables(by, study.README_GROUPS, notes)
    out += [textwrap.fill(study.LEGEND, WIDTH)] + notes.lines()
    return "\n".join(out)


def size_table(groups, runs, set_name):
    rows = [g for g in groups if g["set"] == set_name and g["kind"] == "size"]
    sizes = sorted({g["group"] for g in rows}, key=S.size_order)
    by = {(g["run"], g["group"]): g for g in rows}
    lines = ["| Model | " + " | ".join(s.replace("x", "×") for s in sizes) + " |", "|---|" + "---:|" * len(sizes)]
    for run in [r["run"] for r in runs if r["set"] == set_name]:
        cells = [f"{by[(run, s)]['solved']}/{by[(run, s)]['n']}" if (run, s) in by else "—" for s in sizes]
        lines.append(f"| {study.MODELS[run][0]} | " + " | ".join(cells) + " |")
    return lines


def endings_table(runs, set_name):
    lines = ["| Model | Solved | Submitted | Turn limit | Generation limit | Episode timeout | Other | No result | "
             "Median turns | Median generated tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        if r["set"] != set_name:
            continue
        lines.append(f"| {r['model']} | {r['solved']}/{r['planned']} | {r['submitted']} | {r['turn_limit']} | "
                     f"{r['generation_limit']} | {r['episode_timeout']} | {r['other_terminations']} | "
                     f"{r['no_result']} | {float(r['median_turns']):g} | {float(r['median_generated_tokens']):,.0f} |")
    return lines


def results_md(runs, groups, info):
    by = {(r["run"], r["set"]): r for r in runs}
    notes = Notes()
    out = ["# Murdoku Bench results", "",
           textwrap.fill("Generated by `analysis/render_bench.py` from the CSV files in this folder; do not edit. "
                         "Strict scoring throughout: an episode is solved when the submitted arrangement and the "
                         "named murderer both match the answer key. One attempt per puzzle under the "
                         f"`{study.PROFILE}` profile; intervals are Wilson 95% intervals. {info['counting_rule']}",
                         WIDTH),
           "", textwrap.fill(f"Built on {info['generated_at'][:10]} from the episode records: {info['runs']} runs, "
                             f"{int(info['episodes']):,} episodes.", WIDTH), ""]
    for group, title in study.GROUP_TITLES.items():
        lines = main_tables(by, (group,), notes)
        if lines:
            out += [f"## {title}", ""] + lines
    out += [textwrap.fill(study.LEGEND, WIDTH)] + notes.lines()
    for set_name in (study.MAIN, "v2ladder"):
        if any(r["set"] == set_name for r in runs):
            out += ["", f"## {study.SETS[set_name][3]}: solved by board size", ""] + size_table(groups, runs, set_name)
    out += ["", f"## {study.SETS[study.MAIN][3]}: how the episodes ended", "",
            textwrap.fill("Submitted: the episode ended with a submission, right or wrong. No result: no valid "
                          "attempt after the rerun; these count as unsolved. Medians are over the episodes with a "
                          "result.", WIDTH), ""] + endings_table(runs, study.MAIN)
    return "\n".join(out) + "\n"


def replace_block(text, block):
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        raise SystemExit(f"the README needs one {START} ... {END} block")
    return text[: text.index(START)] + START + "\n" + block + "\n" + text[text.index(END):]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", default=str(REPO / "results" / "bench"))
    parser.add_argument("--readme", default=str(REPO / "README.md"))
    args = parser.parse_args(argv)
    directory = Path(args.results_dir)
    runs, groups = read(directory, "runs"), read(directory, "groups")
    info = json.loads((directory / "build_info.json").read_text(encoding="utf-8"))
    (directory / "RESULTS.md").write_text(results_md(runs, groups, info), encoding="utf-8")
    readme = Path(args.readme)
    readme.write_text(replace_block(readme.read_text(encoding="utf-8"), readme_block(runs)), encoding="utf-8")
    print(f"wrote {directory / 'RESULTS.md'} and the result tables of {readme}")


if __name__ == "__main__":
    main()
