#!/usr/bin/env python3
"""Build the benchmark's result summaries from the episode records.

Reads the shard folders of every run in analysis/bench_study.py with bench/summarize.py's loader and writes
summaries only: no transcripts and no tool calls leave the records.

Counting rule (docs/protocol.md): every planned puzzle counts once. The first valid attempt of a puzzle counts; an
attempt that ended in an infrastructure failure is replaced by its rerun, and a puzzle left without a valid attempt
counts as unsolved.

Writes into --out-dir (default results/bench/):
  episodes.csv     one row per run, set and puzzle: outcome, how the episode ended, score details and cost
  runs.csv         one row per run and set: solve rate with Wilson 95% interval, terminations, cost, shard counts
  groups.csv       solve rate per run, set and board size or difficulty band
  build_info.json  when and from which commit the tables were built, the counting rule and consistency counts
With --jobs-csv PATH it also writes one row per shard folder (scheduler job id, host, GPU, start, end); that file
names machines, so it is kept out of the repository. analysis/render_bench.py turns runs.csv and groups.csv into
results/bench/RESULTS.md and the README's result tables.

Usage:
    python analysis/build_bench_tables.py --runs-dir runs [--groups all] [--out-dir results/bench]
"""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_study as study  # noqa: E402
from common import REPO, S  # noqa: E402

RESULT_FIELDS = ("termination", "turns", "valid_calls", "errors", "generated_tokens", "seconds", "submit_turn",
                 "reward")
SCORE_FIELDS = ("solved", "answer_parsed", "answer_correct", "placement_accuracy")
TERMINATIONS = ("terminal", "turn_limit", "generation_limit", "episode_timeout")


def read_shard(directory):
    """The results of one shard folder, cut down to the fields the tables use."""
    directory = Path(directory)
    shard = S.load_shard(directory)
    try:
        done = json.loads((directory / "done.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        done = {}
    results = {}
    for uid, result in shard["results"].items():
        slim = {field: result.get(field) for field in RESULT_FIELDS}
        score = result.get("score") or {}
        slim.update({field: score.get(field) for field in SCORE_FIELDS})
        slim["infra"] = S.is_infra(result)
        results[uid] = slim
    manifest = shard["manifest"]
    return {"name": directory.name, "run": shard["run"], "started_at": shard["started_at"],
            "finished_at": done.get("finished_at") or "", "exit_status": done.get("exit_status"),
            "gpu": manifest.get("gpu"), "job": manifest.get("slurm_job_id"), "host": manifest.get("host"),
            "results": results}


def shard_dirs(runs_dirs, folder):
    out = []
    for root in runs_dirs:
        path = Path(root) / folder
        if path.is_dir():
            out += [d for d in sorted(path.iterdir()) if (d / "attempts").is_dir()]
    return out


def puzzle_id(uid):
    """The puzzle behind a query: screenshot queries carry the text query's id with a -vision suffix."""
    return uid[: -len("-vision")] if uid.endswith("-vision") else uid


def load_set(data_dir, name):
    """{prompt_uid: {variant, size, band}} of a query file, in file order."""
    out = OrderedDict()
    with open(Path(data_dir) / name, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            query = row.get("query", row)
            case = query["murdoku_case"]
            scene = case["scene"]
            out[query["prompt_uid"]] = {"variant": case.get("variant") or "", "size": f"{scene['W']}x{scene['H']}",
                                        "band": case.get("target_band") or "unbanded"}
    return out


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_time(text):
    try:
        return datetime.fromisoformat((text or "").replace("Z", "+00:00"))
    except ValueError:
        return None


def gpu_models(gpu):
    """The GPU model names of a manifest's gpu field: one 'name, memory, driver' entry per GPU.

    A line "unknown" names no GPU: bench/run_shard.sh writes it when its GPU query fails, also after a GPU's line.
    """
    if not gpu:
        return []
    entries = gpu if isinstance(gpu, list) else str(gpu).splitlines()
    names = [str(entry).split(",")[0].strip() for entry in entries]
    return [name for name in names if name and name != "unknown"]


def count_run(shards, planned):
    """{uid: (counted result or None, attempts, valid attempts, index of the counted attempt, last attempt)}."""
    shards = sorted(shards, key=lambda s: (s["started_at"], s["name"]))
    counted = OrderedDict()
    for uid in planned:
        tries = [s["results"][uid] for s in shards if uid in s["results"]]
        valid = [(i, r) for i, r in enumerate(tries, 1) if not r["infra"]]
        first = valid[0] if valid else (None, None)
        disagree = len({bool(r["solved"]) for _, r in valid}) > 1
        counted[uid] = {"result": first[1], "attempt": first[0], "attempts": len(tries), "valid": len(valid),
                        "disagree": disagree, "last": tries[-1] if tries else None}
    return counted


def outcome(result):
    if result is None:
        return "no_result"
    if result["solved"]:
        return "solved"
    return "wrong" if result["submit_turn"] is not None else "no_submission"


def number(value, digits=None):
    if value is None:
        return ""
    return round(value, digits) if digits is not None else value


def rate_columns(solved, n):
    low, high = S.wilson(solved, n) if n else (0.0, 0.0)
    return [("solved", solved), ("solve_rate", round(solved / n, 4) if n else ""), ("ci_low", round(low, 4)),
            ("ci_high", round(high, 4))]


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else ""


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if rows:
            writer.writerow(list(rows[0]))
            writer.writerows([list(row.values()) for row in rows])


def repo_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", action="append", required=True,
                        help="folder that holds the run folders; repeat to read several")
    parser.add_argument("--data-dir", default=str(REPO / study.DATA))
    parser.add_argument("--out-dir", default=str(REPO / "results" / "bench"))
    parser.add_argument("--groups", default="all", help="comma-separated model groups to include, or 'all'")
    parser.add_argument("--jobs-csv", help="also write one row per shard folder here (names machines)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    groups = None if args.groups == "all" else set(args.groups.split(","))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = {name: load_set(args.data_dir, spec[2]) for name, spec in study.SETS.items()}
    lite = set(load_set(args.data_dir, study.LITE))
    partial = {}
    for key, (files, _) in study.PARTIAL.items():
        partial[key] = [uid for name in files for uid in load_set(args.data_dir, name)]

    episodes, runs, group_rows, jobs = [], [], [], []
    info = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for run, (label, params, group) in study.MODELS.items():
            if groups is not None and group not in groups:
                continue
            for set_name, (track, view, _, _) in study.SETS.items():
                dirs = shard_dirs(args.runs_dir, study.run_folder(run, set_name))
                if not dirs:
                    continue
                shards = list(pool.map(read_shard, dirs))
                wrong_run = {s["run"] for s in shards} - {study.run_folder(run, set_name)}
                if wrong_run:
                    raise SystemExit(f"{study.run_folder(run, set_name)}: shard manifests name {sorted(wrong_run)}")
                queries = sets[set_name]
                planned = partial.get((run, set_name), list(queries))
                counted = count_run(shards, planned)
                seen = {uid for s in shards for uid in s["results"]}
                info["results_outside_the_plan"] += len(seen - set(planned))

                rows = []
                for uid, c in counted.items():
                    r, q = c["result"], queries[uid]
                    info["several_valid_attempts"] += c["valid"] > 1
                    info["several_valid_attempts_that_disagree"] += c["disagree"]
                    if r is not None and bool(r["solved"]) != (r["reward"] == 1.0):
                        info["solved_differs_from_reward"] += 1
                    last = c["last"] or {}
                    rows.append(OrderedDict([
                        ("run", run), ("model", label), ("group", group), ("set", set_name), ("track", track),
                        ("view", view), ("prompt_uid", uid), ("puzzle", puzzle_id(uid)), ("variant", q["variant"]),
                        ("size", q["size"]), ("band", q["band"]), ("lite", int(puzzle_id(uid) in lite)),
                        ("outcome", outcome(r)), ("solved", int(bool(r and r["solved"]))),
                        ("termination", r["termination"] if r else (last.get("termination") or "missing")),
                        ("answered", int(r["answer_parsed"] is not None) if r else ""),
                        ("answer_correct", int(bool(r["answer_correct"])) if r else ""),
                        ("placement_accuracy", number(r["placement_accuracy"], 4) if r else ""),
                        ("submit_turn", number(r["submit_turn"]) if r else ""),
                        ("turns", number(r["turns"]) if r else ""),
                        ("valid_calls", number(r["valid_calls"]) if r else ""),
                        ("errors", number(r["errors"]) if r else ""),
                        ("generated_tokens", number(r["generated_tokens"]) if r else ""),
                        ("seconds", number(r["seconds"], 1) if r else ""),
                        ("attempts", c["attempts"]), ("valid_attempts", c["valid"]),
                        ("counted_attempt", c["attempt"] or ""),
                    ]))
                episodes += rows

                valid = [c["result"] for c in counted.values() if c["result"] is not None]
                solved = sum(row["solved"] for row in rows)
                ends = Counter(r["termination"] for r in valid)
                hours, unfinished, models = 0.0, 0, Counter()
                for s in shards:
                    start, end = parse_time(s["started_at"]), parse_time(s["finished_at"])
                    names = gpu_models(s["gpu"])
                    models.update(set(names))
                    if start and end:
                        hours += (end - start).total_seconds() / 3600 * max(1, len(names))
                    else:
                        unfinished += 1
                    jobs.append(OrderedDict([
                        ("run", run), ("set", set_name), ("shard", s["name"]), ("job", s["job"] or ""),
                        ("host", s["host"] or ""), ("gpu", "; ".join(names)), ("gpus", len(names)),
                        ("started_at", s["started_at"]), ("finished_at", s["finished_at"]),
                        ("hours", round((end - start).total_seconds() / 3600, 3) if start and end else ""),
                        ("exit_status", "" if s["exit_status"] is None else s["exit_status"]),
                        ("results", len(s["results"])),
                        ("valid_results", sum(not r["infra"] for r in s["results"].values())),
                    ]))
                runs.append(OrderedDict(
                    [("run", run), ("model", label), ("group", group), ("params_b", "" if params is None else params),
                     ("set", set_name), ("track", track), ("view", view), ("set_size", len(queries)),
                     ("planned", len(planned)), ("no_result", len(planned) - len(valid))]
                    + rate_columns(solved, len(planned))
                    + [("submitted", sum(r["submit_turn"] is not None for r in valid)),
                       ("answer_correct", sum(bool(r["answer_correct"]) for r in valid))]
                    + [(name, ends.get(name, 0)) for name in TERMINATIONS]
                    + [("other_terminations", sum(n for name, n in ends.items() if name not in TERMINATIONS)),
                       ("median_turns", median(r["turns"] for r in valid)),
                       ("median_generated_tokens", median(r["generated_tokens"] for r in valid)),
                       ("total_generated_tokens", sum(r["generated_tokens"] or 0 for r in valid)),
                       ("total_valid_calls", sum(r["valid_calls"] or 0 for r in valid)),
                       ("median_seconds", number(median(r["seconds"] for r in valid) or None, 1)),
                       ("shards", len(shards)),
                       ("counted_from_rerun", sum(1 for c in counted.values() if (c["attempt"] or 1) > 1)),
                       ("gpu", "; ".join(sorted(models))), ("job_hours", round(hours, 1)),
                       ("shards_without_end", unfinished)]))

                for kind in ("size", "band"):
                    by = OrderedDict()
                    for row in rows:
                        by.setdefault(row[kind], []).append(row["solved"])
                    order = sorted(by, key=S.size_order) if kind == "size" else sorted(by)
                    for key in order:
                        group_rows.append(OrderedDict(
                            [("run", run), ("set", set_name), ("kind", kind), ("group", key), ("n", len(by[key]))]
                            + rate_columns(sum(by[key]), len(by[key]))))
                print(f"{study.run_folder(run, set_name)}: {solved}/{len(planned)} solved, "
                      f"{len(planned) - len(valid)} without a result, {len(shards)} shard folders", flush=True)

    write_csv(out_dir / "episodes.csv", episodes)
    write_csv(out_dir / "runs.csv", runs)
    write_csv(out_dir / "groups.csv", group_rows)
    if args.jobs_csv:
        write_csv(args.jobs_csv, jobs)
    inputs = sorted({spec[2] for spec in study.SETS.values()} | {study.LITE})
    build = OrderedDict([
        ("generated_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
        ("repository_commit", repo_commit()), ("profile", study.PROFILE), ("groups", args.groups),
        ("counting_rule", study.RULE), ("runs", len(runs)), ("episodes", len(episodes)),
        ("consistency", {key: info.get(key, 0) for key in (
            "several_valid_attempts", "several_valid_attempts_that_disagree", "solved_differs_from_reward",
            "results_outside_the_plan")}),
        ("inputs_sha256", {name: sha256(Path(args.data_dir) / name) for name in inputs}),
    ])
    (out_dir / "build_info.json").write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(runs)} runs and {len(episodes)} episodes to {out_dir}")
    print("consistency:", json.dumps(build["consistency"]))


if __name__ == "__main__":
    main()
