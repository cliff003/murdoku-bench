#!/usr/bin/env python3
"""Run Murdoku Lab's tool benchmark one puzzle at a time, with a wall-clock limit per episode.

Murdoku Lab's native harness (murdoku_lab.evaluation.tools) limits turns, tokens per turn,
generated tokens per puzzle and each model request, but not an episode's total time. Agent
Horizon adds that limit around the harness:

- its teacher collection (examples/murdoku/scripts/collect_murdoku_teacher.py) runs every puzzle
  as its own harness call with --parallel 1 inside asyncio.wait_for;
- its RL evaluation (examples/murdoku/scripts/evaluate_murdoku_native.py) stops an episode after
  2 hours.

This wrapper does the same: PARALLEL workers share one model server, and each worker runs one
puzzle at a time. When a puzzle runs out of time, its harness call is cancelled (the harness
closes the environment in a finally block). The puzzle is recorded with termination
"episode_timeout" and reward 0: a model failure, counted in every rate. Any other exception is
recorded as an infrastructure failure (reward None), which the summarizer excludes and reruns.

Each puzzle gets its own directory, OUT/<prompt_uid>/, holding the harness outputs
(<prompt_uid>.json, the partial transcript, the workspace export) and query.jsonl.

A run whose models.json entry names a "request_filter" (request_filters.py) gets it installed
before the harness starts; episodes.json records which one ran.

--tool-exit observation (the native-v2 profiles): when the model's own code makes the isolated Python
process exit (Agent Horizon's python_tool raises RuntimeError("isolated Python tool exited: ...")), the
harness would end the episode as request_or_environment_failure, an infrastructure failure. With this
option the error goes back to the model as the tool's result ({"error": ..., "output": "", "done": False},
the shape of the tool's own timeout and memory-error results) and the episode continues; every
run_python call starts a new process anyway. Only this exception is caught; episodes.json counts the
exits per puzzle.

Claude runs (anthropic_filter.py): when Claude declines a request, the filter raises an error that
starts with anthropic_filter.REFUSAL_PREFIX, and the harness records the episode as a request
failure. This wrapper then recasts it as a model failure: termination "refusal", reward 0 and no
score, like an episode timeout. It is counted in every rate, listed under its own termination, and
not rerun. Only <uid>.json changes, which is what summarize.py reads; the harness's own
summary.json in the puzzle's directory still counts the request failure.

Usage, from the Murdoku Lab checkout:
    python /path/to/murdoku-bench/bench/run_episodes.py --input shard.jsonl --out OUT/attempts \\
        --parallel 8 --episode-timeout 7200 -- --endpoint OUT/endpoint.json --turns 50 --tokens 81920 ...
Everything after "--" goes to the harness unchanged, except --input, --out and --parallel,
which this wrapper sets.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import importlib
import json
import sys
import time
from pathlib import Path

import anthropic_filter
import request_filters

RESERVED = ("--input", "--out", "--parallel")
TOOL_EXIT_PREFIX = "isolated Python tool exited"
TOOL_EXIT_MODES = ("", "observation")
_PUZZLE = contextvars.ContextVar("run_episodes_puzzle", default=None)
TOOL_EXITS = {}


def tool_exit_as_observation():
    """Return a Python tool exit to the model as the tool's result instead of ending the episode.

    Patches the name murdoku_lab.environment.tools.run_python (the environment calls it by that name),
    in this process only; idempotent.
    """
    import murdoku_lab.environment.tools as environment_tools

    original = getattr(environment_tools.run_python, "_bench_original", environment_tools.run_python)

    async def run_python(*args, **kwargs):
        try:
            return await original(*args, **kwargs)
        except RuntimeError as exc:
            if not str(exc).startswith(TOOL_EXIT_PREFIX):
                raise
            uid = _PUZZLE.get()
            TOOL_EXITS[uid] = TOOL_EXITS.get(uid, 0) + 1
            return {"error": str(exc), "output": "", "done": False}

    run_python._bench_original = original
    environment_tools.run_python = run_python
    return original


def load_records(path):
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    uids = [r.get("query", r)["prompt_uid"] for r in records]
    if len(set(uids)) != len(uids):
        raise SystemExit("duplicate prompt_uid values in the input")
    return records


def write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def timeout_record(uid, directory, seconds, limit):
    """A result for an episode that ran out of time, built from its partial transcript."""
    partial = {}
    partial_path = directory / f"{uid}.partial.json"
    if partial_path.exists():
        try:
            partial = json.loads(partial_path.read_text())
        except (OSError, ValueError):
            partial = {}
    events = partial.get("events", [])
    return {
        "result": {
            "case_id": uid,
            "reward": 0.0,
            "training_reward": 0.0,
            "termination": "episode_timeout",
            "turns": len(events),
            "generated_tokens": partial.get("generated_tokens", 0),
            "seconds": seconds,
            "episode_timeout_seconds": limit,
            "score": None,
            "submit_turn": None,
        },
        "events": events,
        "context_events": partial.get("context_events", []),
    }


def mark_refusal(path):
    """Recast the harness's failure record of an episode Claude declined as a model failure.

    Returns whether the record was such an episode (see the module notes)."""
    if not path.exists():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    result = record.get("result") or {}
    declined = any(str(event.get("error", "")).startswith(anthropic_filter.REFUSAL_PREFIX)
                   for event in record.get("events", []))
    if result.get("termination") != "request_or_environment_failure" or not declined:
        return False
    result = dict(result, termination="refusal", reward=0.0, training_reward=0.0, score=None, submit_turn=None)
    write_json(path, dict(record, result=result))
    return True


def failure_record(uid, seconds, error):
    return {
        "result": {
            "case_id": uid,
            "reward": None,
            "training_reward": None,
            "termination": "request_or_environment_failure",
            "turns": 0,
            "generated_tokens": 0,
            "seconds": seconds,
            "score": None,
            "submit_turn": None,
            "error": error[:2000],
        },
        "events": [],
    }


async def run_all(bench, records, out, parallel, episode_timeout, bench_args, log=print):
    queue = asyncio.Queue()
    for record in records:
        queue.put_nowait(record)
    counts = {"finished": 0, "episode_timeout": 0, "error": 0}

    async def worker():
        while not queue.empty():
            record = queue.get_nowait()
            uid = record.get("query", record)["prompt_uid"]
            directory = out / uid
            directory.mkdir(parents=True)
            query_path = directory / "query.jsonl"
            query_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            namespace = bench.p.parse_args(
                ["--input", str(query_path), "--out", str(directory), "--parallel", "1"] + bench_args
            )
            if episode_timeout:
                namespace.request_timeout = max(1, min(int(namespace.request_timeout), int(episode_timeout)))
            _PUZZLE.set(uid)  # each worker is its own task, so this names the puzzle for the tool-exit counter
            start = time.monotonic()
            try:
                await asyncio.wait_for(bench.main(namespace), timeout=episode_timeout or None)
                if mark_refusal(directory / f"{uid}.json"):
                    counts["refusal"] = counts.get("refusal", 0) + 1
                    status = "refusal"
                else:
                    counts["finished"] += 1
                    status = "finished"
            except asyncio.TimeoutError:
                write_json(directory / f"{uid}.json",
                           timeout_record(uid, directory, time.monotonic() - start, episode_timeout))
                counts["episode_timeout"] += 1
                status = "episode_timeout"
            except Exception as exc:  # the harness failed, not the model
                if not (directory / f"{uid}.json").exists():
                    write_json(directory / f"{uid}.json",
                               failure_record(uid, time.monotonic() - start, repr(exc)))
                counts["error"] += 1
                status = f"error: {exc!r}"[:200]
            log(f"[run_episodes] {uid} {status} after {time.monotonic() - start:.0f}s")

    await asyncio.gather(*(worker() for _ in range(max(1, min(parallel, len(records))))))
    return counts


def install_request_filter(name):
    request_filters.install(name)
    print(f"[run_episodes] request filter {name}: " + request_filters.FILTERS[name].__doc__.splitlines()[0])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        split = argv.index("--")
        own, bench_args = argv[:split], argv[split + 1:]
    else:
        own, bench_args = argv, []
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True, help="new directory; one subdirectory per puzzle")
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--episode-timeout", type=float, default=0, help="seconds per puzzle; 0 means no limit")
    parser.add_argument("--bench-module", default="murdoku_lab.evaluation.tools",
                        help="module providing the harness parser p and coroutine main(args)")
    parser.add_argument("--tool-exit", default="", choices=TOOL_EXIT_MODES,
                        help="observation: a Python tool exit is returned to the model and the episode goes on "
                             "(default: the harness ends the episode as an infrastructure failure)")
    args = parser.parse_args(own)
    clash = [flag for flag in bench_args if flag.split("=")[0] in RESERVED]
    if clash:
        raise SystemExit(f"{clash} are set by run_episodes.py; remove them after '--'")

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; every run needs a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    # The screenshot track's modules (vision_bench, perception_probe, ...) live in vision/.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
    request_filter = request_filters.selected()
    # A filter that answers by itself (the Claude API) goes beneath the bench module's own urlopen wrapper, so that
    # wrapper (vision_bench's request log) still sees every request. A filter that rewrites requests stays outermost.
    answering = request_filter in request_filters.ANSWERING
    if answering:
        install_request_filter(request_filter)
    bench = importlib.import_module(args.bench_module)
    if request_filter and not answering:
        install_request_filter(request_filter)
    if args.tool_exit == "observation":
        tool_exit_as_observation()
        print("[run_episodes] Python tool exits are returned to the model as tool results")
    records = load_records(args.input)
    started = time.time()
    counts = asyncio.run(run_all(bench, records, out, args.parallel, args.episode_timeout, bench_args))
    summary = {
        "puzzles": len(records),
        "episode_timeout_seconds": args.episode_timeout,
        "parallel": args.parallel,
        "wall_seconds": time.time() - started,
        **counts,
    }
    if request_filter:
        summary["request_filter"] = request_filter
    if args.tool_exit:
        summary["tool_exit"] = args.tool_exit
        summary["tool_exits"] = dict(sorted((uid, n) for uid, n in TOOL_EXITS.items() if uid))
    write_json(out / "episodes.json", summary)
    print("[run_episodes] " + json.dumps(summary))


if __name__ == "__main__":
    main()
