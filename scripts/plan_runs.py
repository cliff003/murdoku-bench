#!/usr/bin/env python3
"""Plan benchmark jobs: one env file per shard job, and the commands that run them.

Reads bench/models.json, picks runs and a profile, and writes one env file per job (one shard of
one run) into --jobs-dir. Then prints how to run each job, on this machine (default) or as a
Slurm job (--slurm). Nothing runs unless --submit is given with --slurm.

Run names have the form <run>.<profile>[.<set>][-smoke][-r<replicate>], for example
qwen3.5-4b-think.native or qwen3.8-27b-think.native.large-r2. Results of every shard of a run
land in runs/<run name>/ and are merged by run name (bench/summarize.py).

Examples:
    # smoke test of tier A on the 8-puzzle subset (15 turns and 60k tokens per puzzle)
    python scripts/plan_runs.py --shards-dir data/validation-s4 --tier A --smoke
    # the main set under the native profile, one job per shard
    python scripts/plan_runs.py --shards-dir data/validation-s4 --tier A,B --profile native
    # the same under the lab profile, as Slurm jobs (add your cluster's options)
    python scripts/plan_runs.py --shards-dir data/validation-s4 --tier A --profile lab --slurm \\
        --sbatch-arg=--partition=gpu --sbatch-arg=--account=myproject
    # the two large boards: four attempts per model, 600k-token cap, 12-hour jobs
    python scripts/plan_runs.py --input data/large/large.text.jsonl --set-name large \\
        --profile native --replicates 4 --gen-limit 600000 --hours 12 --runs qwen3.8-27b-think
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROFILE_KEYS = ("context", "clear_trigger", "clear_target", "turns", "tokens", "temperature", "top_p",
                "top_k", "min_p", "presence_penalty", "repetition_penalty", "preserve_thinking",
                "context_feedback", "request_timeout", "episode_timeout")


def load_spec(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    defaults = spec.get("defaults", {})
    runs = []
    for entry in spec["runs"]:
        run = dict(defaults)
        run.update(entry)
        runs.append(run)
    return runs, spec.get("profiles", {})


def select(runs, tiers, names):
    unknown = set(names) - {r["name"] for r in runs}
    if unknown:
        raise SystemExit(f"unknown run names: {sorted(unknown)}")
    chosen = [r for r in runs if (not tiers or r["tier"] in tiers) and (not names or r["name"] in names)]
    if not chosen:
        raise SystemExit("no runs selected")
    return chosen


def per_profile(value, profile_name, default):
    """A run setting that is either one value or a map from profile name to value."""
    if isinstance(value, dict):
        return value.get(profile_name, default)
    return default if value is None else value


def time_limit(run, profile_name, profile, smoke, override):
    """Hours for one job: --hours, else 2 for a smoke test, else the run's limit for this profile."""
    if override:
        return override
    if smoke:
        return 2
    default = profile.get("hours", 8)
    return int(per_profile(run.get("hours"), profile_name, default))


def env_values(run, profile_name, profile, args, run_name, shard, replicate):
    """The environment of one job, as bench/run_shard.sh reads it."""
    values = {
        "RUN_NAME": run_name,
        "PROFILE": profile_name,
        "MODEL": run["model"],
        "REVISION": run.get("revision", ""),
        "TOOL_PARSER": run["tool_parser"],
        "REASONING_PARSER": run.get("reasoning_parser", ""),
        "VLLM_ARGS": run.get("vllm_args", ""),
        "THINKING": bool(run.get("thinking")),
        "PARALLEL": run.get("parallel", 8),
        "GEN_LIMIT": args.gen_limit,
        "SEED": 42 + 1000 * (replicate - 1),
        "INPUT": str(shard),
    }
    values.update({key.upper(): profile[key] for key in PROFILE_KEYS})
    if args.smoke:
        values["TURNS"] = min(args.smoke_turns, int(profile["turns"]))
        values["GEN_LIMIT"] = min(args.smoke_gen_limit, args.gen_limit)
    return values


def env_lines(values):
    def text(value):
        if isinstance(value, bool):
            return "1" if value else "0"
        return str(value)

    return "".join(f"export {key}={shlex.quote(text(value))}\n" for key, value in values.items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=str(REPO / "bench" / "models.json"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--shards-dir", help="output directory of bench/make_shards.py")
    source.add_argument("--input", help="a single query JSONL to run as one shard, e.g. the large-board set")
    parser.add_argument("--set-name", default="", help="label added to run names, e.g. large")
    parser.add_argument("--profile", default="lab", help="interaction budget from models.json: lab, teacher or native")
    parser.add_argument("--tier", default="", help="comma-separated tiers to include, e.g. A or A,B")
    parser.add_argument("--runs", default="", help="comma-separated run names to include")
    parser.add_argument("--smoke", action="store_true", help="use smoke.jsonl from --shards-dir with a short budget")
    parser.add_argument("--smoke-turns", type=int, default=15)
    parser.add_argument("--smoke-gen-limit", type=int, default=60000,
                        help="generated tokens per puzzle in smoke tests, so long-turn profiles finish quickly")
    parser.add_argument("--replicates", type=int, default=1, help="independent attempts per puzzle, each with its own seed")
    parser.add_argument("--only-replicate", type=int, default=0,
                        help="plan only this replicate of --replicates (e.g. to rerun one replicate's failures)")
    parser.add_argument("--gen-limit", type=int, default=300000, help="generated tokens per puzzle")
    parser.add_argument("--hours", type=int, default=0, help="override the job time limit")
    parser.add_argument("--jobs-dir", default="jobs", help="where env files are written")
    parser.add_argument("--slurm", action="store_true", help="print sbatch commands instead of local ones")
    parser.add_argument("--sbatch-arg", action="append", default=[],
                        help="extra sbatch option for every job, e.g. --sbatch-arg=--partition=gpu (repeatable)")
    parser.add_argument("--sbatch-script", default=str(REPO / "scripts" / "slurm" / "run_shard.sbatch"))
    parser.add_argument("--submit", action="store_true", help="with --slurm: call sbatch for every job")
    args = parser.parse_args(argv)

    runs, profiles = load_spec(args.models)
    if args.profile not in profiles:
        raise SystemExit(f"unknown profile {args.profile!r}; models.json defines {sorted(profiles)}")
    profile = profiles[args.profile]
    tiers = {t for t in args.tier.split(",") if t}
    names = {n for n in args.runs.split(",") if n}
    chosen = select(runs, tiers, names)
    if args.submit and not args.slurm:
        raise SystemExit("--submit only applies with --slurm; local jobs run with the printed commands")

    if args.input:
        inputs = [Path(args.input).resolve()]
    else:
        shards_dir = Path(args.shards_dir).resolve()
        inputs = [shards_dir / "smoke.jsonl"] if args.smoke else sorted(shards_dir.glob("shard-*-of-*.jsonl"))
    missing = [p for p in inputs if not p.exists()]
    if not inputs or missing:
        raise SystemExit(f"input files not found: {missing or 'no shard files matched'}")
    if args.replicates < 1:
        raise SystemExit("--replicates must be positive")
    if args.only_replicate and not 1 <= args.only_replicate <= args.replicates:
        raise SystemExit("--only-replicate must be between 1 and --replicates")

    jobs_dir = Path(args.jobs_dir).resolve()
    jobs_dir.mkdir(parents=True, exist_ok=True)
    commands, gpu_hours = [], 0
    for run in chosen:
        if profile.get("thinking_only") and not run.get("thinking") and run["name"] not in names:
            print(f"# skipped {run['name']}: profile {args.profile} is for thinking runs (name it in --runs to force)")
            continue
        gpus = int(run.get("gpus", 1))
        memory = per_profile(run.get("gpu_memory_gb"), args.profile, 80)
        print(f"# {run['name']}: {gpus} GPU(s) with at least {memory} GB each")
        for replicate in range(1, args.replicates + 1):
            if args.only_replicate and replicate != args.only_replicate:
                continue
            base =".".join([run["name"], args.profile] + ([args.set_name] if args.set_name else []))
            run_name = base + ("-smoke" if args.smoke else "") + (f"-r{replicate}" if args.replicates > 1 else "")
            for shard in inputs:
                single = args.smoke or args.input
                label = run_name if single else f"{run_name}-{shard.stem.split('-of-')[0]}"
                env_file = jobs_dir / f"{label}.env"
                env_file.write_text(env_lines(env_values(run, args.profile, profile, args, run_name, shard, replicate)),
                                    encoding="utf-8")
                limit = time_limit(run, args.profile, profile, args.smoke, args.hours)
                gpu_hours += limit * gpus
                if args.slurm:
                    command = ["sbatch", f"--job-name=mb-{label}", f"--time={limit:02d}:00:00"]
                    if gpus != 1:
                        command.append(f"--gres=gpu:{gpus}")
                    command += args.sbatch_arg
                    command += [f"--export=ALL,ENV_FILE={env_file}", args.sbatch_script]
                else:
                    command = ["env", f"ENV_FILE={env_file}", "bash", str(REPO / "scripts" / "run_local.sh")]
                commands.append(command)

    for command in commands:
        print(shlex.join(command))
    print(f"# {len(commands)} jobs, at most {gpu_hours} GPU-hours if every job used its full time limit")
    if args.slurm:
        (REPO / "logs").mkdir(exist_ok=True)
        if not args.submit:
            print("# dry run: nothing submitted; add --submit to call sbatch, from the repository root")
            return
        for command in commands:
            result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=REPO)
            print(result.stdout.strip())


if __name__ == "__main__":
    main()
