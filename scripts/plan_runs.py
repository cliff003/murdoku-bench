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
    # screenshot episodes (docs/vision.md): vision rows, native profile, vision_bench
    python scripts/plan_runs.py --shards-dir data/validation-vision-s4 --set-name vision106 --profile native \\
        --bench-module vision_bench --asset-root data/hf --runs qwen3.5-4b-think
    # the perception probe of the same puzzles: probe profile, one request per group
    python scripts/plan_runs.py --input data/validation.vision.jsonl --set-name vision106 --profile probe \\
        --bench-module perception_probe --asset-root data/hf --runs qwen3.5-4b-think
    # Murdoku Bench v2 (docs/protocol.md): the main test as text, and its casebook screenshots
    python scripts/plan_runs.py --shards-dir data/v2/v2test-s16 --set-name v2test --profile native-v2 \\
        --runs qwen3.5-4b-think
    python scripts/plan_runs.py --shards-dir data/v2/v2lite.vision-casebook-s4 --set-name v2lite-vision-casebook \\
        --profile native-v2 --bench-module vision_bench --frame-style casebook --asset-root data/v2/casebook \\
        --runs qwen3.5-4b-think

Screenshot sets are checked before anything is written: vision rows need --asset-root and a set name
containing "vision" (and only vision rows may carry it), "vxt" sets hold only text rows ending in -vxt,
vision_bench runs under the native or native-v2 profile with frames in the style of the rows' published
images (--frame-style), and perception_probe exactly under the probe profile.

Under a profile whose "sampling" is "official" (native-v2, native-v2-t100), every run samples with its own
"sampling" entry of models.json, and a run without one is refused.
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
BENCH_MODULES = ("", "vision_bench", "perception_probe")
# Profiles whose "sampling" is "official" take these values from each run's own "sampling" entry.
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
# Profiles that screenshot episodes (vision_bench) may run under.
VISION_PROFILES = ("native", "native-v2")
# In-episode frame styles of vision_bench; a screenshot row's published image is images/<case>-<style>.png.
FRAME_STYLES = ("fluent", "casebook")
# Perception-probe groups (docs/vision.md) and their short aliases.
PROBE_GROUPS = ("V-off", "V2-off", "V-on", "T-off", "S-off", "N-off", "VF-off")
PROBE_ALIASES = {"V": "V-off", "V2": "V2-off", "T": "T-off", "S": "S-off", "N": "N-off", "VF": "VF-off"}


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


def input_rows(inputs):
    """Every query of the selected input files, as query dicts (the "query" part of a row)."""
    rows = []
    for path in inputs:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rows.append(row.get("query", row))
    return rows


def image_urls(query):
    """The image references in a query's messages, data URLs included."""
    urls = []
    for message in query.get("messages") or []:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                image = part.get("image_url")
                urls.append(image.get("url", "") if isinstance(image, dict) else str(image))
    return urls


def probe_groups(text, where):
    """Canonical, de-duplicated group names of a comma-separated list; aliases such as V are accepted."""
    groups = []
    for name in (n.strip() for n in text.split(",")):
        if not name:
            continue
        name = PROBE_ALIASES.get(name, name)
        if name not in PROBE_GROUPS:
            raise SystemExit(f"{where}: unknown probe group {name!r}; known: {', '.join(PROBE_GROUPS)} "
                             f"(aliases {', '.join(PROBE_ALIASES)})")
        if name not in groups:
            groups.append(name)
    if not groups:
        raise SystemExit(f"{where}: no probe groups given")
    return groups


def check_inputs(args, rows, asset_root):
    """Stop before writing anything when the rows do not fit the set name, profile or module.

    A vision set named like a text run, or a vision row run without its images, would
    produce results that look valid and are not.
    """
    def uids(selected):
        listed = [q.get("prompt_uid") for q in selected]
        return ", ".join(map(str, listed[:5])) + (f" and {len(listed) - 5} more" if len(listed) > 5 else "")

    vision = [q for q in rows if q.get("murdoku_observation", "text") == "vision"]
    set_name = args.set_name
    # 1. Vision rows need the asset root, and every local image must be under it.
    if vision and asset_root is None:
        raise SystemExit(f"{len(vision)} vision rows (e.g. {uids(vision)}) need --asset-root, "
                         "the directory that holds images/")
    if vision:
        missing = []
        for query in vision:
            for url in image_urls(query):
                if url.startswith("data:"):
                    continue
                image = (asset_root / url).resolve()
                if asset_root not in image.parents or not image.is_file():
                    missing.append(url)
        if missing:
            raise SystemExit(f"{len(missing)} image references are missing under {asset_root}: {missing[:5]}")
    # 2. Vision sets hold only vision rows, and vision rows only run under a vision set name.
    if "vision" in set_name:
        wrong = [q for q in rows if q.get("murdoku_observation", "text") != "vision"
                 or "-vision" not in str(q.get("prompt_uid", ""))]
        if wrong:
            raise SystemExit(f"--set-name {set_name!r} contains 'vision', but {len(wrong)} rows are not vision rows "
                             f"with '-vision' in the uid: {uids(wrong)} (make_shards.py --observation vision?)")
    elif vision:
        raise SystemExit(f"{len(vision)} vision rows (e.g. {uids(vision)}) need a --set-name containing 'vision', "
                         "so their results are never named like text runs")
    # 3. VX-T sets hold only image-free text rows whose uids end in -vxt, and only they carry -vxt rows.
    vxt = [q for q in rows if str(q.get("prompt_uid", "")).endswith("-vxt")]
    if "vxt" in set_name:
        wrong = [q for q in rows if q.get("murdoku_observation", "text") != "text"
                 or not str(q.get("prompt_uid", "")).endswith("-vxt") or image_urls(q)]
        if wrong:
            raise SystemExit(f"--set-name {set_name!r} contains 'vxt', but {len(wrong)} rows are not image-free "
                             f"text rows ending in -vxt: {uids(wrong)}")
    elif vxt:
        raise SystemExit(f"{len(vxt)} rows end in -vxt (e.g. {uids(vxt)}); their --set-name must contain 'vxt'")
    # 4. Full-observation (S2) sets are kept apart from board-only (S1) sets.
    full = [q for q in rows if "-full" in str(q.get("prompt_uid", "")) or q.get("murdoku_view") == "full"]
    if "full" in set_name:
        wrong = [q for q in rows if "-vision-full" not in str(q.get("prompt_uid", ""))
                 or q.get("murdoku_view") != "full"]
        if wrong:
            raise SystemExit(f"--set-name {set_name!r} contains 'full', but {len(wrong)} rows are not "
                             f"-vision-full rows with murdoku_view 'full': {uids(wrong)}")
    elif full:
        raise SystemExit(f"{len(full)} full-observation rows (e.g. {uids(full)}) need a --set-name containing 'full'")
    # 5. The kit modules run vision rows only, each under its own profile.
    if args.bench_module == "vision_bench" and args.profile not in VISION_PROFILES:
        raise SystemExit(f"--bench-module vision_bench runs under --profile {' or '.join(VISION_PROFILES)}, "
                         f"not {args.profile}")
    if (args.bench_module == "perception_probe") != (args.profile == "probe"):
        raise SystemExit("--bench-module perception_probe and --profile probe go together "
                         f"(got --bench-module {args.bench_module or '(none)'} with --profile {args.profile})")
    if args.bench_module and len(vision) != len(rows):
        text = [q for q in rows if q.get("murdoku_observation", "text") != "vision"]
        raise SystemExit(f"--bench-module {args.bench_module} runs vision rows only; "
                         f"{len(text)} rows are not: {uids(text)}")
    # 6. ... and vision rows run only under a kit module: the plain harness would render art-style
    # frames through the lab's node call, with no preflight, frame audit or /tokenize log.
    if vision and not args.bench_module and not args.plain_harness:
        raise SystemExit(f"{len(vision)} vision rows (e.g. {uids(vision)}) need --bench-module vision_bench "
                         "(episodes) or perception_probe (probe); --plain-harness runs them through "
                         "murdoku_lab.evaluation.tools on purpose")
    # 7. Frames are drawn in the style of the rows' published images: with --frame-style every image must be named
    # for it, and without it casebook rows are refused, so they never get fluent frames by default.
    if args.frame_style and args.bench_module != "vision_bench":
        raise SystemExit("--frame-style only applies with --bench-module vision_bench")
    if vision and args.bench_module == "vision_bench":
        files = {id(q): [url for url in image_urls(q) if not url.startswith("data:")] for q in vision}
        if args.frame_style:
            suffix = f"-{args.frame_style}.png"
            wrong = [q for q in vision if any(not url.endswith(suffix) for url in files[id(q)])]
            if wrong:
                raise SystemExit(f"{len(wrong)} vision rows (e.g. {uids(wrong)}) have no {args.frame_style} image "
                                 f"(images/<case>{suffix}); pass the --frame-style of their published images")
        else:
            casebook = [q for q in vision if any(url.endswith("-casebook.png") for url in files[id(q)])]
            if casebook:
                raise SystemExit(f"{len(casebook)} vision rows (e.g. {uids(casebook)}) have casebook images; "
                                 "plan them with --frame-style casebook")


def official_sampling(run, profile_name, vision):
    """(values, source, url) of the run's own sampling entry, for a profile whose "sampling" is "official".

    A screenshot run applies the entry's "vision" overrides. A run without an entry cannot be planned under such
    a profile: the neutral values in the profile are never used silently.
    """
    spec = run.get("sampling")
    if not isinstance(spec, dict):
        raise SystemExit(f"{run['name']}: profile {profile_name} samples with each run's official values, and "
                         "models.json has no 'sampling' entry for this run")
    missing = [key for key in SAMPLING_KEYS if key not in spec]
    if missing:
        raise SystemExit(f"{run['name']}: its 'sampling' entry lacks {', '.join(missing)}")
    values = {key: spec[key] for key in SAMPLING_KEYS}
    source = spec.get("source", "")
    override = spec.get("vision") if vision else None
    if override:
        unknown = sorted(set(override) - set(SAMPLING_KEYS) - {"source"})
        if unknown:
            raise SystemExit(f"{run['name']}: unknown keys in its 'sampling.vision' entry: {', '.join(unknown)}")
        values.update({key: value for key, value in override.items() if key in SAMPLING_KEYS})
        source = override.get("source", source)
    return values, source, spec.get("url", "")


def env_values(run, profile_name, profile, args, run_name, shard, replicate, screenshot=None):
    """The environment of one job, as bench/run_shard.sh reads it."""
    vllm_args = run.get("vllm_args", "")
    if args.bench_module and run.get("vision_vllm_args"):
        vllm_args = " ".join(part for part in (vllm_args, run["vision_vllm_args"]) if part)
    values = {
        "RUN_NAME": run_name,
        "PROFILE": profile_name,
        "MODEL": run["model"],
        "REVISION": run.get("revision", ""),
        "TOOL_PARSER": run["tool_parser"],
        "REASONING_PARSER": run.get("reasoning_parser", ""),
        "VLLM_ARGS": vllm_args,
        "THINKING": bool(run.get("thinking")),
        "PARALLEL": run.get("parallel", 8),
        "GEN_LIMIT": args.gen_limit,
        "SEED": 42 + 1000 * (replicate - 1),
        "INPUT": str(shard),
    }
    values.update({key.upper(): profile[key] for key in PROFILE_KEYS})
    # Keys of the v2 profiles come after the profile keys and only when the profile sets them, so the env files
    # of the other profiles stay as they were.
    if profile.get("sampling") == "official":
        sampled, source, url = official_sampling(run, profile_name, vision=args.bench_module == "vision_bench")
        values.update({key.upper(): value for key, value in sampled.items()})
        values["SAMPLING_SOURCE"] = source
        values["SAMPLING_URL"] = url
    if profile.get("tool_exit"):
        values["TOOL_EXIT"] = profile["tool_exit"]
    if args.smoke:
        values["TURNS"] = min(args.smoke_turns, int(profile["turns"]))
        values["GEN_LIMIT"] = min(args.smoke_gen_limit, args.gen_limit)
    values.update(screenshot or {})  # added only when set, so text-run env files stay as they are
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
    parser.add_argument("--asset-root", default="",
                        help="directory holding the images/ that vision rows reference (data/hf); required for them")
    parser.add_argument("--bench-module", default="", choices=BENCH_MODULES,
                        help="screenshot module run instead of the lab harness: vision_bench (episodes, "
                             "--profile native) or perception_probe (--profile probe)")
    parser.add_argument("--frame-style", default="", choices=("",) + FRAME_STYLES,
                        help="vision_bench only: the style of the in-episode board frames, which must be the style "
                             "of the rows' published images (images/<case>-<style>.png); default fluent")
    parser.add_argument("--plain-harness", action="store_true",
                        help="allow vision rows without --bench-module (murdoku_lab.evaluation.tools as is: "
                             "no preflight, frame audit or token log)")
    parser.add_argument("--probe-groups", default="",
                        help="perception_probe only: comma-separated groups, e.g. V-off,T-off; default: the "
                             "run's probe_groups, else the profile's, plus VF-off with --probe-full-dir")
    parser.add_argument("--probe-permutation", default=None,
                        help="perception_probe only: probe_permutation.json from vision_prep.py data, used by "
                             "S-off (default: data/probe_permutation.json)")
    parser.add_argument("--probe-full-dir", default="",
                        help="perception_probe only: full-observation asset root; enables VF-off")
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

    asset_root = None
    if args.asset_root:
        asset_root = Path(args.asset_root).resolve()
        if not (asset_root / "images").is_dir():
            raise SystemExit(f"--asset-root {asset_root} has no images/ directory")
    check_inputs(args, input_rows(inputs), asset_root)
    # Probe settings belong to probe runs.
    probe_flags = [flag for flag, value in (("--probe-groups", args.probe_groups),
                                            ("--probe-permutation", args.probe_permutation),
                                            ("--probe-full-dir", args.probe_full_dir)) if value]
    if probe_flags and args.bench_module != "perception_probe":
        raise SystemExit(f"{', '.join(probe_flags)} only apply with --bench-module perception_probe")
    full_dir = ""
    if args.probe_full_dir:
        full_dir = str(Path(args.probe_full_dir).resolve())
        if not Path(full_dir).is_dir():
            raise SystemExit(f"--probe-full-dir {full_dir} is not a directory")
    permutation = Path(args.probe_permutation or REPO / "data" / "probe_permutation.json").resolve()
    explicit_groups = probe_groups(args.probe_groups, "--probe-groups") if args.probe_groups else None

    def groups_for(run):
        """The run's PROBE_GROUPS value, checked; empty when the run is not a probe run."""
        if args.bench_module != "perception_probe":
            return ""
        if explicit_groups:
            groups = explicit_groups
        else:
            text = run.get("probe_groups") or profile.get("probe_groups") or ""
            groups = probe_groups(text, f"{run['name']} probe_groups") if text else []
            if full_dir and "VF-off" not in groups:
                groups = groups + ["VF-off"]
            if not groups:
                raise SystemExit(f"{run['name']}: no probe groups; give --probe-groups or set probe_groups "
                                 f"in models.json")
        if "VF-off" in groups and not full_dir:
            raise SystemExit(f"{run['name']}: probe group VF-off needs --probe-full-dir")
        if "S-off" in groups and not permutation.is_file():
            raise SystemExit(f"{run['name']}: probe group S-off needs {permutation}; run "
                             "scripts/prepare_sets.sh first or pass --probe-permutation")
        return ",".join(groups)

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
        groups = groups_for(run)
        screenshot = {
            "ASSET_ROOT": str(asset_root) if asset_root else "",
            "BENCH_MODULE": args.bench_module,
            "PROBE_GROUPS": groups,
            "PROBE_PERMUTATION": str(permutation) if "S-off" in groups.split(",") else "",
            "PROBE_FULL_DIR": full_dir if groups else "",
            "KIT_FRAME_STYLE": args.frame_style,
        }
        screenshot = {key: value for key, value in screenshot.items() if value}
        for replicate in range(1, args.replicates + 1):
            if args.only_replicate and replicate != args.only_replicate:
                continue
            base =".".join([run["name"], args.profile] + ([args.set_name] if args.set_name else []))
            run_name = base + ("-smoke" if args.smoke else "") + (f"-r{replicate}" if args.replicates > 1 else "")
            for shard in inputs:
                single = args.smoke or args.input
                label = run_name if single else f"{run_name}-{shard.stem.split('-of-')[0]}"
                env_file = jobs_dir / f"{label}.env"
                env_file.write_text(env_lines(env_values(run, args.profile, profile, args, run_name, shard, replicate,
                                                         screenshot)),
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
