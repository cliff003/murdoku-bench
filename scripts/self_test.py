#!/usr/bin/env python3
"""Run the whole benchmark path on the smoke subset without a GPU, against a scripted model server.

    python3 scripts/self_test.py [--track all|text|vision] [--data data] [--keep]

The text track plans one job with scripts/plan_runs.py and runs it with scripts/run_local.sh, so the planner, the
environment check, the shard runner, the episode wrapper, Murdoku Lab's harness and grader, the sandbox
and bench/summarize.py all do their real work; only the model is scripted (tests/fake_vllm.py). It then
checks the outcome: the tool ran in the sandbox on every puzzle, every correct submission was graded
as solved, and the two deliberately wrong ones were not.

The vision track has two parts, about 5 minutes, with vision/tests/mock_vllm.py as the model server (it counts
image tokens by formula, and always answers correctly). First the commands of docs/testing.md, step 6: plan the
8-puzzle episodes and probe, run both with scripts/run_local.sh, grade the probe and run the acceptance check, which
must report complete execution and coverage and 8 puzzles solved. Then all of vision/tests under the grader's Python,
with Murdoku Lab importable: the tests that skip without it, and the end-to-end test, which includes runs that must
fail (a wrong token count, an HTTP 500, a wrong transcription).

Needs scripts/setup_env.sh (--no-vllm is enough) and scripts/prepare_sets.sh. It writes to a temporary
directory, which --keep leaves in place (text track).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))
import check_env  # noqa: E402
import fake_vllm  # noqa: E402

RUN = "qwen3.5-4b-think"
# The nine puzzles vision/tests use, in both views.
SMOKE_CASES = ("02bc0acba9a332f6", "0a77ca3141da1134", "0d7718d2f6161912", "1a381ce48cb9d2ca", "1b2ca4c3f9dfb780",
               "1d9e75b35bfe6318", "239dbb65d3c9d06d", "3ab77f3db998dc35", "992c206c4bf740b7")
SMOKE_UIDS = set(SMOKE_CASES) | {case + "-vision" for case in SMOKE_CASES}
PROFILE = "native"


def tool_outputs(events):
    for event in events:
        for observation in event.get("observations", []):
            yield observation


def check_attempts(attempts_dir, outcomes):
    """Problems with one shard's episode records, given what each puzzle's submission was meant to be."""
    problems = []
    for uid, outcome in sorted(outcomes.items()):
        path = Path(attempts_dir) / uid / f"{uid}.json"
        if not path.exists():
            problems.append(f"{uid}: no episode record")
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        result = record["result"]
        if result.get("termination") != "terminal":
            problems.append(f"{uid}: ended with {result.get('termination')}: {str(record['events'])[-400:]}")
            continue
        if result.get("execution_errors"):
            problems.append(f"{uid}: {result['execution_errors']} tool calls failed: {str(record['events'])[:800]}")
        if not any(fake_vllm.SANDBOX_MARKER in str(o.get("output", "")) for o in tool_outputs(record["events"])):
            problems.append(f"{uid}: the probe's output never came back from the sandbox")
        solved = bool((result.get("score") or {}).get("solved"))
        if solved != (outcome == "correct"):
            problems.append(f"{uid}: a submission meant to be {outcome} was graded solved={solved}")
    return problems


def check_summary(path, outcomes):
    """Problems with the summarizer's overall row for the run."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["group"] == "all"]
    if len(rows) != 1:
        return [f"{path}: expected one overall row, found {len(rows)}"]
    want_valid = len(outcomes)
    want_solved = sum(outcome == "correct" for outcome in outcomes.values())
    valid, solved = int(rows[0]["valid"]), int(rows[0]["solved"])
    if (valid, solved) != (want_valid, want_solved):
        return [f"{path}: {solved}/{valid} solved, expected {want_solved}/{want_valid}"]
    return []


def smoke_data(data, out):
    """The rows of the tests' 9 puzzles in both views, with copies of their images and the receipt."""
    rows = []
    with open(data / "hf" / "query_rollouts.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            query = json.loads(line).get("query", json.loads(line))
            if query.get("prompt_uid") in SMOKE_UIDS and query.get("split", "validation") == "validation":
                rows.append((query.get("murdoku_observation", "text") != "text", query["prompt_uid"], line))
    if len(rows) != len(SMOKE_UIDS):
        raise SystemExit(f"expected {len(SMOKE_UIDS)} rows of the tests' puzzles, found {len(rows)}")
    rows.sort()
    (out / "images").mkdir()
    shutil.copyfile(data / "hf" / "receipt.json", out / "receipt.json")
    with open(out / "validation.smoke9.both.jsonl", "w", encoding="utf-8") as handle:
        for _, _, line in rows:
            handle.write(line)
            query = json.loads(line).get("query", json.loads(line))
            for message in query["messages"]:
                for part in message["content"] if isinstance(message["content"], list) else []:
                    if part.get("type") == "image_url" and not part["image_url"]["url"].startswith("data:"):
                        url = part["image_url"]["url"]
                        shutil.copyfile(data / "hf" / url, out / url)


def documented_vision_path(data, settings):
    """docs/testing.md, step 6, against the mock server. Returns a list of problems."""
    smoke = data / "validation-vision-s4" / "smoke.jsonl"
    if not smoke.exists():
        raise SystemExit(f"{smoke} not found; run scripts/prepare_sets.sh first")
    work = Path(tempfile.mkdtemp(prefix="murdoku-bench-self-test-vision."))
    try:
        jobs, runs = work / "jobs", work / "runs"
        wrapper = work / "vllm"
        wrapper.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " "
                           + shlex.quote(str(REPO / "vision" / "tests" / "mock_vllm.py")) + ' "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
        plans = {"episodes": ("native", "vision_bench", f"{RUN}.native.vision-smoke"),
                 "probe": ("probe", "perception_probe", f"{RUN}.probe.vision-smoke")}
        shards = {}
        env = {key: value for key, value in os.environ.items() if key not in ("OUT", "PORT")}
        for name, (profile, module, run_name) in plans.items():
            print(f"vision track: {run_name}, through scripts/run_local.sh", flush=True)
            extra = ["--probe-permutation", str(data / "probe_permutation.json")] if name == "probe" else []
            subprocess.run([sys.executable, str(REPO / "scripts" / "plan_runs.py"),
                            "--shards-dir", str(data / "validation-vision-s4"), "--set-name", "vision",
                            "--profile", profile, "--bench-module", module, "--asset-root", str(data / "hf"),
                            "--runs", RUN, "--smoke", "--jobs-dir", str(jobs), *extra], check=True)
            job = jobs / f"{run_name}.env"
            with open(job, "a", encoding="utf-8") as handle:
                handle.write(f"export VLLM={shlex.quote(str(wrapper))}\n"
                             f"export RUNS_DIR={shlex.quote(str(runs))}\n"
                             f"export MOCK_QUERIES={shlex.quote(str(data / 'validation.vision.jsonl'))}\n"
                             f"export MOCK_ASSET_ROOT={shlex.quote(str(data / 'hf'))}\n"
                             "export KIT_IMAGE_TOKENS_SOURCE=formula\n")
            subprocess.run(["bash", str(REPO / "scripts" / "run_local.sh")], check=True,
                           env={**env, "ENV_FILE": str(job)})
            shards[name] = [str(path) for path in sorted((runs / run_name).iterdir())]
        report = [settings["PYTHON"], str(REPO / "vision" / "vision_report.py")]
        subprocess.run([*report, "grade-probe", *shards["probe"], "--queries", str(smoke),
                        "--out", str(work / "grades")], check=True, cwd=str(work))
        check = subprocess.run([*report, "check", *shards["probe"], *shards["episodes"], "--queries", str(smoke),
                                "--grades", str(work / "grades" / "grades.jsonl"), "--allow-formula-tokens",
                                "--out", str(work / "check.json")], cwd=str(work))
        result = json.loads((work / "check.json").read_text(encoding="utf-8"))
        problems = [f"{flag} is {result.get(flag)!r} (check exit status {check.returncode})"
                    for flag in ("execution_complete", "coverage_complete") if result.get(flag) is not True]
        subprocess.run([sys.executable, str(REPO / "bench" / "summarize.py"), *shards["episodes"],
                        "--queries", str(smoke), "--out", str(work / "summary")], check=True)
        with open(work / "summary" / "summary.csv", encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["group"] == "all"]
        if [(int(row["valid"]), int(row["solved"])) for row in rows] != [(8, 8)]:
            problems.append(f"the mock answers correctly, but the episodes scored {rows}")
        return problems
    finally:
        shutil.rmtree(work, ignore_errors=True)


def vision_track(data, settings):
    """The documented commands, then the mock end-to-end test. Returns the exit status."""
    problems = documented_vision_path(data, settings)
    if problems:
        print("vision track FAILED:")
        for problem in problems:
            print(" ", problem)
        return 1
    print("vision track: the commands of docs/testing.md gave complete execution and coverage, 8/8 solved", flush=True)
    work = Path(tempfile.mkdtemp(prefix="murdoku-bench-self-test-suite."))
    try:
        smoke_data(data, work)
        env = dict(os.environ)
        env.update({key: settings[key] for key in ("KIT_NODE", "KIT_RASTER_ROOT") if settings.get(key)})
        lab = settings["MURDOKU_LAB"]
        env.update(KIT_TEST_E2E="1", KIT_TEST_DATA=str(work), KIT_TEST_LAB_PATH=lab, PYTHONPATH=lab,
                   KIT_TEST_STDLIB_PYTHON=sys.executable, KIT_IMAGE_TOKENS_SOURCE="formula",
                   PYTHONDONTWRITEBYTECODE="1")
        print("vision track: all of vision/tests with Murdoku Lab, about 3 minutes", flush=True)
        result = subprocess.run([settings["PYTHON"], "-m", "unittest", "discover", "-s", "vision/tests"],
                                cwd=str(REPO), env=env)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("vision track " + ("passed" if result.returncode == 0 else "FAILED"), flush=True)
    return result.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", choices=("all", "text", "vision"), default="all", help="which path to run")
    parser.add_argument("--data", default=str(REPO / "data"), help="directory written by scripts/prepare_sets.sh")
    parser.add_argument("--keep", action="store_true", help="keep the temporary directory of the text track")
    args = parser.parse_args(argv)

    data = Path(args.data).resolve()
    settings = check_env.load_settings()
    if not settings.get("MURDOKU_LAB"):
        raise SystemExit("MURDOKU_LAB is not set; run scripts/setup_env.sh or edit local.env")
    status = 0
    if args.track in ("all", "text"):
        status = text_track(data, args.keep)
    if args.track in ("all", "vision") and status == 0:
        status = vision_track(data, settings)
    return status


def text_track(data, keep):
    """The scripted run described at the top of this file. Returns its exit status."""
    smoke = data / "validation-s4" / "smoke.jsonl"
    if not smoke.exists():
        raise SystemExit(f"{smoke} not found; run scripts/prepare_sets.sh first")
    outcomes = fake_vllm.planned_outcomes(q["prompt_uid"] for q in fake_vllm.load_queries(smoke))

    work = Path(tempfile.mkdtemp(prefix="murdoku-bench-self-test."))
    print(f"self-test directory: {work}", flush=True)
    try:
        jobs, runs = work / "jobs", work / "runs"
        subprocess.run([sys.executable, str(REPO / "scripts" / "plan_runs.py"),
                        "--shards-dir", str(data / "validation-s4"), "--profile", PROFILE, "--runs", RUN,
                        "--smoke", "--jobs-dir", str(jobs)], check=True)
        run_name = f"{RUN}.{PROFILE}-smoke"
        # scripts/run_local.sh sources the job's env file after local.env, so these win over it.
        job = jobs / f"{run_name}.env"
        with open(job, "a", encoding="utf-8") as handle:
            handle.write(f"export VLLM={shlex.quote(str(REPO / 'tests' / 'fake_vllm.py'))}\n"
                         f"export RUNS_DIR={shlex.quote(str(runs))}\n"
                         f"export FAKE_VLLM_QUERIES={shlex.quote(str(smoke))}\n")
        env = {key: value for key, value in os.environ.items() if key not in ("OUT", "PORT")}
        subprocess.run(["bash", str(REPO / "scripts" / "run_local.sh")], check=True, env={**env, "ENV_FILE": str(job)})

        shards = sorted((runs / run_name).iterdir())
        if len(shards) != 1:
            raise SystemExit(f"expected one shard directory in {runs / run_name}, found {len(shards)}")
        subprocess.run([sys.executable, str(REPO / "bench" / "summarize.py"), str(shards[0]),
                        "--queries", str(smoke), "--out", str(work / "summary")], check=True)

        problems = check_attempts(shards[0] / "attempts", outcomes)
        problems += check_summary(work / "summary" / "summary.csv", outcomes)
        if problems:
            print("self-test FAILED:")
            for problem in problems:
                print(" ", problem)
            return 1
        print(f"self-test passed: {sum(o == 'correct' for o in outcomes.values())} correct submissions solved, "
              f"{sum(o != 'correct' for o in outcomes.values())} wrong ones rejected, "
              f"the sandbox ran on all {len(outcomes)} puzzles")
        return 0
    finally:
        if keep:
            print(f"kept {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
