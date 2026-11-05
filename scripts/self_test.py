#!/usr/bin/env python3
"""Run the whole benchmark path on the smoke subset without a GPU, against a scripted model server.

    python3 scripts/self_test.py [--data data] [--keep]

Plans one job with scripts/plan_runs.py and runs it with scripts/run_local.sh, so the planner, the
environment check, the shard runner, the episode wrapper, Murdoku Lab's harness and grader, the sandbox
and bench/summarize.py all do their real work; only the model is scripted (tests/fake_vllm.py). It then
checks the outcome: the tool ran in the sandbox on every puzzle, every correct submission was graded
as solved, and the two deliberately wrong ones were not.

Needs scripts/setup_env.sh (--no-vllm is enough) and scripts/prepare_sets.sh. It writes to a temporary
directory, which --keep leaves in place.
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(REPO / "data"), help="directory written by scripts/prepare_sets.sh")
    parser.add_argument("--keep", action="store_true", help="keep the temporary directory")
    args = parser.parse_args(argv)

    data = Path(args.data).resolve()
    smoke = data / "validation-s4" / "smoke.jsonl"
    if not smoke.exists():
        raise SystemExit(f"{smoke} not found; run scripts/prepare_sets.sh first")
    settings = check_env.load_settings()
    if not settings.get("MURDOKU_LAB"):
        raise SystemExit("MURDOKU_LAB is not set; run scripts/setup_env.sh or edit local.env")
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
        if args.keep:
            print(f"kept {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
