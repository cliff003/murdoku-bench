#!/usr/bin/env python3
"""Check that this machine can run the benchmark, before any model is loaded.

Compares the Murdoku Lab and Agent Horizon checkouts and the three Python environments with env/,
and runs a probe in the real sandbox through Murdoku Lab's own tool class, so a tool runtime that
would fail every run_python call stops the job here instead of quietly lowering a model's score.

    python3 scripts/check_env.py [--strict] [--no-vllm] [--vision]

Settings come from the environment, then local.env at the repository root: MURDOKU_LAB, PYTHON,
TOOL_RUNTIME and VLLM, with the defaults of scripts/run_local.sh. --vision also checks the screenshot
track's rasterizer (KIT_NODE, KIT_RASTER_ROOT): it must render a fixture to the pinned size and fonts; and the
casebook renderer (KIT_CASEBOOK_LAB, KIT_CASEBOOK_PYTHON), which a job with KIT_FRAME_STYLE=casebook needs.

FAIL means runs would be wasted; WARN means they would run, but on other versions than the reported
runs, so the results may not be comparable. The exit status is 1 on any FAIL, or on any WARN with --strict.
scripts/run_local.sh runs this check at the start of every job.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_DIR = REPO / "env"

# What the sandbox mounts besides the runtime (long_horizon_rl/python_tool.py in Agent Horizon).
SANDBOX_MOUNTS = ("/usr", "/lib", "/lib64")

# What a model's first solver script imports: the scientific stack, and CP-SAT solving a real model.
PROBE = """
import numpy, ortools, pandas, scipy
from ortools.sat.python import cp_model
model = cp_model.CpModel()
x = model.new_int_var(0, 3, "x")
model.add(x == 2)
solver = cp_model.CpSolver()
solver.parameters.num_workers = 1
assert solver.solve(model) == cp_model.OPTIMAL and solver.value(x) == 2
print("sandbox ok", numpy.__version__, scipy.__version__, ortools.__version__)
"""

# Run by the grader's Python, so that the probe takes exactly the path of a model's tool call.
RUN_PROBE = """
import asyncio, json, sys
from murdoku_lab.environment.python import MurdokuPythonTool
print(json.dumps(asyncio.run(MurdokuPythonTool().run(code=sys.argv[1], timeout=120))))
"""

LIST_PACKAGES = """
import importlib.metadata as m, json
print(json.dumps({d.metadata["Name"]: d.version for d in m.distributions()}))
"""


def read_pins(path):
    pins = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            pins[key] = value
    return pins


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def read_lock(path):
    packages = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, separator, version = line.partition("==")
            if not separator:
                raise ValueError(f"{path}: not a name==version line: {line}")
            packages[normalize(name)] = version
    return packages


def compare_lock(locked, installed):
    """Differences from a lock file, one line each. Packages beyond the lock do not count."""
    have = {normalize(name): version for name, version in installed.items()}
    return [f"{name} {have.get(name, 'missing')} (locked: {version})"
            for name, version in sorted(locked.items()) if have.get(name) != version]


def tool_runtime_problem(runtime):
    """Why this directory cannot work as the sandbox's Python runtime, or None.

    The sandbox mounts the runtime and SANDBOX_MOUNTS, so its python must resolve to one of them. A virtual
    environment built on an interpreter anywhere else fails this; one built on the system's /usr Python passes,
    and the probe then decides whether it has the packages.
    """
    runtime = Path(runtime)
    python = runtime / "bin" / "python"
    if not python.exists():
        return f"{python} does not exist"
    target = python.resolve()
    if any(root in target.parents for root in (runtime.resolve(), *map(Path, SANDBOX_MOUNTS))):
        return None
    return f"{python} resolves to {target}, which the sandbox does not mount (a virtual environment usually does this)"


def load_settings(environ=None):
    """The settings of scripts/run_local.sh: environment first, then local.env, then defaults."""
    settings = {}
    local_env = REPO / "local.env"
    if local_env.exists():
        dump = subprocess.run(["bash", "-c", 'source "$1" >/dev/null && env -0', "bash", str(local_env)],
                              check=True, capture_output=True, text=True).stdout
        settings.update(item.split("=", 1) for item in dump.split("\0") if "=" in item)
    settings.update(os.environ if environ is None else environ)
    lab = settings.get("MURDOKU_LAB", "")
    settings.setdefault("VLLM", "vllm")
    if lab:
        settings.setdefault("PYTHON", f"{lab}/.venv/bin/python")
        settings.setdefault("TOOL_RUNTIME", f"{lab}/.tool-env")
    return settings


def run(command, **kwargs):
    return subprocess.run(command, capture_output=True, text=True, **kwargs)


def git_commit(path):
    result = run(["git", "-C", str(path), "rev-parse", "HEAD"])
    return result.stdout.strip() if result.returncode == 0 else "not a git checkout"


def packages_of(python):
    result = run([str(python), "-I", "-c", LIST_PACKAGES])
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-500:])
    return json.loads(result.stdout)


class Report:
    def __init__(self):
        self.failed = self.warned = 0

    def line(self, status, text):
        print(f"{status:<5} {text}", flush=True)

    def ok(self, text):
        self.line("ok", text)

    def warn(self, text):
        self.warned += 1
        self.line("WARN", text)

    def fail(self, text):
        self.failed += 1
        self.line("FAIL", text)

    def commit(self, label, path, expected):
        have = git_commit(path)
        if have == expected:
            self.ok(f"{label}: {path} at {expected[:7]}")
        else:
            self.warn(f"{label}: {path} is at {have}, the reported runs used {expected}")

    def packages(self, label, python, lock):
        try:
            differences = compare_lock(read_lock(lock), packages_of(python))
        except (OSError, RuntimeError, ValueError) as error:
            self.warn(f"{label}: could not list the packages of {python}: {error}")
            return
        if differences:
            shown = "; ".join(differences[:8]) + ("; ..." if len(differences) > 8 else "")
            self.warn(f"{label}: {len(differences)} packages differ from {Path(lock).name}: {shown}")
        else:
            self.ok(f"{label}: packages match {Path(lock).name}")


def check_sandbox(report, python, lab, runtime):
    problem = tool_runtime_problem(runtime)
    if problem:
        report.fail(f"tool runtime: {problem}; scripts/setup_env.sh builds a working one")
        return
    env = {**os.environ, "MURDOKU_TOOL_RUNTIME": str(runtime)}
    result = run([str(python), "-c", RUN_PROBE, PROBE], cwd=str(lab), env=env)
    if result.returncode != 0:
        report.fail(f"tool runtime: the probe could not run in the sandbox: {result.stderr.strip()[-800:]}")
        return
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    output = outcome.get("output") or ""
    if "sandbox ok" in output:
        report.ok(f"tool runtime: numpy, scipy and ortools work in the sandbox ({output.strip()})")
    else:
        report.fail(f"tool runtime: the probe failed in the sandbox: {str(outcome)[:800]}")


def check_rasterizer(report, settings):
    env = dict(os.environ)
    env.update({key: settings[key] for key in ("KIT_NODE", "KIT_RASTER_ROOT") if settings.get(key)})
    result = run([sys.executable, str(REPO / "vision" / "kit_raster.py"), "--selftest"], env=env)
    if result.returncode != 0:
        report.fail(f"rasterizer: {result.stderr.strip()[-500:]}; run scripts/setup_env.sh or set KIT_NODE and KIT_RASTER_ROOT")
    elif "cross_host_sha_mismatch" in result.stdout:
        report.ok("rasterizer: sizes, resvg and fonts match; the PNG bytes differ by platform only")
    else:
        report.ok("rasterizer: renders the fixture to the pinned bytes")


def check_casebook(report, settings, pins, required):
    """The second Murdoku Lab checkout that draws casebook frames (vision/casebook_frames.py).

    Required when the job draws casebook frames (KIT_FRAME_STYLE=casebook); otherwise checked only if set up.
    """
    lab = settings.get("KIT_CASEBOOK_LAB")
    if not lab:
        if required:
            report.fail("casebook renderer: KIT_CASEBOOK_LAB is not set, and this job draws casebook frames; "
                        "run scripts/setup_env.sh")
        return
    if not Path(lab).is_dir():
        report.fail(f"casebook renderer: KIT_CASEBOOK_LAB {lab} is not a directory")
        return
    report.commit("Murdoku Lab (casebook art)", lab, pins["MURDOKU_LAB_ART_COMMIT"])
    python = Path(settings.get("KIT_CASEBOOK_PYTHON") or Path(lab) / ".venv" / "bin" / "python")
    if not os.access(python, os.X_OK):
        report.fail(f"casebook renderer: {python} is not executable; run scripts/setup_env.sh")
    if not (Path(lab) / "node_modules" / "@resvg" / "resvg-js").is_dir():
        report.fail(f"casebook renderer: {lab}/node_modules has no @resvg/resvg-js; run scripts/setup_env.sh")
    elif os.access(python, os.X_OK):
        report.ok("casebook renderer: checkout, Python and resvg-js found")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strict", action="store_true", help="fail on version differences too")
    parser.add_argument("--no-vllm", action="store_true", help="skip the model server, for machines without one")
    parser.add_argument("--vision", action="store_true", help="also check the screenshot track's rasterizer")
    args = parser.parse_args(argv)

    settings = load_settings()
    pins = read_pins(ENV_DIR / "pins.env")
    report = Report()

    for tool, why in (("bwrap", "the model's Python tool runs in its sandbox"),
                      ("curl", "bench/run_shard.sh polls the model server with it"),
                      ("git", "manifests record the commits of the code")):
        if shutil.which(tool, path=settings.get("PATH")):
            report.ok(f"{tool}: found")
        else:
            report.fail(f"{tool}: not found; {why}")

    lab = settings.get("MURDOKU_LAB")
    if not lab or not Path(lab).is_dir():
        report.fail("MURDOKU_LAB: not set to a directory; run scripts/setup_env.sh or edit local.env")
    else:
        report.commit("Murdoku Lab", lab, pins["MURDOKU_LAB_COMMIT"])
        python = Path(settings["PYTHON"])
        if not os.access(python, os.X_OK):
            report.fail(f"grader environment: {python} is not executable; run scripts/setup_env.sh")
        else:
            located = run([str(python), "-c", "import long_horizon_rl; print(long_horizon_rl.__file__)"], cwd=lab)
            if located.returncode == 0:
                report.commit("Agent Horizon", Path(located.stdout.strip()).resolve().parents[1],
                              pins["AGENT_HORIZON_COMMIT"])
            else:
                report.fail(f"grader environment: {python} cannot import long_horizon_rl: "
                            f"{located.stderr.strip()[-300:]}")
            report.packages("grader environment", python, ENV_DIR / "lab.txt")
            check_sandbox(report, python, lab, settings["TOOL_RUNTIME"])
            if (Path(settings["TOOL_RUNTIME"]) / "bin" / "python").exists():
                report.packages("tool runtime", Path(settings["TOOL_RUNTIME"]) / "bin" / "python",
                                ENV_DIR / "tool.txt")

    if not args.no_vllm:
        vllm = shutil.which(settings["VLLM"], path=settings.get("PATH"))
        if vllm is None:
            report.fail(f"vLLM: executable '{settings['VLLM']}' not found; set VLLM in local.env")
        else:
            # The interpreter beside the executable, not an import of vllm: that takes minutes on a busy disk.
            server_python = Path(vllm).absolute().parent / "python"
            if server_python.exists():
                report.packages("vLLM environment", server_python, ENV_DIR / "vllm.txt")
            else:
                report.warn(f"vLLM: no Python beside {vllm}, so its version is unknown")

    if args.vision:
        check_rasterizer(report, settings)
        check_casebook(report, settings, pins, required=settings.get("KIT_FRAME_STYLE") == "casebook")

    print(f"{report.failed} failed, {report.warned} warnings")
    return 1 if report.failed or (args.strict and report.warned) else 0


if __name__ == "__main__":
    sys.exit(main())
