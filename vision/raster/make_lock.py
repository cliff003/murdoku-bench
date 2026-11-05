#!/usr/bin/env python3
"""Derive this directory's package-lock.json from Murdoku Lab's lock file, without any network access.

Murdoku Lab pins @resvg/resvg-js 2.6.2 as a dev dependency (package-lock.json of commit 52f85f1).
This raster package needs exactly those 13 @resvg entries (the loader and its 12 prebuilt
platform binaries) as a regular dependency. This script copies
them verbatim (version, resolved, integrity, cpu, os, optional, license, engines, ...) and drops
only "dev": true, so `npm ci` installs byte-identical packages to the lab's.

Usage:
    python3 make_lock.py LAB_CHECKOUT/package-lock.json            # writes ./package-lock.json
    python3 make_lock.py LAB_CHECKOUT/package-lock.json --check    # exit 1 if it would change
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "node_modules/@resvg/"


def derive(lab_lock, package):
    entries = {key: value for key, value in lab_lock["packages"].items() if key.startswith(PREFIX)}
    if not entries:
        raise SystemExit("no node_modules/@resvg/* entries in the lab lock file")
    root = {"name": package["name"], "version": package["version"], "dependencies": dict(package["dependencies"])}
    for name, version in package["dependencies"].items():
        entry = entries.get("node_modules/" + name)
        if entry is None or entry.get("version") != version:
            raise SystemExit(f"lab lock has no {name}@{version}")
    packages = {"": root}
    for key in sorted(entries):
        packages[key] = {k: v for k, v in entries[key].items() if k != "dev"}
    return {"name": package["name"], "version": package["version"], "lockfileVersion": 3,
            "requires": True, "packages": packages}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lab_lock", help="Murdoku Lab package-lock.json (commit 52f85f1)")
    parser.add_argument("--out", default=str(HERE / "package-lock.json"))
    parser.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    args = parser.parse_args(argv)
    package = json.loads((HERE / "package.json").read_text())
    text = json.dumps(derive(json.loads(Path(args.lab_lock).read_text()), package), indent=2) + "\n"
    out = Path(args.out)
    if args.check:
        same = out.exists() and out.read_text() == text
        print(f"{out}: {'up to date' if same else 'differs from the lab lock'}")
        return 0 if same else 1
    out.write_text(text)
    print(f"wrote {out} ({len(json.loads(text)['packages']) - 1} @resvg entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
