#!/usr/bin/env python3
"""Write the query rows of the puzzles whose counted episode in a run ended with a given termination.

The counted episode is the one bench/summarize.py keeps (the latest valid attempt). This builds the input
of a control rerun, such as the no-cap control: the lab episodes that ended at the generation cap, rerun
without it under a run name of their own (they are never merged into the original run). Infrastructure
failures need no selection: bench/summarize.py already writes them to reruns/<run>.jsonl.

Usage:
    python scripts/select_episodes.py runs/qwen3.8-27b-think.lab --termination generation_limit \\
        --queries data/validation.text.jsonl --out data/controls/qwen3.8-27b-think.lab.capped.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import summarize as S  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="runs/<run name>: the run's shard directories")
    parser.add_argument("--termination", action="append", required=True,
                        help="termination to select, e.g. generation_limit or episode_timeout (repeatable)")
    parser.add_argument("--queries", required=True, help="the full evaluation JSONL the run used")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    shards = [S.load_shard(d) for d in sorted(Path(args.run_dir).iterdir()) if (d / "attempts").is_dir()]
    if not shards:
        raise SystemExit(f"no shard results under {args.run_dir}")
    runs = S.merge_runs(shards)
    if len(runs) != 1:
        raise SystemExit(f"{args.run_dir} holds several runs: {list(runs)}")
    cases = next(iter(runs.values()))["cases"]
    wanted = {uid for uid, result in cases.items()
              if not S.is_infra(result) and result.get("termination") in args.termination}
    queries = S.load_queries(args.queries)
    missing = wanted - set(queries)
    if missing:
        raise SystemExit(f"{len(missing)} selected puzzles are not in {args.queries}: {sorted(missing)[:5]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for uid, info in queries.items():
            if uid in wanted:
                handle.write(json.dumps(info["row"], ensure_ascii=False) + "\n")
    print(f"{len(wanted)} puzzles ended with {', '.join(args.termination)} -> {args.out}")


if __name__ == "__main__":
    main()
