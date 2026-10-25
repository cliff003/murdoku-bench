"""Loading helpers shared by the analysis scripts.

Every script counts episodes the way bench/summarize.py does: shards of one run are merged, and for
each puzzle the latest valid attempt counts (infrastructure failures are excluded). These helpers add
the full record (events and tool calls) behind each counted result.
"""

import json
import sys
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
import summarize as S  # noqa: E402

DEFAULT_RUNS = REPO / "runs"
DEFAULT_VALIDATION = REPO / "data" / "validation.text.jsonl"
DEFAULT_LARGE = REPO / "data" / "large" / "large.text.jsonl"
RESULTS = REPO / "results" / "text"


def shard_dirs(runs_dir, run):
    root = Path(runs_dir) / run
    if not root.is_dir():
        return []
    return [d for d in sorted(root.iterdir()) if (d / "attempts").is_dir()]


def load_shards(runs_dir, run):
    shards = [S.load_shard(d) for d in shard_dirs(runs_dir, run)]
    if not shards:
        raise SystemExit(f"no shard results for {run} under {runs_dir}")
    return shards


def merged_cases(runs_dir, run):
    """{prompt_uid: result} after summarize.py's merge, infrastructure failures included."""
    merged = S.merge_runs(load_shards(runs_dir, run))
    if list(merged) != [run]:
        raise SystemExit(f"{run}: shard manifests name {list(merged)}")
    return merged[run]["cases"]


def valid_cases(runs_dir, run):
    return OrderedDict((u, r) for u, r in merged_cases(runs_dir, run).items() if not S.is_infra(r))


def counted_records(runs_dir, run):
    """{prompt_uid: (result, record)} for the valid results the merge keeps, with their full records."""
    shards = load_shards(runs_dir, run)
    merged = S.merge_runs(shards)[run]["cases"]
    out = OrderedDict()
    for uid, result in sorted(merged.items()):
        if S.is_infra(result):
            continue
        record = None
        for shard in shards:
            if shard["results"].get(uid) is not result:
                continue
            for path in sorted(Path(shard["dir"], "attempts").rglob(f"{uid}.json")):
                if path.name.endswith(S.SKIP_SUFFIXES):
                    continue
                candidate = json.loads(path.read_text())
                if candidate.get("result") == result:
                    record = candidate
                    break
        if record is None:
            raise SystemExit(f"no record found for {run} {uid}")
        out[uid] = (result, record)
    return out


def load_queries(path):
    """{prompt_uid: query} of a query JSONL (bare queries or unified query/rollout rows)."""
    out = OrderedDict()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                query = row.get("query", row)
                out[query["prompt_uid"]] = query
    return out


def board(query):
    scene = query["murdoku_case"]["scene"]
    return f"{scene['W']}x{scene['H']}"


def solved(result):
    return bool((result.get("score") or {}).get("solved"))
