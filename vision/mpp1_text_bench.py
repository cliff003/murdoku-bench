"""MPP-1 text episodes (benchmark v2, msb-v2; the D8 text arm): the lab harness wrapped by MPP-1.

run_episodes.py loads it with --bench-module mpp1_text_bench (run_shard.sh: BENCH_MODULE). It is
opt-in: the job must also set KIT_PROTOCOL=mpp1, KIT_PROTOCOL_CONFIG=<protocols/mpp1.json>,
REQUEST_FILTER (none or the adapter's name), PARALLEL and EPISODE_TIMEOUT (the config's wall cap);
mpp1.check_args refuses the job before its first episode otherwise. See README.md.

Before the first episode, onboard.run_live (G2/G3 without images) runs once as the preflight. Then
every episode runs through murdoku_lab.evaluation.tools.main inside an mpp1.episode, and
mpp1.finalize_record writes the MPP-1 sidecars. Importing this module changes nothing; the MPP-1
layer is installed by the first main().
"""

from __future__ import annotations

import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from lab_commit import assert_lab_commit  # noqa: E402

LAB = assert_lab_commit("mpp1_text_bench")

from murdoku_lab.evaluation import tools as base  # noqa: E402

import mpp1  # noqa: E402
import onboard  # noqa: E402

VIEW = "text"


async def preflight(args, record, config, *, transform):
    """onboard.run_live for a text shard (no image table)."""
    return await onboard.run_live(args, record, config, transform=transform)


p, main = mpp1.make_bench(base, view=VIEW, preflight=preflight)
