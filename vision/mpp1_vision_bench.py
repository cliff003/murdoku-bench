"""MPP-1 screenshot episodes (benchmark v2, msb-v2): vision_bench wrapped by the MPP-1 layer.

run_episodes.py loads it with --bench-module mpp1_vision_bench (run_shard.sh: BENCH_MODULE). It is
opt-in: the job must also set KIT_PROTOCOL=mpp1, KIT_PROTOCOL_CONFIG=<protocols/mpp1.json>,
KIT_RENDER_SCALE (the config's render scale), KIT_VISION_IMAGE_AUDIT=0, REQUEST_FILTER (none or
the adapter's name), PARALLEL and EPISODE_TIMEOUT (the config's wall cap); mpp1.check_args refuses
the job before its first episode otherwise. See README.md, "Benchmark v2 (msb-v2) pilot: MPP-1".

Before the first episode, onboard.run_live (G2/G3: transport and counting, image tokens per size)
runs once as the preflight; its measured image-token table replaces the v1 vision_bench preflight
(vision_bench.adopt_preflight). Then every episode runs through vision_bench.main inside an
mpp1.episode, and mpp1.finalize_record writes the MPP-1 sidecars.

Importing this module imports vision_bench (which applies its own v1 patches, as with
--bench-module vision_bench) but does not install the MPP-1 layer: that happens in the first main().
"""

from __future__ import annotations

import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from lab_commit import assert_lab_commit  # noqa: E402

LAB = assert_lab_commit("mpp1_vision_bench")

import mpp1  # noqa: E402
import onboard  # noqa: E402
import vision_bench  # noqa: E402

VIEW = "vision"
TOKEN_SOURCE = "measured"


async def preflight(args, record, config, *, transform):
    """onboard.run_live, then hand its measured image-token table to vision_bench."""
    report, expected = await onboard.run_live(args, record, config, transform=transform)
    path = Path(args.out).parent / mpp1.PREFLIGHT_FILE
    vision_bench.adopt_preflight(report, path, expected, TOKEN_SOURCE)
    return report, expected


p, main = mpp1.make_bench(vision_bench, view=VIEW, preflight=preflight)
