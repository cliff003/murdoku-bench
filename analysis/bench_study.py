"""The benchmark's runs, problem sets and labels: what analysis/build_bench_tables.py summarizes and
analysis/render_bench.py prints.

Run folders follow scripts/plan_runs.py: <run>.<profile>.<set>. A run that is missing for a set is simply absent
from the tables.
"""

from collections import OrderedDict

PROFILE = "native-v2"
DATA = "data/v2"  # written by scripts/prepare_sets_v2.sh

# set name -> (track, view, query file under DATA, label)
SETS = OrderedDict([
    ("v2test", ("text", "text", "v2test.text.jsonl", "Main test")),
    ("v2ladder", ("text", "text", "v2ladder.text.jsonl", "Course ladder")),
    ("v2lite-themeA", ("text", "text", "v2lite-themeA.text.jsonl", "Lite subset, preset names")),
    ("v2lite-themeB", ("text", "text", "v2lite-themeB.text.jsonl", "Lite subset, setting packs")),
    ("v2test-vision-fluent", ("screenshot", "fluent", "v2test.vision-fluent.jsonl", "Fluent, main test")),
    ("v2lite-vision-casebook", ("screenshot", "casebook", "v2lite.vision-casebook.jsonl", "Casebook, lite subset")),
])

# The lite subset: 200 puzzles of the main test. Its puzzle ids mark the `lite` column.
LITE = "v2lite.text.jsonl"

# run name -> (label, parameters in billions or None, group)
# Groups: "open" are openly released models (the README lists these), "trained" are checkpoints trained in this
# project, "api" are models behind an API.
MODELS = OrderedDict([
    ("qwen3.8-27b-think", ("Qwen3.8-27B", 27.8, "open")),
    ("muse-glimmer-30b-think", ("Muse-Glimmer-30B", 29.6, "open")),
    ("qwen3.5-27b-think", ("Qwen3.5-27B", 27.8, "open")),
    ("frognano-4b-think", ("FrogNano-4B", 4.7, "open")),
    ("qwen3.5-9b-think", ("Qwen3.5-9B", 9.7, "open")),
    ("qwen3-vl-4b-think", ("Qwen3-VL-4B", 4.4, "open")),
    ("gemma-4-e4b-think", ("Gemma-4-E4B", 4.5, "open")),
    ("qwen3.5-4b-think", ("Qwen3.5-4B", 4.7, "open")),
    ("ministral-3-3b-think", ("Ministral-3-3B", 3.85, "open")),
    ("s4b-qwen-sft-think", ("Qwen3.5-4B student of Qwen3.8-27B (SFT)", 4.7, "trained")),
    ("s4b-qwen-rl-think", ("Qwen3.5-4B student of Qwen3.8-27B (SFT, then RL)", 4.7, "trained")),
    ("s4b-muse-sft-think", ("Qwen3.5-4B student of Muse-Glimmer-30B (SFT)", 4.7, "trained")),
    ("s4b-muse-sft-hopper-think", ("Qwen3.5-4B student of Muse-Glimmer-30B (SFT), second run", 4.7, "trained")),
    ("g4e4b-muse-sft-think", ("Gemma-4-E4B student of Muse-Glimmer-30B (SFT)", 4.5, "trained")),
])

# Runs that cover only part of a set: (run, set) -> (shard input files under DATA, note). Only these puzzles are
# planned for the run, so only they count.
PARTIAL = {
    ("muse-glimmer-30b-think", "v2test-vision-fluent"): (
        [f"v2test.vision-fluent-s24/shard-{i:02d}-of-24.jsonl" for i in range(1, 6)],
        "the first 5 of 24 stratified shards",
    ),
}

# The README's tables: heading -> sets, in column order. Rows are the models of README_GROUPS, ordered by the solves
# on MAIN.
MAIN = "v2test"
TABLES = OrderedDict([
    ("Text", ["v2test", "v2ladder", "v2lite-themeA", "v2lite-themeB"]),
    ("Screenshots", ["v2test-vision-fluent", "v2lite-vision-casebook"]),
])
README_GROUPS = ("open",)
GROUP_TITLES = OrderedDict([("open", "Openly released models"), ("trained", "Checkpoints trained in this project"),
                            ("api", "Models behind an API")])

# Footnotes. {calls}, {with_result} and {no_result} are filled from the run's row on MAIN.
MODEL_NOTES = {
    "ministral-3-3b-think": (
        "{label} writes its tool calls into the message text, where the harness does not parse them ({calls} in "
        "its {with_result} episodes that ended with a result), so by the protocol's smoke-test "
        "rule its zeros measure that, not its puzzle solving. Its episodes whose requests ran past the 3,600-second "
        "request timeout were rerun once; the {no_result} that timed out again count as unsolved."),
}
PARTIAL_NOTE = "{planned} of the {set_size:,} puzzles: {note}, cut to save GPU time."
LEGEND = ("Every run is a thinking configuration; — means not run, and models missing from the screenshot table "
          "were not run on it. The lite subset in the main test's theme is part of the main test.")

RULE = ("Every planned puzzle counts once. The first valid attempt of a puzzle counts; an attempt that ended in an "
        "infrastructure failure is replaced by its rerun, and a puzzle left without a valid attempt counts as "
        "unsolved.")


def run_folder(run, set_name):
    return f"{run}.{PROFILE}.{set_name}"
