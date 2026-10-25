"""The reported text study: which runs form each table, how models are labelled, and which pairs are tested.

Every analysis script reads its run lists from here, so the tables, the tests and the rescoring
always cover the same runs. Run names follow scripts/plan_runs.py: <run>.<profile>[.<set>][-r<k>].
"""

from collections import OrderedDict

# model id (bench/models.json run name): label, organisation, tier, parameters in billions
MODELS = OrderedDict([
    ("qwen3.5-4b", ("Qwen3.5-4B (non-thinking)", "Qwen", "A", 4.7)),
    ("qwen3.5-4b-think", ("Qwen3.5-4B", "Qwen", "A", 4.7)),
    ("qwen3.5-9b-think", ("Qwen3.5-9B", "Qwen", "A", 9.7)),
    ("qwen3.5-27b-think", ("Qwen3.5-27B", "Qwen", "A", 27.8)),
    ("qwen3.8-27b", ("Qwen3.8-27B (non-thinking)", "Qwen", "A", 27.8)),
    ("qwen3.8-27b-think", ("Qwen3.8-27B", "Qwen", "A", 27.8)),
    ("gemma-4-e4b-think", ("Gemma-4-E4B", "Google", "B", 4.5)),
    ("nemotron-3-nano-4b-think", ("Nemotron-3-Nano-4B", "NVIDIA", "B", 4.0)),
    ("gemma-4-26b-a4b-think", ("Gemma-4-26B-A4B", "Google", "B", 25.8)),
    ("muse-glimmer-30b-think", ("Muse-Glimmer-30B", "Meta", "B", 29.6)),
    ("k2-horizon-7b-think", ("K2-Horizon-7B", "MBZUAI", "B", 9.0)),
    ("k2-horizon-3.7b-think", ("K2-Horizon-3.7B", "MBZUAI", "B", 5.1)),
    ("granite-4.2-3b-think", ("Granite-4.2-3B", "IBM", "B", 3.7)),
    ("minicpm5-2b-think", ("MiniCPM5-2B", "OpenBMB", "B", 2.5)),
    ("ling-3.0-tiny-think", ("Ling-3.0-tiny", "Ant Group", "B", 7.9)),
    ("qwen3-vl-4b-think", ("Qwen3-VL-4B", "Qwen", "B", 4.4)),
    ("ministral-3-3b-think", ("Ministral-3-3B", "Mistral", "B", 3.85)),
    ("qwen3.5-2b-think", ("Qwen3.5-2B", "Qwen", "opt", 2.3)),
    ("frognano-4b-think", ("FrogNano-4B", "Microsoft", "opt", 4.7)),
    ("k2-horizon-32b-think", ("K2-Horizon-32B", "MBZUAI", "opt", 34.8)),
    ("qwen3.8-flash-next-think", ("Qwen3.8-Flash-Next", "Qwen", "opt", 180.0)),
])

# Size classes follow the size in the model name (K2-Horizon-3.7B has 5.1B parameters in total but is
# compared with the 4B class).
SIZE_CLASS = {
    "qwen3.5-4b": "<=5B", "qwen3.5-4b-think": "<=5B", "gemma-4-e4b-think": "<=5B", "nemotron-3-nano-4b-think": "<=5B",
    "k2-horizon-3.7b-think": "<=5B", "granite-4.2-3b-think": "<=5B", "minicpm5-2b-think": "<=5B",
    "qwen3-vl-4b-think": "<=5B", "ministral-3-3b-think": "<=5B", "qwen3.5-2b-think": "<=5B", "frognano-4b-think": "<=5B",
    "qwen3.5-9b-think": "7-10B", "k2-horizon-7b-think": "7-10B", "ling-3.0-tiny-think": "7-10B",
    "qwen3.5-27b-think": "25-35B", "qwen3.8-27b": "25-35B", "qwen3.8-27b-think": "25-35B",
    "gemma-4-26b-a4b-think": "25-35B", "muse-glimmer-30b-think": "25-35B", "k2-horizon-32b-think": "25-35B",
    "qwen3.8-flash-next-think": ">100B",
}

# The 33 validation runs of the main tables (106 puzzles each, every one valid in the final data).
VALIDATION = [
    "qwen3.5-4b.lab", "qwen3.5-4b-think.lab", "qwen3.5-4b-think.native", "qwen3.5-9b-think.lab",
    "qwen3.5-9b-think.native", "qwen3.5-27b-think.lab", "qwen3.5-27b-think.native", "qwen3.8-27b.lab",
    "qwen3.8-27b-think.lab", "qwen3.8-27b-think.native", "gemma-4-e4b-think.lab", "gemma-4-e4b-think.native",
    "nemotron-3-nano-4b-think.lab", "nemotron-3-nano-4b-think.native", "gemma-4-26b-a4b-think.lab",
    "gemma-4-26b-a4b-think.native", "muse-glimmer-30b-think.lab", "muse-glimmer-30b-think.native",
    "k2-horizon-3.7b-think.native", "k2-horizon-7b-think.native", "ling-3.0-tiny-think.native",
    "minicpm5-2b-think.native", "granite-4.2-3b-think.native", "k2-horizon-3.7b-think.lab", "k2-horizon-7b-think.lab",
    "qwen3-vl-4b-think.lab", "qwen3-vl-4b-think.native", "ministral-3-3b-think.lab", "ministral-3-3b-think.native",
    "qwen3.5-2b-think.lab", "qwen3.5-2b-think.native", "frognano-4b-think.lab", "frognano-4b-think.native",
]
# Reported next to the main tables, never inside them or their tests.
VALIDATION_REFERENCE = ["qwen3.8-flash-next-think.native", "qwen3.8-flash-next-think.lab"]

# Large boards: two puzzles, four replicates per model, native profile with a 600k generation cap.
LARGE_MODELS = [
    "qwen3.5-4b-think", "qwen3.5-9b-think", "qwen3.5-27b-think", "qwen3.8-27b-think", "muse-glimmer-30b-think",
    "k2-horizon-7b-think", "k2-horizon-3.7b-think", "gemma-4-26b-a4b-think", "gemma-4-e4b-think",
    "granite-4.2-3b-think", "minicpm5-2b-think", "nemotron-3-nano-4b-think", "ling-3.0-tiny-think",
    "ministral-3-3b-think", "qwen3-vl-4b-think", "qwen3.5-2b-think", "frognano-4b-think",
]
LARGE_SUPPLEMENT = ["k2-horizon-32b-think"]       # large boards only
LARGE_REFERENCE = ["qwen3.8-flash-next-think"]
REPLICATES = (1, 2, 3, 4)


def large_runs(model):
    return [f"{model}.native.large-r{i}" for i in REPLICATES]


# No-cap control: the lab episodes that hit the 300k generation cap, rerun without it (--gen-limit 0).
NOCAP = {"qwen3.8-27b-think": "qwen3.8-27b-think.lab.nocap", "qwen3.5-27b-think": "qwen3.5-27b-think.lab.nocap"}


def label(model):
    return MODELS[model][0]


def model_of(run):
    """The models.json run name of a run name (the part before the profile)."""
    for model in sorted(MODELS, key=len, reverse=True):
        if run == model or run.startswith(model + "."):
            return model
    raise KeyError(run)


def profile_of(run):
    return run[len(model_of(run)) + 1:].split(".")[0].split("-")[0]


# ---- paired tests ----------------------------------------------------------------------------------
# Primary family: 34 exact McNemar tests, one Holm correction over all of them.
def primary_tests():
    tests = []
    L = label
    for prof in ("native", "lab"):
        tests += [("size", f"{L('qwen3.5-4b-think')} vs {L('qwen3.5-9b-think')}", prof,
                   f"qwen3.5-4b-think.{prof}", f"qwen3.5-9b-think.{prof}"),
                  ("size", f"{L('qwen3.5-9b-think')} vs {L('qwen3.5-27b-think')}", prof,
                   f"qwen3.5-9b-think.{prof}", f"qwen3.5-27b-think.{prof}"),
                  ("size", f"{L('qwen3.5-4b-think')} vs {L('qwen3.5-27b-think')}", prof,
                   f"qwen3.5-4b-think.{prof}", f"qwen3.5-27b-think.{prof}")]
    for prof in ("native", "lab"):
        tests.append(("generation", "Qwen3.5-27B vs Qwen3.8-27B", prof, f"qwen3.5-27b-think.{prof}",
                      f"qwen3.8-27b-think.{prof}"))
    tests += [("thinking", "Qwen3.5-4B thinking vs non-thinking", "lab", "qwen3.5-4b-think.lab", "qwen3.5-4b.lab"),
              ("thinking", "Qwen3.8-27B thinking vs non-thinking", "lab", "qwen3.8-27b-think.lab", "qwen3.8-27b.lab")]
    for model in ("qwen3.5-4b-think", "qwen3.5-9b-think", "qwen3.5-27b-think", "qwen3.8-27b-think", "gemma-4-e4b-think",
                  "nemotron-3-nano-4b-think", "gemma-4-26b-a4b-think", "muse-glimmer-30b-think"):
        tests.append(("profile", f"{L(model)}: lab vs native", "lab vs native", f"{model}.lab", f"{model}.native"))
    small = ("qwen3.5-4b-think", "gemma-4-e4b-think", "nemotron-3-nano-4b-think")
    big = [("qwen3.5-27b-think", "gemma-4-26b-a4b-think"), ("qwen3.5-27b-think", "muse-glimmer-30b-think"),
           ("gemma-4-26b-a4b-think", "muse-glimmer-30b-think"), ("gemma-4-26b-a4b-think", "qwen3.8-27b-think"),
           ("muse-glimmer-30b-think", "qwen3.8-27b-think")]
    for prof in ("native", "lab"):
        for a, b in ((small[0], small[1]), (small[0], small[2]), (small[1], small[2])):
            tests.append(("cross-family 4B class", f"{L(a)} vs {L(b)}", prof, f"{a}.{prof}", f"{b}.{prof}"))
        for a, b in big:
            tests.append(("cross-family 27B class", f"{L(a)} vs {L(b)}", prof, f"{a}.{prof}", f"{b}.{prof}"))
    assert len(tests) == 34, len(tests)
    return tests


# Small-model family: 12 tests among the small reasoning models added on 2026-10-18, own Holm correction.
SMALL_TESTS = [
    ("k2-horizon-3.7b-think.native", "qwen3.5-4b-think.native"),
    ("granite-4.2-3b-think.native", "qwen3.5-4b-think.native"),
    ("granite-4.2-3b-think.native", "k2-horizon-3.7b-think.native"),
    ("minicpm5-2b-think.native", "qwen3.5-4b-think.native"),
    ("k2-horizon-3.7b-think.native", "gemma-4-e4b-think.native"),
    ("k2-horizon-3.7b-think.native", "minicpm5-2b-think.native"),
    ("granite-4.2-3b-think.native", "k2-horizon-7b-think.native"),
    ("k2-horizon-7b-think.native", "qwen3.5-9b-think.native"),
    ("k2-horizon-7b-think.native", "k2-horizon-3.7b-think.native"),
    ("ling-3.0-tiny-think.native", "qwen3.5-4b-think.native"),
    ("k2-horizon-7b-think.lab", "qwen3.5-9b-think.lab"),
    ("granite-4.2-3b-think.native", "qwen3.5-9b-think.native"),
]

# Family of the four models added on 2026-10-19: 15 tests, own Holm correction.
ADDED_TESTS = [
    ("n1", "qwen3-vl-4b-think.native", "qwen3.5-4b-think.native"),
    ("n2", "qwen3-vl-4b-think.lab", "qwen3.5-4b-think.lab"),
    ("n3", "ministral-3-3b-think.native", "qwen3.5-4b-think.native"),
    ("n4", "ministral-3-3b-think.lab", "qwen3.5-4b-think.lab"),
    ("n5", "qwen3.5-2b-think.native", "qwen3.5-4b-think.native"),
    ("n6", "qwen3.5-2b-think.lab", "qwen3.5-4b-think.lab"),
    ("n7", "frognano-4b-think.native", "qwen3.5-4b-think.native"),
    ("n8", "frognano-4b-think.lab", "qwen3.5-4b-think.lab"),
    ("n9", "frognano-4b-think.native", "granite-4.2-3b-think.native"),
    ("n10", "frognano-4b-think.native", "k2-horizon-3.7b-think.native"),
    ("n11", "frognano-4b-think.lab", "k2-horizon-3.7b-think.lab"),
    ("n12", "qwen3-vl-4b-think.lab", "qwen3-vl-4b-think.native"),
    ("n13", "ministral-3-3b-think.lab", "ministral-3-3b-think.native"),
    ("n14", "qwen3.5-2b-think.lab", "qwen3.5-2b-think.native"),
    ("n15", "frognano-4b-think.lab", "frognano-4b-think.native"),
]
