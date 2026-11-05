import contextlib
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_prep as VP  # noqa: E402
import vision_report as R  # noqa: E402

try:
    import murdoku_lab  # noqa: F401
    HAVE_LAB = True
except ImportError:
    HAVE_LAB = False
HAVE_LAB_COMMIT = importlib.util.find_spec("lab_commit") is not None
DATA = Path(os.environ.get("KIT_TEST_DATA", "/nonexistent"))
SMOKE9 = DATA / "validation.smoke9.both.jsonl"
COMMIT = "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd"
GIT_LAB = {"commit": COMMIT, "source": "git", "dirty": False}
BLOCK = "COMPACT SCENE — test\nAREA LEGEND\n  A1 = Hall\n\nTERRAIN\n  all cells: floor\n\nDOORS / WINDOWS\n  (none)"


# ----------------------------------------------------------------------------- synthetic rows and results

def vision_query(case):
    return {"prompt_uid": f"{case}-vision", "paired_case_id": case, "split": "validation",
            "murdoku_observation": "vision",
            "messages": [{"role": "system", "content": "Solve the puzzle. The board is an image."},
                         {"role": "user", "content": [{"type": "text", "text": "Title\nCLUES\n1: x\n"},
                                                      {"type": "image_url", "image_url": {"url": f"images/{case}.png"}}]}],
            "tool_schemas": [{"name": "murdoku"}, {"name": "case_note"}],
            "murdoku_case": {"scene": {"W": 6, "H": 6}, "target_band": "medium"}}


def text_query(case, block=BLOCK):
    return {"prompt_uid": case, "paired_case_id": case, "split": "validation", "murdoku_observation": "text",
            "messages": [{"role": "system", "content": "Solve."},
                         {"role": "user", "content": f"TITLE\n\nSCENE\n{block}\n\nCLUES (1)\n  1. x\n"}],
            "tool_schemas": [{"name": "murdoku"}],
            "murdoku_case": {"scene": {"W": 6, "H": 6}, "target_band": "medium"}}


def row(query):
    return {"query": query, "rollout": None}


def call(i, name, **arguments):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def episode(uid, *, frames=1, solved=True, observation_extra=None, placement=1.0, clues=(3, 3), tokens=1000):
    """A three-turn result: board (an image_request per frame), place + check, submit."""
    events = [{"turn": 0, "text": "", "reasoning": "look", "tool_calls": [call(0, "murdoku", action="board")
                                                                         for _ in range(frames)],
               "observations": [{"done": False, "observations": ["Current board image requested."],
                                 "image_request": {"scope": "board", "format": "png", "revision": i}}
                                for i in range(frames)],
               "usage": {"prompt_tokens": 100, "completion_tokens": 50}, "finish_reason": "tool_calls"}]
    if not frames:
        events[0]["tool_calls"] = [call(0, "murdoku", action="check")]
        events[0]["observations"] = [{"done": False, "observations": ["No base-rule breaches among your placements."]}]
    check = {"done": False, "observations": ["Base-rule breaches:\n  - Ann is on a1, which cannot be stood on."]}
    check.update(observation_extra or {})
    events.append({"turn": 1, "text": "", "reasoning": "place",
                   "tool_calls": [call(1, "murdoku", action="place", person="A", cell="a1"), call(2, "murdoku", action="check")],
                   "observations": [{"done": False, "observations": ["Placed."]}, check],
                   "usage": {"prompt_tokens": 1300, "completion_tokens": 60}, "finish_reason": "tool_calls"})
    events.append({"turn": 2, "text": "", "reasoning": "submit", "tool_calls": [call(3, "murdoku", action="submit")],
                   "observations": [{"done": True, "reward": 1.0, "score": {"solved": solved}}],
                   "usage": {"prompt_tokens": 1500, "completion_tokens": 40}, "finish_reason": "tool_calls"})
    result = {"case_id": uid, "reward": 1.0 if solved else 0.0, "termination": "terminal", "turns": 3,
              "valid_calls": 5, "errors": 0, "truncated_turns": 0, "generated_tokens": tokens, "seconds": 120.0,
              "submit_turn": 3, "score": {"solved": solved, "placement_accuracy": placement,
                                          "clues_satisfied": clues[0], "clues_total": clues[1]}}
    return {"result": result, "events": events, "context_events": []}


def tokenize_log(frames=1):
    lines, seq = [], 0

    def add(entry):
        nonlocal seq
        seq += 1
        lines.append(dict({"schema": "kit.tokenize/1", "seq": seq, "status": 200, "latency_s": 0.05}, **entry))

    for turn, count in ((0, 100), (1, 1300), (2, 1500)):
        add({"kind": "tokenize", "turn": turn, "count": count})
        if turn == 1 and frames:
            # The first user message ends with "\n" next to its image: the audit trims it from both
            # counts, so the harness's count is one token above count_with_images.
            add({"kind": "tokenize_audit", "turn": 1, "image_text_trimmed": [{"message": 1, "chars": 1}],
                 "count_with_images": 1299, "status_with_images": 200, "count_without_images": 121,
                 "whitespace_tokens": 1, "image_tokens_measured": 1178,
                 "image_tokens_predicted": 1178, "image_sizes": [[880, 1357]]})
        add({"kind": "chat", "turn": turn, "prompt_tokens": count, "completion_tokens": 50, "latency_s": 1.0,
             "finish_reason": "tool_calls"})
    return lines


def preflight_rows(offset=1, image=1178, base=5000, extra=0):
    """vision_bench preflight rows: each step adds the image tokens, the 0 -> 1 step also `offset`
    (the template whitespace) and `extra` (an unexplained token)."""
    rows, count, previous = [], base, None
    for k in (0, 1, 2, 4):
        row = {"images": k, "image_sizes": [[880, 1357]] * k, "tokenize_status": 200, "status": 200}
        if previous is None:
            row.update(step_from=None, delta=None, image_tokens_added=None, whitespace_offset=None,
                       expected_delta=None)
        else:
            added = image * (k - previous)
            step = offset if previous == 0 else 0
            delta = added + step + (extra if previous == 0 else 0)
            count += delta
            row.update(step_from=previous, delta=delta, image_tokens_added=added, whitespace_offset=step,
                       expected_delta=added + step)
        row.update(tokenize_count=count, prompt_tokens=count)
        rows.append(row)
        previous = k
    return rows


def whitespace(trailing="\n", offset=1, kept_without=0, image=1178, base=5000):
    """The whitespace record of a preflight whose rows are preflight_rows(offset, image, base): the raw
    /tokenize counts are consistent with the recorded numbers (a 1-token trailing whitespace)."""
    if not trailing:
        return {"trailing": "", "trailing_tokens": 0, "kept_without_images": 0, "kept_with_images": 0,
                "offset": offset, "measured": False, "counts": {}}
    kept_with = kept_without + offset
    return {"trailing": trailing, "trailing_tokens": 1, "kept_without_images": kept_without,
            "kept_with_images": kept_with, "offset": offset, "measured": True,
            "counts": {"core_0_images": base - kept_without, "core_1_image": base + image + offset - kept_with,
                       "text_prompt": 21, "core_prompt": 20}}


def preflight(**overrides):
    out = {"schema": "kit.vision-preflight/1", "ok": True, "expected_source": "processor",
           "expected_tokens": {"880x1357": 1178}, "formula_matches_processor": True, "lab": dict(GIT_LAB),
           "rows": preflight_rows(), "whitespace": whitespace(), "errors": []}
    out.update(overrides)
    return out


class Results:
    """Builds shard directories in a temporary tree."""

    def __init__(self, root):
        self.root = Path(root)

    def shard(self, run, rows, *, bench="vision_bench", profile="native", done=0, pre=None, records=None,
              frames=None, logs=None, probes=None, gpu="NVIDIA H100"):
        directory = self.root / run / "local"
        attempts = directory / "attempts"
        attempts.mkdir(parents=True)
        input_path = self.root / f"{run}.input.jsonl"
        input_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        manifest = {"run_name": run, "profile": profile, "input": str(input_path), "gpu": gpu,
                    "bench_module": bench or "murdoku_lab.evaluation.tools", "started_at": "2026-10-19T00:00:00"}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        if done is not None:
            (directory / "done.json").write_text(json.dumps({"exit_status": done}))
        if pre is not None:
            (attempts / "vision_preflight.json").write_text(json.dumps(pre))
        for uid, record in (records or {}).items():
            (attempts / uid).mkdir(exist_ok=True)
            (attempts / uid / f"{uid}.json").write_text(json.dumps(record))
        for uid, count in (frames or {}).items():
            lines = []
            for i in range(1, count + 1):
                png = f"{uid}.frame-{i:03d}.png"
                data = f"png {uid} {i}".encode()
                (attempts / uid).mkdir(exist_ok=True)
                (attempts / uid / png).write_bytes(data)
                lines.append({"schema": "kit.frame/1", "uid": uid, "index": i, "turn": 0, "revision": i - 1,
                              "style": "fluent", "svg_style": "fluent", "png": png,
                              "sha256": hashlib.sha256(data).hexdigest(), "width": 880, "height": 1357})
            (attempts / uid / f"{uid}.frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        for uid, lines in (logs or {}).items():
            (attempts / uid).mkdir(exist_ok=True)
            (attempts / uid / f"{uid}.tokenize.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        for uid, probe in (probes or {}).items():
            (attempts / uid).mkdir(exist_ok=True)
            (attempts / uid / f"{uid}.probe.json").write_text(json.dumps(probe))
        return directory

    def good_vision_shard(self, run="qwen3.5-4b-think.native.vision-smoke", cases=("c1", "c2"), **kw):
        rows = [row(vision_query(c)) for c in cases]
        uids = [f"{c}-vision" for c in cases]
        args = dict(pre=preflight(), records={u: episode(u) for u in uids}, frames={u: 1 for u in uids},
                    logs={u: tokenize_log() for u in uids})
        args.update(kw)
        return self.shard(run, rows, **args)


def probe(uid, run, *, v_content='{"areas": ["1 1"]}', t_content='{"areas": []}', canary_ok=True,
          source="processor"):
    groups = {"V-off": {"status": "ok", "response": {"content": v_content}},
              "T-off": {"status": "ok", "response": {"content": t_content}},
              "N-off": {"status": "ok", "response": {"content": "{}"}}}
    return {"schema": "kit.probe-result/1", "uid": uid, "paired_case_id": uid.split("-vision")[0], "run_name": run,
            "lab": dict(GIT_LAB), "groups": groups,
            "canary": {"expected_source": source, "checks": {"V-off": {"measured": 1178, "expected": 1178 if canary_ok else 1176,
                                                                       "ok": canary_ok}},
                       "ok": canary_ok}}


class FakeLab:
    def __init__(self, block=BLOCK):
        self.block = block

    def scene_block(self, query):
        return self.block


def check(dirs, **kw):
    with mock.patch.object(R, "_expected_commit", return_value=COMMIT):
        report = R.run_checks([str(d) for d in dirs], lab=kw.pop("lab", FakeLab()), **kw)
    return report, {c["id"]: c for c in report["checks"]}


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.res = Results(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_good_vision_shard_passes(self):
        report, c = check([self.res.good_vision_shard()])
        self.assertTrue(report["ok"], json.dumps(report["checks"], indent=1)[:3000])
        for number in (1, 2, 3, 5, 6, 7):
            self.assertEqual(c[number]["status"], "PASS", c[number])
        self.assertEqual(c[1]["details"]["failure_rate_upper95"], round(1 - 0.05 ** 0.5, 4))
        self.assertEqual(c[6]["details"]["frames"], 2)
        self.assertEqual((c[4]["status"], c[8]["status"], c[13]["status"]), ("N/A", "N/A", "N/A"))
        self.assertTrue(all(c[n]["status"] == "N/A" for n in range(14, 20)))
        self.assertEqual(c[9]["details"]["qwen3.5-4b-think.native.vision-smoke V"]["check_cannot_stand"], 2)
        self.assertEqual(c[12]["details"]["board_calls_per_episode"]["qwen3.5-4b-think.native.vision-smoke"], {1: 2})

    def test_failure_record_fails_1(self):
        failure = {"result": {"case_id": "c2-vision", "reward": None, "termination": "request_or_environment_failure",
                              "error": "RasterError('node not found')"}, "events": []}
        d = self.res.good_vision_shard(records={"c1-vision": episode("c1-vision"), "c2-vision": failure})
        report, c = check([d])
        self.assertEqual(c[1]["status"], "FAIL")
        self.assertFalse(report["ok"])
        self.assertIn("request_or_environment_failure", c[1]["details"]["problems"][0])

    def test_missing_episode_and_done_fail_1(self):
        d = self.res.good_vision_shard(records={"c1-vision": episode("c1-vision")}, done=None)
        _, c = check([d])
        problems = " ".join(c[1]["details"]["problems"])
        self.assertIn("no done.json", problems)
        self.assertIn("c2-vision: no result", problems)

    def test_tokenize_off_by_one_fails_5(self):
        log = tokenize_log()
        log[2]["count"] += 1  # the turn-1 /tokenize before the chat call
        d = self.res.good_vision_shard(logs={"c1-vision": log, "c2-vision": tokenize_log()})
        _, c = check([d])
        self.assertEqual(c[5]["status"], "FAIL")
        self.assertIn("c1-vision turn 1", c[5]["details"]["problems"][0])

    def test_leak_in_an_observation_fails_7(self):
        bad = episode("c1-vision", observation_extra={"observations": ["COMPACT SCENE"]})
        d = self.res.good_vision_shard(records={"c1-vision": bad, "c2-vision": episode("c2-vision")})
        _, c = check([d])
        self.assertEqual(c[7]["status"], "FAIL")
        self.assertIn("COMPACT SCENE", c[7]["details"]["problems"][0])

    def test_forbidden_key_fails_7_and_private_keys_are_ignored(self):
        bad = episode("c1-vision", observation_extra={"area_of": [0, 1]})
        d = self.res.good_vision_shard(records={"c1-vision": bad, "c2-vision": episode("c2-vision")})
        _, c = check([d])
        self.assertIn("area_of", c[7]["details"]["problems"][0])
        hidden = episode("c1-vision", observation_extra={"score": {"solution": {"A": 0}}})
        d2 = Results(Path(self.tmp.name) / "b").good_vision_shard(records={"c1-vision": hidden, "c2-vision": episode("c2-vision")})
        self.assertEqual(check([d2])[1][7]["status"], "PASS")

    def test_model_echo_through_its_own_tool_is_not_a_leak(self):
        record = episode("c1-vision")
        record["events"][1]["tool_calls"].append(call(9, "run_python", code="print('TERRAIN map')"))
        record["events"][1]["observations"].append({"stdout": "TERRAIN map\n"})
        d = self.res.good_vision_shard(records={"c1-vision": record, "c2-vision": episode("c2-vision")})
        _, c = check([d])
        self.assertEqual(c[7]["status"], "PASS")
        self.assertEqual(c[7]["details"]["scanned"]["echoed"], 1)

    def test_frame_missing_fails_6_and_no_frames_is_na(self):
        d = self.res.good_vision_shard(frames={"c1-vision": 1})
        _, c = check([d])
        self.assertEqual(c[6]["status"], "FAIL")
        self.assertIn("c2-vision: 0 frames logged, 1 image_request", c[6]["details"]["problems"][0])
        root = Results(Path(self.tmp.name) / "none")
        uids = ["c1-vision", "c2-vision"]
        d2 = root.good_vision_shard(records={u: episode(u, frames=0) for u in uids}, frames={},
                                    logs={u: tokenize_log(frames=0) for u in uids})
        report, c2 = check([d2])
        self.assertEqual(c2[6]["status"], "N/A")
        self.assertIn("not passed", c2[6]["details"]["reason"])
        self.assertTrue(report["ok"])

    def test_frame_style_and_audit_fail_6(self):
        d = self.res.good_vision_shard()
        frames = d / "attempts" / "c1-vision" / "c1-vision.frames.jsonl"
        line = json.loads(frames.read_text())
        line["svg_style"] = "art"
        frames.write_text(json.dumps(line) + "\n")
        log = d / "attempts" / "c2-vision" / "c2-vision.tokenize.jsonl"
        lines = [json.loads(x) for x in log.read_text().splitlines()]
        lines[3]["image_tokens_measured"] = 1180
        log.write_text("".join(json.dumps(x) + "\n" for x in lines))
        _, c = check([d])
        problems = " ".join(c[6]["details"]["problems"])
        self.assertIn("svg_style 'art'", problems)
        self.assertIn("measured 1180 != predicted 1178", problems)

    def test_preflight_sources_and_stamp(self):
        d = self.res.good_vision_shard(pre=preflight(expected_source="formula", formula_matches_processor=None))
        self.assertEqual(check([d])[1][3]["status"], "FAIL")
        self.assertEqual(check([d], flags={"allow_formula_tokens": True})[1][3]["status"], "PASS")
        stamped = Results(Path(self.tmp.name) / "s").good_vision_shard(
            pre=preflight(lab={"commit": COMMIT, "source": "stamp", "dirty": False}))
        self.assertEqual(check([stamped])[1][3]["status"], "FAIL")
        self.assertEqual(check([stamped], flags={"allow_test_stamp": True})[1][3]["status"], "PASS")
        wrong = Results(Path(self.tmp.name) / "w").good_vision_shard(pre=preflight(lab=dict(GIT_LAB, commit="d17229c")))
        self.assertIn("d17229c", check([wrong])[1][3]["details"]["problems"][0])
        missing = Results(Path(self.tmp.name) / "m").good_vision_shard(pre=None)
        self.assertEqual(check([missing])[1][3]["status"], "FAIL")
        failed = Results(Path(self.tmp.name) / "f").good_vision_shard(pre=preflight(ok=False, errors=["1 images: +1"]))
        self.assertEqual(check([failed])[1][3]["status"], "FAIL")

    def test_preflight_whitespace_rule_3(self):
        """Job 6396529: Qwen3.5's template drops a text-only message's trailing "\n", so 0 -> 1 image
        adds 1178 + 1. The per-step rule with the measured offset passes; nothing else is tolerated."""
        _, c = check([self.res.good_vision_shard()])
        self.assertEqual(c[3]["status"], "PASS", c[3])
        self.assertEqual(list(c[3]["details"]["whitespace_offsets"].values()), [1])
        self.assertNotIn("legacy_preflights", c[3]["details"])
        cases = {
            "unexplained": preflight(rows=preflight_rows(extra=1)),  # 1180 over 0 -> 1: not whitespace
            "no_offset_recorded": preflight(rows=preflight_rows(offset=1), whitespace=whitespace(offset=0)),
            "offset_without_whitespace": preflight(whitespace=whitespace(trailing="", offset=1)),
            "offset_not_kept_tokens": preflight(rows=preflight_rows(offset=2), whitespace=whitespace(offset=2)),
            "count_mismatch": preflight(rows=[dict(r, prompt_tokens=r["tokenize_count"] + (r["images"] == 2))
                                              for r in preflight_rows()]),
            "unknown_size": preflight(expected_tokens={"680x1157": 1178}),
            "missing_row": preflight(rows=preflight_rows()[:3]),
        }
        for name, pre in cases.items():
            d = Results(Path(self.tmp.name) / name).good_vision_shard(pre=pre)
            _, c = check([d])
            self.assertEqual(c[3]["status"], "FAIL", name)
        clean = Results(Path(self.tmp.name) / "clean").good_vision_shard(
            pre=preflight(rows=preflight_rows(offset=0), whitespace=whitespace(trailing="", offset=0)))
        _, c = check([clean])
        self.assertEqual(c[3]["status"], "PASS", c[3])
        for name, kept_without in (("gemma_trims_every_part", 0), ("template_keeps_it", 1)):  # kept 0/0 and 1/1
            d = Results(Path(self.tmp.name) / name).good_vision_shard(
                pre=preflight(rows=preflight_rows(offset=0), whitespace=whitespace(offset=0, kept_without=kept_without)))
            _, c = check([d])
            self.assertEqual(c[3]["status"], "PASS", (name, c[3]))

    def test_preflight_whitespace_offset_never_negative_3(self):
        """Kept without images but dropped before one (kept 1/0, s = -1): both are 0 or trailing_tokens and
        the rows add up, but a negative offset is not the template whitespace rule."""
        pre = preflight(rows=preflight_rows(offset=-1), whitespace=whitespace(offset=-1, kept_without=1))
        d = Results(Path(self.tmp.name) / "negative").good_vision_shard(pre=pre)
        _, c = check([d])
        self.assertEqual(c[3]["status"], "FAIL")
        problems = c[3]["details"]["problems"]
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("whitespace offset -1 not explained by '\\n' (1 tokens; kept 1 without images, 0 with one; "
                      "expected offset 0 or 1)", problems[0])

    def test_preflight_whitespace_recomputed_from_counts_3(self):
        """A measured record's trailing_tokens and kept counts must follow from its raw /tokenize counts and
        the 0- and 1-image rows; a record edited to look consistent is caught."""
        kept = whitespace(offset=0)  # recorded kept 0/0, but the counts say the image kept the "\n"
        kept["counts"]["core_1_image"] -= 1
        trailing = whitespace()  # recorded 1 token, but text_prompt - core_prompt is 2
        trailing["counts"]["core_prompt"] -= 1
        cases = {
            "tampered_kept": (preflight(rows=preflight_rows(offset=0), whitespace=kept),
                              "whitespace kept_with_images recorded 0, recomputed 1 from the counts"),
            "tampered_trailing": (preflight(whitespace=trailing),
                                  "whitespace trailing_tokens recorded 1, recomputed 2 from the counts"),
            "no_counts": (preflight(whitespace=dict(whitespace(), counts={})),
                          "whitespace record cannot be recomputed from its counts {}"),
            "not_measured": (preflight(whitespace=dict(whitespace(), measured=False)),
                             "whitespace measured False for trailing '\\n'"),
        }
        for name, (pre, expected) in cases.items():
            d = Results(Path(self.tmp.name) / name).good_vision_shard(pre=pre)
            _, c = check([d])
            self.assertEqual(c[3]["status"], "FAIL", name)
            problems = c[3]["details"]["problems"]
            self.assertEqual(len(problems), 1, (name, problems))
            self.assertIn(expected, problems[0], name)

    def test_legacy_preflight_is_read_not_reverified_3(self):
        legacy = preflight()
        del legacy["whitespace"], legacy["rows"]
        d = self.res.good_vision_shard(pre=legacy)
        _, c = check([d])
        self.assertEqual(c[3]["status"], "PASS", c[3])
        self.assertEqual(c[3]["details"]["legacy_preflights"], [str(d)])
        failed = dict(legacy, ok=False, errors=["1 images: token increase 759 != expected 758"])
        d2 = Results(Path(self.tmp.name) / "old").good_vision_shard(pre=failed)
        _, c = check([d2])
        self.assertEqual(c[3]["status"], "FAIL")
        self.assertIn("759 != expected 758", c[3]["details"]["problems"][0])

    def test_audit_whitespace_fields_6(self):
        _, c = check([self.res.good_vision_shard()])
        self.assertEqual(c[6]["status"], "PASS", c[6])
        self.assertEqual(c[6]["details"]["audit_whitespace_tokens"], {"1": 2})
        self.assertNotIn("legacy_audits", c[6]["details"])
        inconsistent = tokenize_log()
        inconsistent[3]["count_without_images"] = 120  # measured no longer with - without
        d = Results(Path(self.tmp.name) / "i").good_vision_shard(logs={"c1-vision": inconsistent,
                                                                       "c2-vision": tokenize_log()})
        _, c = check([d])
        self.assertEqual(c[6]["status"], "FAIL")
        self.assertIn("count_with_images - count_without_images", c[6]["details"]["problems"][0])

    def test_legacy_audit_is_read_6(self):
        """Audits written before the fix (no count_with_images): compared as they are, never a crash."""
        def legacy(measured):
            log = tokenize_log()
            for key in ("image_text_trimmed", "count_with_images", "status_with_images", "whitespace_tokens"):
                del log[3][key]
            log[3].update(count_without_images=1300 - measured, image_tokens_measured=measured)
            return log
        d = self.res.good_vision_shard(logs={"c1-vision": legacy(1178), "c2-vision": tokenize_log()})
        _, c = check([d])
        self.assertEqual(c[6]["status"], "PASS", c[6])
        self.assertEqual(c[6]["details"]["legacy_audits"], 1)
        d2 = Results(Path(self.tmp.name) / "l").good_vision_shard(logs={"c1-vision": legacy(1179),
                                                                       "c2-vision": tokenize_log()})
        _, c = check([d2])
        self.assertEqual(c[6]["status"], "FAIL")
        self.assertIn("measured 1179 != predicted 1178", c[6]["details"]["problems"][0])
        self.assertIn("legacy audit", c[6]["details"]["problems"][0])

    def test_missing_lab_commit_module_fails_3(self):
        d = self.res.good_vision_shard()
        with mock.patch.object(R, "_expected_commit", return_value=None):
            report = R.run_checks([str(d)], lab=FakeLab())
        self.assertIn("lab_commit.py is missing", report["checks"][2]["details"]["problems"][0])

    def _probe_shard(self, run, contents, **kw):
        cases = [f"p{i}" for i in range(len(contents))]
        rows = [row(vision_query(c)) for c in cases]
        probes = {f"{c}-vision": probe(f"{c}-vision", run, v_content=v, t_content=t, **kw)
                  for c, (v, t) in zip(cases, contents)}
        return self.res.shard(run, rows, bench="perception_probe", profile="probe", probes=probes)

    def test_probe_parse_gate_is_uniform(self):
        good, bad = '{"areas": ["1"]}', "no json"
        contents = [(good, good)] * 6 + [(bad, good)] * 2
        d27 = self._probe_shard("qwen3.8-27b-think.probe.vision-smoke", contents)
        d4 = self._probe_shard("qwen3.5-4b-think.probe.vision-smoke", [(bad, bad)] * 8)
        report, c = check([d27, d4])
        self.assertEqual(c[8]["status"], "FAIL")  # 6/8 < 7, and the 4B run is gated the same way
        self.assertEqual(c[8]["details"]["problems"], [
            "qwen3.5-4b-think.probe.vision-smoke V-off: parsed 0/8 < 7 (parse_failure)",
            "qwen3.5-4b-think.probe.vision-smoke T-off: parsed 0/8 < 7 (parse_failure)",
            "qwen3.8-27b-think.probe.vision-smoke V-off: parsed 6/8 < 7 (parse_failure)"])
        rates = {(r["run"].split(".probe")[0], r["group"]): (r["parsed"], r["valid"], r["gates_run"])
                 for r in c[8]["details"]["rates"]}
        self.assertEqual(rates[("qwen3.5-4b-think", "V-off")], (0, False, True))
        self.assertEqual(rates[("qwen3.8-27b-think", "T-off")], (8, True, True))
        self.assertEqual(rates[("qwen3.8-27b-think", "N-off")], (0, False, False))  # '{}' has no areas key
        self.assertTrue(all("blocking" not in r for r in c[8]["details"]["rates"]))
        self.assertFalse(hasattr(R, "PARSE_BLOCKING_RUNS"))
        self.assertEqual(c[4]["status"], "PASS")
        self.assertEqual(c[1]["status"], "PASS")
        self.assertFalse(report["ok"])
        only4 = Results(Path(self.tmp.name) / "four")
        d = only4.shard("qwen3.5-4b-think.probe.vision-smoke", [row(vision_query("p0"))], bench="perception_probe",
                        profile="probe", probes={"p0-vision": probe("p0-vision", "qwen3.5-4b-think.probe.vision-smoke",
                                                                     v_content="x")})
        self.assertEqual(check([d])[1][8]["status"], "FAIL")  # was REPORT before the uniform gate

    def test_probe_canary_and_failure_record(self):
        d = self._probe_shard("qwen3.8-27b-think.probe.vision-smoke", [('{"areas": []}', '{"areas": []}')] * 2,
                              canary_ok=False)
        failure = {"result": {"case_id": "p1-vision", "reward": None, "termination": "request_or_environment_failure",
                              "error": "RuntimeError(\"probe groups failed: ['p1-vision:V-on']\")"}, "events": []}
        (d / "attempts" / "p1-vision" / "p1-vision.json").write_text(json.dumps(failure))
        _, c = check([d])
        self.assertEqual(c[4]["status"], "FAIL")
        self.assertEqual(c[1]["status"], "FAIL")
        self.assertIn("p1-vision: failure record", c[1]["details"]["problems"][0])
        formula = Results(Path(self.tmp.name) / "fo")
        d2 = formula.shard("r.probe.vision", [row(vision_query("p0"))], bench="perception_probe", profile="probe",
                           probes={"p0-vision": probe("p0-vision", "r.probe.vision", source="formula")})
        self.assertEqual(check([d2])[1][4]["status"], "FAIL")
        self.assertEqual(check([d2], flags={"allow_formula_tokens": True})[1][4]["status"], "PASS")

    def test_wrong_rows_fail_2(self):
        v = vision_query("c1")
        v["tool_schemas"] = [{"name": "murdoku"}]
        d = self.res.shard("m.native.vision-smoke", [row(v)], pre=preflight(),
                           records={"c1-vision": episode("c1-vision")}, frames={"c1-vision": 1},
                           logs={"c1-vision": tokenize_log()})
        _, c = check([d])
        self.assertIn("no case_note", c[2]["details"]["problems"][0])
        harness = Results(Path(self.tmp.name) / "h").shard("m.native.vision-smoke", [row(vision_query("c1"))],
                                                           bench="", records={"c1-vision": episode("c1-vision")})
        _, c2 = check([harness])
        self.assertIn("V row in a harness-vision shard", c2[2]["details"]["problems"][0])

    def test_s2_rows_fail_14_to_19(self):
        q = vision_query("c1")
        q["prompt_uid"], q["murdoku_view"] = "c1-vision-full", "full"
        d = self.res.shard("m.native.vision-full-smoke", [row(q)], pre=preflight())
        report, c = check([d])
        self.assertTrue(all(c[n]["status"] == "FAIL" for n in range(14, 20)))
        self.assertIn("not supported", c[15]["details"]["problems"][0])
        self.assertFalse(report["ok"])

    def _vx_setup(self, *, alter=None, block="COMPACT SCENE — mine\nGRID"):
        v_rows = {c: row(vision_query(c)) for c in ("c1", "c2")}
        queries = Path(self.tmp.name) / "queries.jsonl"
        queries.write_text("".join(json.dumps(r) + "\n" for r in v_rows.values()))
        vx = VP.append_block(v_rows["c1"], block, "-vx")
        if alter:
            alter(vx)
        status = {"schema": "kit.vx-status/1", "mode": "append", "run": "qwen3.8-27b-think", "selftest": False,
                  "lab": dict(GIT_LAB),
                  "rebuild_version": "kit-rebuild/2", "base": str(Path(self.tmp.name) / "nope.jsonl"), "rows": 2,
                  "usable": 1, "entries": {
                      "c1": {"status": "ok", "vx_block_exact": False, "scene_equal": False,
                             "block_sha256": hashlib.sha256(block.encode()).hexdigest()},
                      "c2": {"status": "fallback_v", "code": "unparsed", "vx_block_exact": None, "scene_equal": None}}}
        status_path = Path(self.tmp.name) / "vx_status.qwen3.8-27b-think.append.json"
        status_path.write_text(json.dumps(status))
        uid = "c1-vision-vx"
        d = self.res.shard("qwen3.8-27b-think.native.vision-vx-smoke", [vx], pre=preflight(),
                           records={uid: episode(uid)}, frames={uid: 1}, logs={uid: tokenize_log()})
        return d, status_path, queries

    def test_vx_rows_need_status_and_match_it(self):
        d, status_path, queries = self._vx_setup()
        _, c = check([d])
        self.assertEqual(c[13]["status"], "FAIL")
        self.assertIn("need --vx", c[13]["details"]["problems"][0])
        statuses = R.load_vx_statuses([str(status_path)])
        index = R.load_query_index(str(queries))
        report, c = check([d], statuses=statuses, queries=index)
        self.assertEqual((c[7]["status"], c[13]["status"]), ("PASS", "PASS"), (c[7], c[13]))
        self.assertTrue(report["ok"])

    def test_vx_row_changed_beyond_the_block_fails_13(self):
        def alter(vx):
            vx["query"]["messages"][0]["content"] += " extra"
        d, status_path, queries = self._vx_setup(alter=alter)
        _, c = check([d], statuses=R.load_vx_statuses([str(status_path)]), queries=R.load_query_index(str(queries)))
        self.assertIn("differs from the V row", c[13]["details"]["problems"][0])

    def test_status_gate_g3(self):
        status = {"schema": "kit.vx-status/1", "mode": "append", "run": "m", "selftest": False,
                  "lab": dict(GIT_LAB), "rebuild_version": "kit-rebuild/2", "rows": 3,
                  "entries": {"a": {"status": "ok", "vx_block_exact": True, "scene_equal": True},
                              "b": {"status": "fallback_v"}, "c": {"status": "fallback_v"}}}
        path = Path(self.tmp.name) / "s.json"
        path.write_text(json.dumps(status))
        c = check([], statuses=R.load_vx_statuses([str(path)]))[1]
        self.assertIn("usable 1/3 < 2", c[13]["details"]["problems"][0])
        status["entries"]["b"] = {"status": "ok", "vx_block_exact": True, "scene_equal": False}
        path.write_text(json.dumps(status))
        c = check([], statuses=R.load_vx_statuses([str(path)]))[1]
        self.assertIn("vx_block_exact True != scene_equal False", c[13]["details"]["problems"][0])

    def _status_file(self, name, **fields):
        status = {"schema": "kit.vx-status/1", "mode": "append", "run": "m", "selftest": True, "lab": dict(GIT_LAB),
                  "rebuild_version": "kit-rebuild/2", "rows": 2,
                  "entries": {c: {"status": "ok", "vx_block_exact": True, "scene_equal": True} for c in ("a", "b")}}
        status.update(fields)
        path = Path(self.tmp.name) / name
        path.write_text(json.dumps(status))
        return R.load_vx_statuses([str(path)])

    def test_status_provenance_is_checked(self):
        self.assertEqual(check([], statuses=self._status_file("ok.json"))[1][13]["status"], "PASS")
        for name, lab, fragment in (
                ("none.json", None, "lab commit None"),
                ("old.json", dict(GIT_LAB, commit="d17229c"), "lab commit d17229c"),
                ("dirty.json", dict(GIT_LAB, dirty=True), "dirty"),
                ("stamp.json", dict(GIT_LAB, source="stamp"), "not git")):
            with self.subTest(lab=name):
                c = check([], statuses=self._status_file(name, lab=lab))[1]
                self.assertEqual(c[13]["status"], "FAIL")
                self.assertIn(fragment, " ".join(c[13]["details"]["problems"]))
        stamped = self._status_file("stamp2.json", lab=dict(GIT_LAB, source="stamp"))
        self.assertEqual(check([], statuses=stamped, flags={"allow_test_stamp": True})[1][13]["status"], "PASS")

    def test_selftest_rows_required(self):
        statuses = self._status_file("nine.json")
        self.assertEqual(check([], statuses=statuses, flags={"selftest_rows": 2})[1][13]["status"], "PASS")
        c = check([], statuses=statuses, flags={"selftest_rows": 106})[1]
        self.assertIn("--selftest-rows needs 106", c[13]["details"]["problems"][0])
        with mock.patch.object(R, "_expected_commit", return_value=COMMIT), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(["check", "--vx", statuses[0]["_path"], "--selftest-rows", "106"]), 1)
            self.assertEqual(R.main(["check", "--vx", statuses[0]["_path"], "--selftest-rows", "2"]), 0)

    def test_replicate_runs_use_the_model_status(self):
        own = {"mode": "append", "run": "qwen3.8-27b-think"}
        self.assertIs(R.status_for([own], "append", R.model_of("qwen3.8-27b-think.native.vision24vx-r2")), own)
        self.assertIs(R.status_for([own], "append", "qwen3.8-27b-think"), own)
        self.assertIsNone(R.status_for([own], "append", "qwen3.5-27b-think-r2"))

    def test_run_directory_stands_for_its_shards(self):
        d = self.res.good_vision_shard()
        Results(Path(self.tmp.name) / "second").shard("qwen3.5-4b-think.native.vision-smoke", [row(vision_query("c3"))],
                                                   pre=preflight())
        run_dir = d.parent
        shards = R.load_shards([str(run_dir)], {})
        self.assertEqual([s["dir"] for s in shards], [str(d)])
        self.assertEqual(len(R.load_shards([str(run_dir), str(d)], {})), 1)  # no duplicates
        self.assertEqual(R.load_shards([str(Path(self.tmp.name) / "nothing")], {}), [])

    def test_formula_mismatch_is_reported_not_blocking(self):
        d = self.res.good_vision_shard(pre=preflight(formula_matches_processor=False, formula_mismatch=["880x1357"]))
        c = check([d])[1]
        self.assertEqual(c[3]["status"], "PASS")
        self.assertEqual(c[3]["details"]["formula_mismatch"][0]["sizes"], ["880x1357"])

    def test_vt_block_must_be_the_true_block(self):
        vt = VP.append_block(row(vision_query("c1")), BLOCK, "-vt")
        uid = "c1-vision-vt"
        d = self.res.shard("m.native.vision-smoke", [vt], pre=preflight(), records={uid: episode(uid)},
                           frames={uid: 1}, logs={uid: tokenize_log()})
        self.assertEqual(check([d])[1][7]["status"], "PASS")  # the appended legend words are stripped first
        c = check([d], lab=FakeLab("COMPACT SCENE — other"))[1]
        self.assertIn("not the true COMPACT SCENE block", c[7]["details"]["problems"][0])

    def test_cli_exit_codes(self):
        d = self.res.good_vision_shard()
        out = Path(self.tmp.name) / "check.json"
        stdout = io.StringIO()
        with mock.patch.object(R, "_expected_commit", return_value=COMMIT), contextlib.redirect_stdout(stdout):
            self.assertEqual(R.main(["check", str(d), "--out", str(out)]), 0)
        self.assertEqual(json.loads(out.read_text())["schema"], "kit.vision-check/2")
        self.assertIn("execution_complete: true", stdout.getvalue())
        self.assertIn("#6  PASS", stdout.getvalue())
        log = d / "attempts" / "c1-vision" / "c1-vision.tokenize.jsonl"
        log.unlink()
        with mock.patch.object(R, "_expected_commit", return_value=COMMIT), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(["check", str(d)]), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(R.main(["check", str(Path(self.tmp.name) / "empty")]), 2)


class StatsTest(unittest.TestCase):
    def test_wilcoxon_exact_hand_values(self):
        a = [0.0] * 6
        self.assertAlmostEqual(R.wilcoxon_signed_rank(a, [1, 2, 3, 4, 5, 6])["p"], 2 / 64)
        res = R.wilcoxon_signed_rank(a, [1, -2, 3, 4, 5, 6])
        self.assertEqual((res["w_plus"], res["w_minus"], res["method"]), (19, 2, "exact"))
        self.assertAlmostEqual(res["p"], 6 / 64)
        ties = R.wilcoxon_signed_rank([0, 0, 0, 0, 5], [1, 1, -1, 2, 5])  # zero difference dropped
        self.assertEqual((ties["n"], ties["w_plus"], ties["w_minus"]), (4, 8, 2))
        self.assertAlmostEqual(ties["p"], 0.5)
        self.assertEqual(R.wilcoxon_signed_rank([1, 2], [1, 2])["p"], 1.0)

    def test_wilcoxon_normal_approximation(self):
        res = R.wilcoxon_signed_rank([0] * 30, list(range(1, 31)))
        self.assertEqual(res["method"], "normal")
        self.assertLess(res["p"], 1e-5)
        sym = R.wilcoxon_signed_rank([0] * 26, [x if x % 2 else -x for x in range(1, 27)])
        self.assertGreater(sym["p"], 0.5)

    def test_upper_bounds_from_the_plan(self):
        self.assertAlmostEqual(R.upper_bound(0, 8), 0.312, places=3)
        self.assertAlmostEqual(R.upper_bound(0, 24), 0.117, places=3)
        self.assertGreater(R.upper_bound(1, 24), R.upper_bound(0, 24))

    def test_names(self):
        self.assertEqual(R.model_of("qwen3.8-27b-think.native.vision-smoke"), "qwen3.8-27b-think")
        self.assertEqual(R.model_of("qwen3.8-27b-think.native-smoke"), "qwen3.8-27b-think")
        self.assertEqual(R.model_of("qwen3.5-4b-think.probe.vision-smoke-r2"), "qwen3.5-4b-think-r2")
        self.assertEqual([R.condition_of(u) for u in ("c", "c-vision", "c-vision-vt", "c-vision-vx", "c-vxt")],
                         ["T", "V", "VT", "VX", "VX-T"])
        self.assertEqual(R.condition_of("c-vision-full"), "S2")
        self.assertEqual(R.case_of("c-vision-vx"), "c")


class CompareTest(unittest.TestCase):
    def test_pairing_and_fallback_filling(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Results(tmp)
            cases = ["c1", "c2", "c3", "c4"]
            t_rows = [row(text_query(c)) for c in cases]
            res.shard("m.native-smoke", t_rows, bench="",
                      records={c: episode(c, frames=0, solved=False, placement=0.5, clues=(1, 3), tokens=1000) for c in cases})
            v_rows = [row(vision_query(c)) for c in cases]
            vt_rows = [VP.append_block(r, BLOCK, "-vt") for r in v_rows]
            records = {f"{c}-vision": episode(f"{c}-vision", solved=c in ("c1", "c2"), placement=1.0 if c != "c4" else 0.25,
                                              tokens=2000) for c in cases}
            records.update({f"{c}-vision-vt": episode(f"{c}-vision-vt", solved=True, tokens=1500) for c in cases})
            res.shard("m.native.vision-smoke", v_rows + vt_rows, pre=preflight(), records=records)
            vx_rows = [VP.append_block(r, "B", "-vx") for r in v_rows[:3]]
            res.shard("m.native.vision-vx-smoke", vx_rows, pre=preflight(),
                      records={f"{c}-vision-vx": episode(f"{c}-vision-vx", solved=c == "c1") for c in cases[:3]})
            queries = Path(tmp) / "q.jsonl"
            queries.write_text("".join(json.dumps(r) + "\n" for r in t_rows + v_rows + vt_rows + vx_rows))
            status = Path(tmp) / "vx_status.m.append.json"
            status.write_text(json.dumps({"schema": "kit.vx-status/1", "mode": "append", "run": "m", "entries": {
                **{c: {"status": "ok"} for c in cases[:3]}, "c4": {"status": "fallback_v", "code": "unparsed"}}}))
            out = Path(tmp) / "cmp"
            dirs = [str(p) for p in sorted(Path(tmp).glob("m.*/local"))]
            with contextlib.redirect_stdout(io.StringIO()):
                code = R.main(["compare", *dirs, "--queries", str(queries), "--vx", str(status), "--out", str(out)])
            self.assertEqual(code, 0)
            with open(out / "compare.csv", newline="") as handle:
                rows = list(csv.DictReader(handle))
            md = (out / "compare.md").read_text()
        cond = {r["condition"]: r for r in rows if r["kind"] == "condition"}
        self.assertEqual({k: cond[k]["n"] for k in ("T", "VT", "V", "VX", "VX-PP")},
                         {"T": "4", "VT": "4", "V": "4", "VX": "4", "VX-PP": "3"})
        self.assertEqual((cond["VX"]["solved"], cond["VX"]["filled_from_v"]), ("1", "1"))  # c4 from V (unsolved)
        pair = {(r["a"], r["b"]): r for r in rows if r["kind"] == "pair"}
        tv = pair[("T", "V")]
        self.assertEqual((tv["shared"], tv["a_only"], tv["b_only"]), ("4", "0", "2"))
        self.assertAlmostEqual(float(tv["mcnemar_p"]), 0.5)
        self.assertAlmostEqual(float(tv["token_ratio"]), 2.0)
        # placement T 0.5 x4, V 1,1,1,0.25: diffs .5,.5,.5,-.25 -> ranks 3,3,3,1: W+ 9 of 10, p = 2*2/16
        self.assertAlmostEqual(float(tv["placement_wilcoxon_p"]), 0.25)
        self.assertEqual(pair[("VX", "V")]["shared"], "4")
        self.assertEqual(pair[("VT", "VX-PP")]["shared"], "3")
        self.assertIn("| m | VX | 4 | 1 |", md)


# ----------------------------------------------------------------------------- 10-25 report fix

TRUTH = '{"areas": ["1 1"]}'
OFF = {"thinking": False, "temperature": 0.0, "max_tokens": 4096, "seed": 42}
ON = {"thinking": True, "temperature": 1.0, "max_tokens": 16384, "seed": 42}
IMAGE_GROUPS = ("V-off", "V2-off", "V-on", "S-off")


def group_rec(content=TRUTH, finish="stop", status="ok", reasoning=None, tokens=100, sampling=None, image=None,
              skip_reason=None):
    if status == "skipped":
        return {"status": "skipped", "skip_reason": skip_reason, "image": None, "sampling": None, "response": None}
    rec = {"status": status, "skip_reason": None, "image": image, "sampling": dict(sampling or OFF)}
    if status == "ok":
        rec["response"] = {"content": content, "reasoning": reasoning, "finish_reason": finish,
                           "usage": {"completion_tokens": tokens, "completion_tokens_details": {"reasoning_tokens": 0}}}
    else:
        rec["response"] = None
        rec["error"] = "HTTP 500"
    return rec


def image_info(case, w=880, h=1357, tokens=1178, scale=1, source_case=None):
    src = source_case or case
    return {"source": f"images/{src}.png", "sha256": hashlib.sha256(src.encode()).hexdigest(), "width": w * scale,
            "height": h * scale, "expected_tokens": tokens * (4 if scale == 2 else 1),
            **({"image_case": src} if source_case else {})}


def gprobe(case, run, groups, *, requested=True, size="6x6", canary=True):
    """A probe record with the given {group: group_rec}; groups_requested lists them (minus the
    'not in PROBE_GROUPS' placeholders) unless requested=False (older records)."""
    out = {"schema": "kit.probe-result/1", "uid": f"{case}-vision", "paired_case_id": case, "size": size,
           "run_name": run, "lab": dict(GIT_LAB), "groups": dict(groups)}
    out["groups"].setdefault("VF-off", group_rec(status="skipped", skip_reason="not in PROBE_GROUPS"))
    if requested:
        out["groups_requested"] = [g for g, r in groups.items()
                                   if not (r["status"] == "skipped" and r["skip_reason"] == "not in PROBE_GROUPS")]
    if canary:
        checks = {g: {"measured": r["image"]["expected_tokens"], "expected": r["image"]["expected_tokens"], "ok": True}
                  for g, r in groups.items() if g in ("V-off", "V2-off", "S-off") and r.get("image")}
        out["canary"] = {"expected_source": "processor", "checks": checks, "ok": True}
    return out


def qwen_like_groups(case, other="zz"):
    return {"V-off": group_rec(image=image_info(case)), "V2-off": group_rec(image=image_info(case, scale=2)),
            "V-on": group_rec(sampling=ON, image=image_info(case)), "T-off": group_rec(),
            "S-off": group_rec(image=image_info(case, source_case=other)), "N-off": group_rec()}


def muse_like_probes(run, n=106):
    """V-off/V2-off/S-off all truncated (reasoning only), T-off parsed 70/n, V-on 51/n, N-off 97/n."""
    probes = []
    for i in range(n):
        case = f"m{i:03d}"
        trunc = dict(content=None, finish="length", reasoning="echo of the prompt", tokens=4096)
        groups = {"V-off": group_rec(image=image_info(case), **trunc),
                  "V2-off": group_rec(image=image_info(case, scale=2), **trunc),
                  "V-on": group_rec(sampling=ON, image=image_info(case), reasoning="r",
                                    **({} if i < 51 else dict(content="", finish="length", tokens=16384))),
                  "T-off": group_rec(reasoning="r", **({} if i < 70 else dict(content="", finish="length", tokens=4096))),
                  "S-off": (group_rec(status="skipped", skip_reason="no other puzzle of this size") if i == 0
                            else group_rec(image=image_info(case, source_case="zz"), **trunc)),
                  "N-off": group_rec(reasoning="r", **({} if i < 97 else dict(content="no json", finish="stop")))}
        probes.append(gprobe(case, run, groups))
    return probes


def grade_rows(probes, run, value=lambda probe, group: 0.9):
    """grades.jsonl rows as grade-probe writes them (the legacy keys), for every ok group."""
    rows = []
    for p in probes:
        for group, rec in p["groups"].items():
            if rec["status"] != "ok":
                continue
            obj, error = R.G.parse_response(rec["response"]["content"])
            parsed = obj is not None
            v = value(p, group) if parsed else None
            row = dict(run=run, uid=p["uid"], case=p["paired_case_id"], size=p["size"], band="medium",
                                 group=group, status="ok", parsed=parsed, parse_error=error,
                                 board_exact=bool(parsed and v == 1.0), p_star=bool(parsed and v >= 0.9),
                                 p_star_code=None if parsed else "unparsed")
            for key in R.SECONDARY:
                row[key] = v
            row.update(finish_reason=rec["response"]["finish_reason"],
                       completion_tokens=rec["response"]["usage"]["completion_tokens"], image_case=None)
            rows.append(row)
    return rows


def probe_shard(res, run, probes, rows=None):
    rows = rows if rows is not None else [row(vision_query(p["paired_case_id"])) for p in probes]
    return res.shard(run, rows, bench="perception_probe", profile="probe", probes={p["uid"]: p for p in probes})


def legacy_summary_keys(vf=False):
    keys = ["n", "parsed", "board_exact", "p_star", "area_acc_perm", "cells_all_layers_acc", "object_f1",
            "blocked_f1", "door_f1", "wall_f1"]
    return keys + (["clue_all_exact", "p_star_s2"] if vf else []) + ["p_star_codes"]


class ProbeGateTest(unittest.TestCase):
    def stats(self, n, parsed, truncated=0, requested=None):
        return R.probe_gate({"requested": n if requested is None else requested, "n": n, "parsed": parsed,
                             "truncated": truncated})

    def test_probe_gate_boundaries(self):
        for n, need in ((8, 7), (106, 93), (105, 92)):
            with self.subTest(n=n):
                self.assertEqual(self.stats(n, need)["need"], need)
                self.assertTrue(self.stats(n, need)["valid"])
                self.assertFalse(self.stats(n, need - 1)["valid"])
        # truncation at most 1/8 even when the truncated rows parse (a partial but parseable JSON)
        self.assertTrue(self.stats(8, 8, truncated=1)["valid"])
        gate = self.stats(8, 8, truncated=2)
        self.assertEqual((gate["valid"], gate["na_reason"], gate["max_truncated"]), (False, "protocol_truncation", 1))
        self.assertEqual(R.PROBE_GATE, (7, 8))
        self.assertEqual(R.CORE_PROBE_GROUPS, ("V-off", "T-off", "S-off"))

    def test_probe_gate_na_reasons(self):
        run = "x.probe.v"
        trunc = [gprobe(f"c{i}", run, {"V-off": group_rec(content=None, finish="length")}) for i in range(8)]
        self.assertEqual(R.probe_group_stats(trunc, "V-off")["na_reason"], "protocol_truncation")
        stop = [gprobe(f"c{i}", run, {"V-off": group_rec(content="no json")}) for i in range(8)]
        s = R.probe_group_stats(stop, "V-off")
        self.assertEqual((s["na_reason"], s["parse_errors"]), ("parse_failure", {"no JSON object with an 'areas' key": 8}))
        half = [gprobe(f"c{i}", run, {"V-off": group_rec(content=None, finish="length" if i % 2 else "stop")})
                for i in range(4)] + [gprobe(f"d{i}", run, {"V-off": group_rec()}) for i in range(4)]
        s = R.probe_group_stats(half, "V-off")
        self.assertEqual((s["parsed"], s["truncated"], s["na_reason"]), (4, 2, "protocol_truncation"))
        skipped = [gprobe(f"c{i}", run, {"S-off": group_rec(status="skipped", skip_reason="no other puzzle")})
                   for i in range(3)]
        s = R.probe_group_stats(skipped, "S-off")
        self.assertEqual((s["requested"], s["n"], s["valid"], s["na_reason"]), (3, 0, False, "no_responses"))
        s = R.probe_group_stats(skipped, "V-off")
        self.assertEqual((s["requested"], s["valid"], s["na_reason"]), (0, None, "not_run"))
        # The 'not in PROBE_GROUPS' placeholder never counts as requested, with or without groups_requested.
        self.assertEqual(R.probe_group_stats(skipped, "VF-off")["requested"], 0)
        old = [gprobe("c0", run, {"V-off": group_rec()}, requested=False)]
        self.assertEqual(R.probe_group_stats(old, "VF-off")["requested"], 0)
        self.assertEqual(R.probe_group_stats(old, "V-off")["requested"], 1)
        http = [gprobe(f"c{i}", run, {"V-off": group_rec(status="http_error" if i < 2 else "ok")}) for i in range(8)]
        s = R.probe_group_stats(http, "V-off")
        self.assertEqual((s["n"], s["parsed"], s["truncated"], s["http_error"], s["unparsed_not_truncated"]),
                         (8, 6, 0, 2, 2))
        self.assertEqual(s["na_reason"], "parse_failure")
        self.assertEqual(s["parse_rate"], "6/8")


class AcceptanceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.res = Results(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def probe_shard(self, run, probes, res=None):
        return probe_shard(res or self.res, run, probes)

    def test_noncore_group_invalid_does_not_fail_8(self):
        run = "qwen3.5-4b-think.probe.vision-smoke"
        probes = []
        for i in range(8):
            groups = qwen_like_groups(f"p{i}")
            groups["V-on"] = group_rec(content=None, finish="length", sampling=ON, image=image_info(f"p{i}"))
            groups["N-off"] = group_rec(content="{}")
            groups["V2-off"] = group_rec(content=None, finish="length", image=image_info(f"p{i}", scale=2))
            probes.append(gprobe(f"p{i}", run, groups))
        report, c = check([self.probe_shard(run, probes)])
        self.assertEqual(c[8]["status"], "PASS", c[8]["details"])
        self.assertTrue(report["ok"])
        self.assertEqual(sorted(x.split(" ")[1] for x in c[8]["details"]["noncore_invalid"]),
                         ["N-off:", "V-on:", "V2-off:"])
        self.assertEqual([r["group"] for r in c[8]["details"]["rates"]], ["V-off", "V2-off", "V-on", "T-off", "S-off", "N-off"])
        item = report["acceptance"]["measurement"]["items"][0]
        self.assertEqual({g: v["na_reason"] for g, v in item["noncore"].items()},
                         {"V2-off": "protocol_truncation", "V-on": "protocol_truncation", "N-off": "parse_failure"})
        self.assertTrue(all(v["valid"] for v in item["groups"].values()))
        self.assertIsNone(item["valid"])  # image dependence needs grades
        self.assertIn("image_dependence not evaluated (no grades)", item["reasons"][0])
        self.assertIsNone(report["measurement_valid"])
        index = R.grade_index(grade_rows(probes, run, lambda p, g: 0.1 if g == "S-off" else 0.95))
        with mock.patch.object(R, "_expected_commit", return_value=COMMIT):
            graded = R.run_checks([str(self.res.root / run / "local")], lab=FakeLab(), grades=list(index.values()))
        dep = graded["acceptance"]["measurement"]["items"][0]["image_dependence"]
        self.assertEqual((dep["n"], dep["k"], dep["v_gt_s"], dep["need"], dep["valid"]), (8, 8, 8, 7, True))
        self.assertTrue(graded["measurement_valid"])

    def test_core_group_not_run(self):
        # The legacy fixture: V-off, T-off, N-off, no S-off and no groups_requested.
        d = self.res.shard("m.probe.v", [row(vision_query("p0"))], bench="perception_probe", profile="probe",
                           probes={"p0-vision": probe("p0-vision", "m.probe.v")})
        report, c = check([d])
        self.assertEqual(c[8]["status"], "PASS")
        self.assertIn("S-off: not run", c[8]["details"]["notes"][0])
        item = report["acceptance"]["measurement"]["items"][0]
        self.assertIsNone(item["valid"])
        self.assertEqual(item["reasons"][0], "probe_default: S-off not run")
        self.assertIsNone(report["measurement_valid"])

    def test_check_report_v2_flags(self):
        d = self.res.good_vision_shard()
        report, c = check([d])
        self.assertEqual(report["schema"], "kit.vision-check/2")
        self.assertEqual([k for k in report][:6], ["schema", "ok", "execution_complete", "coverage_complete",
                                                   "measurement_valid", "acceptance"])
        self.assertEqual((report["execution_complete"], report["coverage_complete"], report["measurement_valid"]),
                         (True, True, True))
        self.assertEqual(report["ok"], report["execution_complete"] and c[8]["status"] != "FAIL")
        ids = [i["id"] for i in report["acceptance"]["execution"]["items"]]
        self.assertNotIn(8, ids)
        self.assertIn(14, ids)
        (d / "attempts" / "c1-vision" / "c1-vision.tokenize.jsonl").unlink()
        report, c = check([d])
        self.assertEqual((report["execution_complete"], report["ok"], report["measurement_valid"]), (False, False, True))
        self.assertIn("#5", report["acceptance"]["execution"]["reasons"][0])
        self.assertEqual(report["ok"], report["execution_complete"] and c[8]["status"] != "FAIL")

    def test_s2_row_breaks_execution(self):
        q = vision_query("c1")
        q["prompt_uid"], q["murdoku_view"] = "c1-vision-full", "full"
        report, _ = check([self.res.shard("m.native.vision-full-smoke", [row(q)], pre=preflight())])
        self.assertFalse(report["execution_complete"])
        self.assertTrue(any(r.startswith("#14") for r in report["acceptance"]["execution"]["reasons"]))

    def test_coverage_items(self):
        d = self.res.good_vision_shard(records={"c1-vision": episode("c1-vision")})
        report, _ = check([d])
        item = report["acceptance"]["coverage"]["items"][0]
        self.assertEqual((report["coverage_complete"], item["missing"]), (False, ["c2-vision"]))
        self.assertEqual(report["measurement_valid"], False)
        extra = Results(Path(self.tmp.name) / "x").good_vision_shard(
            records={u: episode(u) for u in ("c1-vision", "c2-vision", "c3-vision")})
        report, _ = check([extra])
        self.assertEqual(report["acceptance"]["coverage"]["items"][0]["extra"], ["c3-vision"])
        self.assertFalse(report["coverage_complete"])
        run = "m.probe.v"
        probes = [gprobe(f"p{i}", run, qwen_like_groups(f"p{i}")) for i in range(7)]
        probes.append(gprobe("p7", run, dict(qwen_like_groups("p7"), **{
            "S-off": group_rec(status="skipped", skip_reason="no other puzzle of this size")})))
        report, _ = check([self.probe_shard(run, probes, Results(Path(self.tmp.name) / "s"))])
        item = report["acceptance"]["coverage"]["items"][0]
        self.assertEqual((item["item"], item["complete"], item["skipped"]), ("probe", True, {"S-off": ["p7-vision"]}))
        probes[0]["groups"]["V-on"] = group_rec(status="http_error", sampling=ON)
        report, _ = check([self.probe_shard(run, probes, Results(Path(self.tmp.name) / "h"))])
        item = report["acceptance"]["coverage"]["items"][0]
        self.assertEqual((item["complete"], item["http_error"]), (False, {"p0-vision": ["V-on"]}))
        unknown = Results(Path(self.tmp.name) / "u").good_vision_shard()
        Path(json.loads((unknown / "manifest.json").read_text())["input"]).unlink()
        report, _ = check([unknown])
        self.assertIsNone(report["coverage_complete"])
        self.assertIn("planned rows unknown; pass --queries", report["acceptance"]["coverage"]["reasons"][0])

    def test_cmd_check_prints_the_flags(self):
        d = self.res.good_vision_shard()
        stdout = io.StringIO()
        with mock.patch.object(R, "_expected_commit", return_value=COMMIT), contextlib.redirect_stdout(stdout):
            self.assertEqual(R.main(["check", str(d)]), 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(lines[-4:], ["execution_complete: true", "coverage_complete: true", "measurement_valid: true", "OK"])


class GradeSummaryTest(unittest.TestCase):
    ROWS = [{"parsed": True, "board_exact": True, "p_star": True, "p_star_code": "unique", "area_acc_perm": 1.0,
             "cells_all_layers_acc": 0.5, "object_f1": 1.0, "blocked_f1": 0.5, "door_f1": 1.0, "wall_f1": 0.25},
            {"parsed": False, "board_exact": False, "p_star": False, "p_star_code": "unparsed", "area_acc_perm": None,
             "cells_all_layers_acc": None, "object_f1": None, "blocked_f1": None, "door_f1": None, "wall_f1": None},
            {"parsed": True, "board_exact": False, "p_star": False, "p_star_code": "multiple", "area_acc_perm": 0.5,
             "cells_all_layers_acc": 0.25, "object_f1": 0.0, "blocked_f1": 1.0, "door_f1": 0.5, "wall_f1": 0.75}]

    def test_group_summary_backward_compatible(self):
        s = R._group_summary(self.ROWS)
        self.assertEqual(list(s), legacy_summary_keys())
        self.assertEqual(s, {"n": 3, "parsed": 2, "board_exact": 1, "p_star": 1, "area_acc_perm": 0.75,
                             "cells_all_layers_acc": 0.375, "object_f1": 0.5, "blocked_f1": 0.75, "door_f1": 0.75,
                             "wall_f1": 0.5, "p_star_codes": {"unique": 1, "unparsed": 1, "multiple": 1}})

    def _grade(self, probes, run):
        """cmd_grade_probe with G.grade / G.solvable / the lab assertion patched (lab-free)."""
        def grade(obj, query):
            v = None if obj is None else 1.0
            return dict({k: v for k in R.SECONDARY}, board_exact=obj is not None, size="6x6")

        def solvable(obj, query, time_limit_s=20.0):
            return {"solvable": obj is not None, "code": "unique" if obj is not None else "unparsed"}

        tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp))
        d = probe_shard(Results(tmp), run, probes)
        queries = Path(tmp) / "q.jsonl"
        queries.write_text("".join(json.dumps(row(vision_query(p["paired_case_id"]))) + "\n" for p in probes))
        out = Path(tmp) / "grades"
        import lab_commit
        with mock.patch.object(R.G, "grade", side_effect=grade), mock.patch.object(R.G, "solvable", side_effect=solvable), \
                mock.patch.object(lab_commit, "assert_lab_commit", return_value={"commit": COMMIT, "source": "git"}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(["grade-probe", str(d), "--queries", str(queries), "--out", str(out)]), 0)
        rows = [json.loads(line) for line in (out / "grades.jsonl").read_text().splitlines()]
        return rows, json.loads((out / "grade_summary.json").read_text()), (out / "grade_summary.md").read_text()

    @unittest.skipUnless(HAVE_LAB_COMMIT, "lab_commit.py is not importable")
    def test_grade_probe_file_new_fields(self):
        run = "m.probe.v"
        probes = muse_like_probes(run, n=8)
        rows, summary, md = self._grade(probes, run)
        by = {(r["uid"], r["group"]): r for r in rows}
        v = by[("m000-vision", "V-off")]
        for key in ("truncated", "max_tokens", "thinking", "temperature", "content_empty", "reasoning_nonempty",
                    "image_width", "image_height", "image_tokens"):
            self.assertIn(key, v)
        self.assertEqual((v["truncated"], v["max_tokens"], v["thinking"], v["temperature"], v["content_empty"],
                          v["reasoning_nonempty"], v["image_width"], v["image_height"], v["image_tokens"]),
                         (True, 4096, False, 0.0, True, True, 880, 1357, 1178))
        t = by[("m000-vision", "T-off")]
        self.assertEqual((t["truncated"], t["image_width"], t["image_tokens"]), (False, None, None))
        legacy = (["run", "uid", "case", "size", "band", "group", "status", "parsed", "parse_error", "board_exact",
                   "p_star", "p_star_code"] + list(R.SECONDARY) + ["finish_reason", "completion_tokens", "image_case"])
        self.assertEqual(list(v)[:len(legacy)], legacy)  # new keys only after every older one
        group = summary["runs"][run]["groups"]["V-off"]
        self.assertEqual(list(group["all"]), legacy_summary_keys())
        self.assertEqual((group["validity"]["valid"], group["validity"]["na_reason"]), (False, "protocol_truncation"))
        self.assertIn("| m.probe.v | V-off | all | 8 | 0 | 8 | N/A (protocol truncation) | N/A (protocol truncation) |", md)
        self.assertIn("| m.probe.v | N-off | all | 8 | 8 | 0 | yes | 8 | 8 |", md)


class ProbeStatsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def setup_run(self, run, probes, grades=None):
        d = probe_shard(Results(self.root / run), run, probes)
        queries = self.root / f"{run}.q.jsonl"
        queries.write_text("".join(json.dumps(row(vision_query(p["paired_case_id"]))) + "\n" for p in probes))
        gpath = self.root / f"{run}.grades.jsonl"
        gpath.write_text("".join(json.dumps(r) + "\n" for r in (grades if grades is not None else grade_rows(probes, run))))
        return d, queries, gpath

    def run_stats(self, d, queries, gpath, *extra):
        out = self.root / "out"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = R.main(["probe-stats", str(d), "--grades", str(gpath), "--queries", str(queries), "--out", str(out),
                           *extra])
        report = json.loads((out / "probe_validity.json").read_text()) if code == 0 else None
        return code, report

    def test_probe_stats_muse_like(self):
        run = "muse-like.probe.vision106"
        code, report = self.run_stats(*self.setup_run(run, muse_like_probes(run)))
        self.assertEqual(code, 0)
        g = report["groups"]
        self.assertEqual({k: (v["parsed"], v["truncated"], v["n"]) for k, v in g.items()},
                         {"V-off": (0, 106, 106), "V2-off": (0, 106, 106), "V-on": (51, 55, 106),
                          "T-off": (70, 36, 106), "S-off": (0, 105, 105), "N-off": (97, 0, 106)})
        self.assertIsNone(g["V-off"]["metrics"])
        self.assertIsNone(g["V-off"]["parsed_only"])
        self.assertEqual((g["T-off"]["parsed_only"]["k"], g["T-off"]["parsed_only"]["comparable"]), (70, False))
        self.assertEqual(g["V-off"]["na_reason"], "protocol_truncation")
        self.assertEqual((g["V-off"]["reasoning_nonempty"], g["V-off"]["content_empty"]), (106, 106))
        self.assertEqual(g["S-off"]["skip_reasons"], {"m000-vision": "no other puzzle of this size"})
        self.assertEqual(g["V-on"]["sampling"], {"thinking": [True], "temperature": [1.0], "max_tokens": [16384]})
        self.assertEqual(g["N-off"]["unparsed_not_truncated"], 9)
        self.assertTrue(g["N-off"]["valid"])
        self.assertNotIn("_rows", g["V-off"])
        rl = report["run_level"]
        self.assertFalse(rl["probe_default_valid"])
        self.assertTrue(rl["format_control_failed"])
        self.assertEqual(rl["reasons"], [
            "probe_default: V-off parsed 0/106 < 93 (protocol_truncation)",
            "probe_default: T-off parsed 70/106 < 93 (protocol_truncation)",
            "probe_default: S-off parsed 0/105 < 92 (protocol_truncation)",
            "probe_default: image_dependence N/A (input_na:V-off)"])
        for name in ("image_dependence", "scale_effect_pstar", "v_on_vs_v_off", "pstar_vs_V_episode"):
            self.assertEqual(report["derived"][name]["na_reason"], "input_na:V-off", name)
        md = (self.root / "out" / "probe_validity.md").read_text()
        self.assertIn("| V-off | primary perception measure | 0/106 | 106/106 | 93 | N/A (protocol truncation) |", md)
        self.assertIn("(non-comparable)", md)

    def test_probe_stats_qwen_like(self):
        run = "qwen-like.probe.vision106"
        probes = [gprobe(f"q{i:02d}", run, qwen_like_groups(f"q{i:02d}")) for i in range(16)]

        def value(p, group):
            i = int(p["paired_case_id"][1:])
            return {"S-off": 0.1, "V2-off": 0.95}.get(group, 0.95 if i < 4 else 0.5)
        grades = grade_rows(probes, run, value)
        code, report = self.run_stats(*self.setup_run(run, probes, grades))
        self.assertEqual(code, 0)
        members = [r for r in grades if r["group"] == "V-off"]
        self.assertEqual(report["groups"]["V-off"]["metrics"], _json(R._group_summary(members)))
        self.assertEqual(list(report["groups"]["V-off"]["metrics"]), legacy_summary_keys())
        self.assertTrue(report["run_level"]["probe_default_valid"])
        dep = report["derived"]["image_dependence"]
        self.assertEqual((dep["n"], dep["k"], dep["v_gt_s"], dep["need"], dep["valid"]), (16, 16, 16, 14, True))
        scale = report["derived"]["scale_effect_pstar"]
        self.assertEqual((scale["n"], scale["a"], scale["b"], scale["a_only"], scale["b_only"]), (16, 4, 16, 0, 12))
        self.assertAlmostEqual(scale["mcnemar_p"], 2 / 2 ** 12)
        self.assertEqual(report["derived"]["pstar_vs_V_episode"]["na_reason"], "no_episodes")
        self.assertIn("not a thinking effect", report["derived"]["v_on_vs_v_off"]["caveat"])
        with open(self.root / "out" / "probe_validity.csv", newline="") as handle:
            self.assertEqual([r["group"] for r in csv.DictReader(handle)],
                             ["V-off", "V2-off", "V-on", "T-off", "S-off", "N-off"])

    def test_probe_stats_grades_mismatch(self):
        def probes(run):
            return [gprobe(f"q{i}", run, qwen_like_groups(f"q{i}")) for i in range(8)]
        good = probes("m0.probe.v")
        self.assertEqual(self.run_stats(*self.setup_run("m0.probe.v", good))[0], 0)
        for run, alter in (("m1.probe.v", lambda rows: [dict(rows[0], parsed=False)] + rows[1:]),  # parsed differs
                           ("m2.probe.v", lambda rows: rows[1:]),  # a missing row
                           ("m3.probe.v", lambda rows: rows * 2)):  # duplicate rows
            with self.subTest(run=run):
                p = probes(run)
                self.assertEqual(self.run_stats(*self.setup_run(run, p, alter(grade_rows(p, run))))[0], 2)


def _json(value):
    return json.loads(json.dumps(value))


def vt_query(case):
    return VP.append_block(row(vision_query(case)), BLOCK, "-vt")


class ImageStatsTest(unittest.TestCase):
    def build(self, tmp, *, bad_url=False, bad_sha=False):
        res = Results(tmp)
        run = "m.probe.vision8"
        cases = ["c1", "c2"]
        probes = [gprobe(c, run, qwen_like_groups(c)) for c in cases]
        if bad_sha:
            probes[0]["groups"]["V-on"]["image"]["sha256"] = "0" * 64
        probe_shard(res, run, probes)
        info = {"model": "org/m", "revision": "abc", "processor_class": "Qwen2VLImageProcessor", "transformers": "5.17.0",
                "merge_size": 2, "grids": {"880x1357": [1, 96, 62]}}
        pre = preflight(expected_info=info)
        v_rows = [row(vision_query(c)) for c in cases]
        if bad_url:
            v_rows[1]["query"]["messages"][1]["content"][1]["image_url"]["url"] = "images/other.png"
        v = res.shard("m.native.vision8", v_rows, pre=pre, records={f"{c}-vision": episode(f"{c}-vision") for c in cases})
        vt = res.shard("m.native.vision8vt", [vt_query(c) for c in cases], pre=pre,
                       records={f"{c}-vision-vt": episode(f"{c}-vision-vt", frames=0) for c in cases})
        for d, suffix, frames in ((v, "-vision", 1), (vt, "-vision-vt", 0)):
            for c in cases:
                uid = c + suffix
                (d / "attempts" / uid / f"{uid}.vision_audit.json").write_text(json.dumps({"frames": frames}))
        queries = Path(tmp) / "q.jsonl"
        queries.write_text("".join(json.dumps(r) + "\n" for r in v_rows + [vt_query(c) for c in cases]))
        receipt = Path(tmp) / "receipt.json"
        receipt.write_text(json.dumps({"files": {f"images/{c}.png": hashlib.sha256(c.encode()).hexdigest()
                                                 for c in cases}}))
        return [str(Path(tmp) / r) for r in (run, "m.native.vision8", "m.native.vision8vt")], queries, receipt

    def run_image_stats(self, tmp, **kw):
        dirs, queries, receipt = self.build(tmp, **kw)
        out = Path(tmp) / "out"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = R.main(["image-stats", *dirs, "--queries", str(queries), "--receipt", str(receipt), "--out", str(out)])
        return code, (json.loads((out / "image_stats.json").read_text()) if code == 0 else None)

    def test_image_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, report = self.run_image_stats(tmp)
        self.assertEqual(code, 0)
        c = report["conditions"]
        self.assertEqual(list(c), ["probe V-off", "probe V2-off", "probe V-on", "probe S-off", "V", "VT"])
        self.assertEqual(c["probe V-off"]["png_sizes"], {"880x1357": 2})
        self.assertEqual(c["probe V2-off"]["png_sizes"], {"1760x2714": 2})
        self.assertEqual(c["probe V2-off"]["scale"], "2x nearest-neighbour upscale of the published PNG")
        self.assertEqual(c["probe V2-off"]["tokens"], {"median": 4712, "min": 4712, "max": 4712,
                                                       "source": "processor (probe canary)"})
        self.assertEqual(c["probe V-off"]["canary_measured_eq_expected"], 2)
        self.assertNotIn("canary_measured_eq_expected", c["probe V-on"])
        self.assertEqual(c["V"]["join"], {"no_probe_record": [], "url_eq_probe_v_off_source": "2/2",
                                          "sha_v_on_eq_v_off": "2/2", "sha_receipt_eq_v_off": "2/2"})
        self.assertEqual((c["V"]["tokens_equal_probe_v_off"], c["V"]["frames"]["total"], c["VT"]["frames"]["total"]),
                         (2, 2, 0))
        self.assertEqual(c["V"]["first_turn_prompt_tokens"], {"median": 100, "min": 100, "max": 100})
        p = report["processor"]
        self.assertEqual((p["processor_class"], p["merge_size"], p["pixel_limits"]), ("Qwen2VLImageProcessor", 2, None))
        self.assertIn("not recorded", p["pixel_limits_note"])
        self.assertEqual(set(p["formula_matches_processor"].values()), {True})

    def test_image_stats_median_over_puzzles(self):
        images = [(10, 10, 5), (10, 10, 5), (20, 20, 9)]
        s = R.image_summary(images, "x", "y")
        self.assertEqual(s["tokens"]["median"], 5)  # over 3 puzzles, not over the 2 distinct sizes
        self.assertEqual(s["observation"]["pixel_range_ratio"], 4.0)

    def test_image_stats_join_mismatch(self):
        for kw in ({"bad_url": True}, {"bad_sha": True}):
            with self.subTest(**kw), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(self.run_image_stats(tmp, **kw)[0], 2)


def scored(solved=False, placement_exact=False, complete=True, violations=0, clues=True, answer_correct=False,
           parsed="A", raw="A", matches=False):
    return {"solved": solved, "placement_exact": placement_exact, "placement_complete": complete,
            "base_rule_violations": violations, "clues_all_satisfied": clues, "answer_correct": answer_correct,
            "answer_parsed": parsed, "answer_raw": raw, "verdict_matches_own_placement": matches}


def outcome(score, *, termination="terminal", submit=5, turns=10, events=None):
    return {"result": {"case_id": "u", "reward": 0.0, "termination": termination, "submit_turn": submit, "turns": turns,
                       "score": score}, "events": events or []}


def protocol_events(n_protocol, n_turns):
    out = []
    for i in range(n_turns):
        if i < n_protocol:
            out.append({"turn": i, "tool_calls": [], "observations": [{"error": "No native tool call provided"}]})
        else:
            out.append({"turn": i, "tool_calls": [call(i, "murdoku", action="check")], "observations": [{"done": False}]})
    return out


class FailureTaxonomyTest(unittest.TestCase):
    def test_failure_taxonomy_precedence(self):
        cases = {
            "solved": outcome(scored(solved=True, placement_exact=True, answer_correct=True)),
            "infrastructure": {"result": {"case_id": "u", "reward": None,
                                          "termination": "request_or_environment_failure"}, "events": []},
            "correct_placement_verdict_unparsed": outcome(scored(placement_exact=True, parsed=None, raw='{"x": 1}')),
            "correct_placement_wrong_verdict": outcome(scored(placement_exact=True)),
            "wrong_placement_submitted": outcome(scored()),
            "episode_timeout": outcome(scored(), termination="episode_timeout", submit=None),
            "generation_or_context_limit": outcome(scored(), termination="context_limit", submit=None),
            "turn_limit_tool_protocol": outcome(scored(), termination="turn_limit", submit=None, turns=50,
                                                events=protocol_events(25, 50)),
            "turn_limit_other": outcome(scored(), termination="turn_limit", submit=None, turns=50,
                                        events=protocol_events(24, 50)),
            "unsubmitted_other": outcome(scored(), termination="something_else", submit=None),
        }
        profiles = []
        for expected, record in cases.items():
            p = R.episode_profile(record, "V")
            self.assertEqual(p["primary"], expected)
            profiles.append((expected, "run/shard", p))
        self.assertEqual(tuple(cases), R.FAILURE_TYPES)
        subtypes = {"incomplete_placement": scored(complete=False, violations=2, clues=False),
                    "base_rule_violation": scored(violations=1, clues=False, answer_correct=True),
                    "clue_violation": scored(clues=False, answer_correct=True),
                    "correct_verdict_wrong_grid": scored(answer_correct=True),
                    "wrong_complete_placement": scored()}
        for expected, score in subtypes.items():
            p = R.episode_profile(outcome(score), "V")
            self.assertEqual((p["primary"], p["subtype"]), ("wrong_placement_submitted", expected))
        self.assertEqual(tuple(subtypes), R.WRONG_PLACEMENT_SUBTYPES)
        # Not submitted with every placement right: a turn-limit type, never a correct-placement type.
        p = R.episode_profile(outcome(scored(placement_exact=True), termination="turn_limit", submit=None, turns=50,
                                      events=protocol_events(0, 50)), "V")
        self.assertEqual(p["primary"], "turn_limit_other")
        p = R.episode_profile(outcome(scored(), termination="turn_limit", submit=None, turns=50,
                                      events=protocol_events(25, 50)), "V")
        self.assertEqual((p["protocol_error_turns"], p["flags"]["no_native_call"]), (25, True))
        # Non-exclusive flags: no_native_call and python_exception in one episode.
        events = protocol_events(1, 2)
        events[1]["tool_calls"] = [call(9, "run_python", code="1/0")]
        events[1]["observations"] = [{"error": "ZeroDivisionError", "traceback": "..."}]
        p = R.episode_profile(outcome(scored(raw=" c8 "), events=events), "V")
        self.assertTrue(p["flags"]["no_native_call"] and p["flags"]["python_exception"])
        self.assertTrue(p["flags"]["answer_is_coordinate"])
        anomaly = R.episode_profile(outcome(scored(), termination="turn_limit", submit=3), "V")
        profiles.append(("x", "run/shard", anomaly))
        table = R.failure_table(profiles)
        self.assertEqual(sum(table["primary"].values()), table["n"])
        self.assertEqual(table["anomalies"][0]["issue"], "submitted True but termination 'turn_limit'")
        self.assertEqual(table["strict_solved"], 1)
        self.assertEqual(table["cases"]["infrastructure"], ["infrastructure"])

    def test_observation_class_order(self):
        hint = R.ARGUMENT_HINT
        murdoku, workspace = call(0, "murdoku", action="place"), call(1, "workspace", action="write")
        self.assertEqual(R.observation_class(None, {"error": "TimeoutError: Python execution exceeded 120 s",
                                                    "traceback": "..."}), "python_timeout")
        self.assertEqual(R.observation_class(murdoku, {"error": "x", "traceback": "...", "hint": hint}),
                         "python_exception")
        self.assertEqual(R.observation_class(murdoku, {"error": "cell must be a coordinate such as b1", "hint": hint}),
                         "arg_validation_harness")
        self.assertEqual(R.observation_class(call(2, "case_note"), {"error": "note must be an object", "hint": hint}),
                         "arg_validation_harness")
        self.assertEqual(R.observation_class(workspace, {"error": "cell must be a coordinate such as b1", "hint": hint}),
                         "arg_validation_other_tool")
        self.assertEqual(R.observation_class(None, {"error": "unknown tool"}), "unknown_tool")
        self.assertEqual(R.observation_class(None, {"error": "Episode already ended."}), "after_episode_end")
        self.assertEqual(R.observation_class(None, {"error": {"nested": 1}}), "other_error")  # non-string error

    def test_failures_cli_and_validation_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Results(tmp)
            bad = episode("c1-vision")
            bad["events"][1]["observations"][0] = {"error": "cell must be a coordinate such as b1", "hint": R.ARGUMENT_HINT}
            records = {"c1-vision": bad, "c2-vision": episode("c2-vision", solved=False)}
            for r in records.values():
                r["result"]["score"].update(placement_exact=r["result"]["score"]["solved"], answer_correct=True,
                                            answer_parsed="A", placement_complete=True, clues_all_satisfied=True,
                                            base_rule_violations=0)
            d = res.shard("m.native.vision8", [row(vision_query(c)) for c in ("c1", "c2")], pre=preflight(),
                          records=records)
            queries = Path(tmp) / "q.jsonl"
            queries.write_text("".join(json.dumps(row(vision_query(c))) + "\n" for c in ("c1", "c2")))
            out = Path(tmp) / "f"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(R.main(["failures", str(d), "--queries", str(queries), "--out", str(out)]), 0)
            report = json.loads((out / "failures.json").read_text())
            cases = (out / "cases.jsonl").read_text().splitlines()
            _, c = check([d])
        t = report["models"]["m"]["V"]
        self.assertEqual((t["n"], t["strict_solved"], t["primary"]["wrong_placement_submitted"]), (2, 1, 1))
        self.assertEqual(t["wrong_placement_subtypes"]["correct_verdict_wrong_grid"], 1)
        self.assertEqual(t["totals"]["vision_validation_errors"],
                         c[11]["details"]["m.native.vision8"]["vision_validation_errors"])
        self.assertEqual(t["totals"]["error_observations"]["arg_validation_harness"], 1)
        self.assertEqual(len(cases), 2)


class RevalidateTest(unittest.TestCase):
    def test_revalidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Results(tmp)
            v = res.good_vision_shard(run="muse-like.native.vision8")
            run = "muse-like.probe.vision8"
            probes = muse_like_probes(run, n=8)
            p = probe_shard(res, run, probes)
            dirs = [str(v.parent), str(p.parent)]
            queries = Path(tmp) / "q.jsonl"
            queries.write_text("".join(json.dumps(row(vision_query(x["paired_case_id"]))) + "\n" for x in probes)
                               + "".join(json.dumps(row(vision_query(c))) + "\n" for c in ("c1", "c2")))
            legacy_dir = Path(tmp) / "old"
            legacy_dir.mkdir()
            report, _ = check(dirs)
            report["schema"] = "kit.vision-check/1"
            for key in ("execution_complete", "coverage_complete", "measurement_valid", "acceptance"):
                report.pop(key)
            eight = next(c for c in report["checks"] if c["id"] == 8)
            eight.update(status="REPORT", details={"problems": [], "rates": []})
            report["ok"] = True
            checks_path = legacy_dir / "checks.json"
            checks_path.write_text(json.dumps(report, indent=2))
            completion = legacy_dir / "completion.json"
            completion.write_text(json.dumps({"commands": {"grade_probe": 0, "check": 0, "check_raw": 1},
                                              "episodes": {"V": {"expected": 2, "valid": 2, "solved": 2}},
                                              "complete": True}))
            grades = legacy_dir / "grades.jsonl"
            grades.write_text("".join(json.dumps(r) + "\n" for r in grade_rows(probes, run)))
            before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (checks_path, completion, grades)}
            out = Path(tmp) / "new" / "checks.json"
            args = ["revalidate", *dirs, "--queries", str(queries), "--checks", str(checks_path),
                    "--completion", str(completion), "--grades", str(grades)]
            with mock.patch.object(R, "_expected_commit", return_value=COMMIT), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(R.main(args + ["--out", str(out)]), 0)
                self.assertEqual(R.main(args + ["--out", str(checks_path)]), 2)
                self.assertEqual(R.main(args + ["--out", str(legacy_dir / "sub" / "checks.json")]), 2)
            new = json.loads(out.read_text())
            after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (checks_path, completion, grades)}
        self.assertEqual(before, after)
        self.assertFalse((legacy_dir / "sub").exists())
        legacy_checks = {c["id"]: c for c in report["checks"]}
        new_checks = {c["id"]: c for c in new["checks"]}
        self.assertEqual(new_checks[8]["status"], "FAIL")
        for number in range(1, 20):
            if number != 8:
                self.assertEqual(new_checks[number], _json(legacy_checks[number]), number)
        self.assertEqual(new["check_sources"]["8"], "recomputed")
        self.assertEqual(set(v for k, v in new["check_sources"].items() if k != "8"), {"carried_over"})
        self.assertEqual(new["local_recompute"], {str(n): "same" for n in (2, 3, 4, 9, 10, 11)})
        self.assertEqual((new["legacy"]["ok"], new["legacy"]["completion_complete"], new["legacy"]["check_8_status"]),
                         (True, True, "REPORT"))
        self.assertEqual((new["ok"], new["execution_complete"], new["coverage_complete"], new["measurement_valid"]),
                         (False, True, True, False))
        self.assertNotIn("command:check_raw", [i["id"] for i in new["acceptance"]["execution"]["items"]])
        self.assertEqual(new["schema"], "kit.vision-check/2")

    def test_path_normalizer_and_completion_layouts(self):
        shard = {"dir": "/tmp/x/results/run.a/shard-01-123"}
        norm = R.path_normalizer([shard])
        self.assertEqual(norm({"/tmp/ice1/r/run.a/shard-01-123": ["/tmp/q/run.a/shard-01-123/attempts/x.json",
                                                                        "uid: kept"]}),
                         {"run.a/shard-01-123": ["run.a/shard-01-123/attempts/x.json", "uid: kept"]})
        flash = {"episodes": {"m.native.vision106": {"expected": 106, "valid": 106, "solved": 75}}}
        self.assertEqual(R._completion_episodes(flash, {"m.native.vision106": "V"})["V"]["solved"], 75)
        order = {"episodes": {"V": {"expected": 1, "valid": 1, "solved": 0, "extra": []}}}
        self.assertEqual(R._completion_episodes(order, {})["V"]["extra"], [])
        with self.assertRaises(R.ReportError):
            R._completion_episodes({"episodes": {"other": {}}}, {})

    def test_canonical_merge_matches_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            failure = {"result": {"case_id": "c1-vision", "reward": None, "termination": "request_or_environment_failure"},
                       "events": []}
            first = Results(Path(tmp) / "a").good_vision_shard(run="m.native.v", records={"c1-vision": failure,
                                                                                          "c2-vision": episode("c2-vision")})
            second = Path(tmp) / "a" / "m.native.v" / "rerun"
            (second / "attempts" / "c1-vision").mkdir(parents=True)
            (second / "manifest.json").write_text(json.dumps({"run_name": "m.native.v", "started_at": "2026-10-20",
                                                              "bench_module": "vision_bench"}))
            (second / "attempts" / "c1-vision" / "c1-vision.json").write_text(json.dumps(episode("c1-vision")))
            shards = R.load_shards([str(first.parent)], {})
            canonical = R.canonical_episodes(shards)
            R.assert_canonical_matches_summarize(shards, canonical)
            self.assertEqual(R._shard_label(canonical["m.native.v"]["c1-vision"][0]), "m.native.v/rerun")
            runs, duplicates = R.probe_records(shards)
            self.assertEqual((runs, duplicates), ({}, {}))


class AsciiTest(unittest.TestCase):
    CJK = __import__("re").compile("[%s-%s%s-%s]" % (chr(0x3000), chr(0x9fff), chr(0xff00), chr(0xffef)))

    def test_new_cli_help_ascii(self):
        for command in ("check", "compare", "grade-probe", "probe-stats", "image-stats", "failures", "revalidate"):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit):
                R.main([command, "--help"])
            self.assertFalse(self.CJK.search(stdout.getvalue()), command)
        kit = Path(__file__).resolve().parents[1]
        for name in ("vision_report.py", "tests/test_vision_report.py", "tests/test_vision_e2e.py", "README.md"):
            text = (kit / name).read_text(encoding="utf-8")
            self.assertFalse(self.CJK.search(text), name)


@unittest.skipUnless(HAVE_LAB, "murdoku_lab is not importable (run with the lab venv, see README)")
@unittest.skipUnless(HAVE_LAB_COMMIT, "lab_commit.py is not importable")
@unittest.skipUnless(SMOKE9.is_file(), "set KIT_TEST_DATA to a directory with validation.smoke9.both.jsonl")
class LabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = [json.loads(line) for line in SMOKE9.read_text().splitlines()]
        cls.v = {r["query"]["paired_case_id"]: r for r in rows if r["query"]["murdoku_observation"] == "vision"}

    def test_grade_probe(self):
        import probe_grading as G

        q = self.v["3ab77f3db998dc35"]["query"]
        other = G.truth(self.v["1d9e75b35bfe6318"]["query"])
        missed = G.truth(q)
        missed["blocked"] = missed["blocked"][1:]  # one crossed-circle mark missed: not exact, still solvable
        run = "qwen3.8-27b-think.probe.vision-smoke"
        groups = {"V-off": json.dumps(G.truth(q)), "T-off": "```json\n" + json.dumps(G.truth(q)) + "\n```",
                  "S-off": json.dumps(other), "N-off": json.dumps({"areas": []}), "V2-off": json.dumps(missed),
                  "V-on": "<think>hm</think>no json here"}
        p = {"schema": "kit.probe-result/1", "uid": "3ab77f3db998dc35-vision", "paired_case_id": "3ab77f3db998dc35",
             "size": "6x6", "band": "medium", "run_name": run, "canary": {"ok": True},
             "groups": {g: {"status": "ok", "response": {"content": c, "finish_reason": "stop",
                                                          "usage": {"completion_tokens": 9}}} for g, c in groups.items()}}
        p["groups"]["VF-off"] = {"status": "skipped"}
        with tempfile.TemporaryDirectory() as tmp:
            d = Results(tmp).shard(run, [self.v["3ab77f3db998dc35"]], bench="perception_probe", profile="probe",
                                   probes={"3ab77f3db998dc35-vision": p})
            out = Path(tmp) / "grades"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(R.main(["grade-probe", str(d), "--queries", str(SMOKE9), "--out", str(out)]), 0)
            grades = {r["group"]: r for r in map(json.loads, (out / "grades.jsonl").read_text().splitlines())}
            summary = json.loads((out / "grade_summary.json").read_text())
        self.assertEqual(sorted(grades), ["N-off", "S-off", "T-off", "V-off", "V-on", "V2-off"])
        self.assertEqual((grades["V-off"]["board_exact"], grades["V-off"]["p_star"]), (True, True))
        self.assertEqual((grades["T-off"]["board_exact"], grades["T-off"]["p_star"]), (True, True))
        self.assertEqual((grades["S-off"]["board_exact"], grades["S-off"]["parsed"]), (False, True))
        self.assertEqual((grades["N-off"]["parsed"], grades["N-off"]["board_exact"], grades["N-off"]["p_star"]),
                         (True, False, False))
        self.assertEqual((grades["V2-off"]["board_exact"], grades["V2-off"]["blocked_exact"], grades["V2-off"]["p_star"]),
                         (False, False, True))
        self.assertEqual((grades["V-on"]["parsed"], grades["V-on"]["p_star_code"]), (False, "unparsed"))
        self.assertEqual(summary["rebuild_version"], "kit-rebuild/2")
        self.assertEqual(summary["runs"][run]["groups"]["V-off"]["all"]["p_star"], 1)
        self.assertEqual(summary["runs"][run]["canary"], {"ok": 1})

    def test_check_vt_with_the_real_block(self):
        q = copy.deepcopy(self.v["3ab77f3db998dc35"])
        import probe_grading as G

        vt = VP.append_block(q, G.scene_block(q["query"]), "-vt")
        uid = "3ab77f3db998dc35-vision-vt"
        with tempfile.TemporaryDirectory() as tmp:
            d = Results(tmp).shard("m.native.vision-smoke", [vt], pre=preflight(), records={uid: episode(uid)},
                                   frames={uid: 1}, logs={uid: tokenize_log()})
            c = check([d], lab=R.LazyLab())[1]
            self.assertEqual(c[7]["status"], "PASS", c[7])
            bad = VP.append_block(q, G.scene_block(q["query"]).replace("A1", "A2", 1), "-vt")
            d2 = Results(Path(tmp) / "b").shard("m.native.vision-smoke", [bad], pre=preflight(),
                                                records={uid: episode(uid)}, frames={uid: 1}, logs={uid: tokenize_log()})
            c2 = check([d2], lab=R.LazyLab())[1]
        self.assertIn("not the true COMPACT SCENE block", c2[7]["details"]["problems"][0])


if __name__ == "__main__":
    unittest.main()
