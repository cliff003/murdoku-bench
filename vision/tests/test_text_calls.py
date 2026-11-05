"""Tests for text_calls.py: the msb-v2 text fallback grammar schema-call-literal/1.

Standard library only; runs in the stdlib suite (python3 -m unittest discover -s tests) and, unchanged,
under the lab Python. Fixtures: tests/fixtures/tool_schemas_52f85f1.json (the pinned lab's text and
vision tool schemas) and tests/fixtures/text_calls_cases.json (hand-written cases in the shapes of the
baseline corpus).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
sys.path.insert(0, str(KIT))

import text_calls  # noqa: E402

SCHEMAS = json.loads((TESTS / "fixtures" / "tool_schemas_52f85f1.json").read_text(encoding="utf-8"))
CASES = json.loads((TESTS / "fixtures" / "text_calls_cases.json").read_text(encoding="utf-8"))
TEXT, VISION = SCHEMAS["text"], SCHEMAS["vision"]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def calls_of(text, schemas=TEXT):
    return [(c["name"], c["arguments"]) for c in text_calls.extract_calls(text, schemas)["calls"]]


class FixtureCases(unittest.TestCase):
    def test_fixture_files(self):
        self.assertEqual(SCHEMAS["lab_commit"], "52f85f1b16d9cc99adbb6f6bd6392b16d02e71fd")
        self.assertEqual(text_calls.tool_names(TEXT), ["memory", "murdoku", "run_python", "workspace"])
        self.assertEqual(text_calls.tool_names(VISION), ["memory", "murdoku", "run_python", "workspace", "case_note"])
        self.assertEqual(CASES["grammar"], text_calls.GRAMMAR)
        self.assertGreaterEqual(len(CASES["cases"]), 40)
        ids = [case["id"] for case in CASES["cases"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_case(self):
        for case in CASES["cases"]:
            with self.subTest(case=case["id"]):
                schemas = SCHEMAS[case.get("view", "text")]
                got = text_calls.extract_calls(case["text"], schemas)
                expect = case["expect"]
                self.assertEqual(canonical([{"name": c["name"], "arguments": c["arguments"]} for c in got["calls"]]),
                                 canonical(expect.get("calls", [])))
                self.assertEqual([{"name": r["name"], "reason": r["reason"]} for r in got["rejected"]],
                                 expect.get("rejected", []))
                self.assertEqual(got["near_misses"], expect.get("near_misses", {}))
                for call in got["calls"] + got["rejected"]:
                    start, end = call["span"]
                    self.assertEqual(case["text"][start:end], call["literal"])
                    self.assertTrue(0 <= start < end <= len(case["text"]))

    def test_think_cases(self):
        for case in CASES["think_cases"]:
            with self.subTest(case=case["id"]):
                self.assertEqual(text_calls.split_think_text(case["content"], case.get("reasoning")), case["expect"])

    def test_case_shapes_cover_the_spec_list(self):
        reasons = {r["reason"].split(":")[0] for c in CASES["cases"] for r in c["expect"].get("rejected", [])}
        self.assertTrue({"unterminated", "trailing_text", "positional_args", "starred", "non_literal", "syntax",
                         "schema"} <= reasons, reasons)
        near = {k for c in CASES["cases"] for k in c["expect"].get("near_misses", {})}
        self.assertTrue(set(text_calls.NEAR_MISS_CATEGORIES) <= near, set(text_calls.NEAR_MISS_CATEGORIES) - near)


class Grammar(unittest.TestCase):
    def test_spans_order_and_literals(self):
        text = "Plan:\nmurdoku(action=\"board\")\n\n```python\nmurdoku(action=\"check\")\n```\n"
        got = text_calls.extract_calls(text, TEXT)
        self.assertEqual([c["arguments"]["action"] for c in got["calls"]], ["board", "check"])
        self.assertLess(got["calls"][0]["span"][1], got["calls"][1]["span"][0])
        self.assertEqual(got["calls"][0]["literal"], 'murdoku(action="board")')

    def test_max_calls(self):
        text = "\n".join('murdoku(action="board")' for _ in range(5))
        got = text_calls.extract_calls(text, TEXT, max_calls=3)
        self.assertEqual(len(got["calls"]), 3)
        self.assertEqual([r["reason"] for r in got["rejected"]], ["max_calls", "max_calls"])

    def test_not_a_tool_of_these_schemas(self):
        self.assertEqual(calls_of('case_note(summary="x")', TEXT), [])
        self.assertEqual(calls_of('case_note(summary="x")', VISION), [("case_note", {"summary": "x"})])
        self.assertEqual(calls_of('murdoku(action="board")', []), [])

    def test_request_shaped_schemas(self):
        wrapped = [{"type": "function", "function": schema} for schema in TEXT]
        self.assertEqual(text_calls.tool_names(wrapped), text_calls.tool_names(TEXT))
        self.assertEqual(calls_of('murdoku(action="board")', wrapped), [("murdoku", {"action": "board"})])

    def test_none_and_non_string_text(self):
        self.assertEqual(text_calls.extract_calls(None, TEXT), {"calls": [], "rejected": [], "near_misses": {}})

    def test_crlf_lines(self):
        self.assertEqual(calls_of('murdoku(action="board")\r\nmurdoku(action="check")\r\n'),
                         [("murdoku", {"action": "board"}), ("murdoku", {"action": "check"})])

    def test_long_message_is_fast_enough(self):
        body = "\n".join(f'murdoku(action="place", person="P{i}", cell="c{i % 9 + 1}")  # note' for i in range(300))
        got = text_calls.extract_calls("Here it is.\n" + body + "\nDone, don't worry.", TEXT)
        self.assertEqual(len(got["rejected"]), 300)
        self.assertEqual(len(got["calls"]), 0)

    def test_degenerate_repetition_stays_linear(self):
        # review 10-25: an unclosed "(" per line made every candidate tokenize to the end of the text
        import time
        for text in ("f(\n" * 4000, "murdoku(\n" * 4000, "murdoku(\n" * 20000):
            with self.subTest(text=text[:10], lines=text.count("\n")):
                start = time.monotonic()
                got = text_calls.extract_calls(text, TEXT)
                self.assertLess(time.monotonic() - start, 10.0)
                self.assertEqual(got["calls"], [])
                self.assertIn("scan_budget", got["near_misses"])
        # the verdict on deep nesting does not depend on the Python version's tokenizer (3.12 stops at 200)
        got = text_calls.extract_calls("murdoku(\n" * 150, TEXT)
        reasons = [r["reason"] for r in got["rejected"]]
        self.assertEqual(reasons, ["syntax"] * 50 + ["unterminated"] * 100)  # > MAX_NESTING open brackets: syntax

    def test_candidate_scan_limit(self):
        from unittest import mock

        with mock.patch.object(text_calls, "MAX_CANDIDATE_CHARS", 65536):
            long_code = 'run_python(code="""' + "x = 1\n" * 12000 + '"""'  # never closes within the bound
            got = text_calls.extract_calls(long_code + ")\nmurdoku(action=\"board\")", TEXT)
            self.assertEqual(got["rejected"][0]["reason"], "unterminated")
            self.assertEqual(got["near_misses"].get("scan_limit"), 1)
            ok = 'run_python(code="""' + "x = 1\n" * 3000 + '""")'  # 18,000 characters: within the bound
            self.assertEqual(calls_of(ok)[0][0], "run_python")
        # the real bound holds a 326,658-character native call of the corpus (Gemma-26B workspace replace)
        huge = 'run_python(code="' + "x = 1; " * 50000 + '")'
        self.assertEqual(calls_of(huge)[0][0], "run_python")
        self.assertTrue(set(text_calls.SCAN_BOUND_CATEGORIES).isdisjoint(text_calls.NEAR_MISS_CATEGORIES))

    def test_identifiers_and_numbers_as_written(self):
        # Python NFKC-normalises identifiers: a fullwidth keyword name must not run as an ASCII one
        self.assertEqual(text_calls.extract_calls('murdoku(\uff41ction="board")', TEXT)["rejected"][0]["reason"],
                         "syntax")
        self.assertEqual(calls_of('murdoku(action="board", note="\uff41")'), [("murdoku", {"action": "board",
                                                                                          "note": "\uff41"})])
        big = 'murdoku(action="board", n=' + "9" * 5000 + ")"  # 3.9 accepts it, 3.12 has a digit limit
        self.assertEqual(text_calls.extract_calls(big, TEXT)["rejected"][0]["reason"], "non_literal")
        self.assertEqual(text_calls.extract_calls('murdoku(action="board", n=' + "9" * 100 + ")", TEXT)["rejected"], [])

    def test_has_call_intent(self):
        positive = ['I will use murdoku(action="board") now', "<tool_call>{}</tool_call>", '{"action": "board"}',
                    "ACTION: board", '{"name": "run_python", "arguments": {}}', 'murdoku(action="board")']
        for text in positive:
            with self.subTest(text=text):
                self.assertTrue(text_calls.has_call_intent(text, TEXT))
        for text in ["", None, "The murderer is Ann.", "mymurdoku(x)"]:
            with self.subTest(text=text):
                self.assertFalse(text_calls.has_call_intent(text, TEXT))
        found = text_calls.extract_calls('murdoku(action="board")', TEXT)
        self.assertTrue(found["calls"] and text_calls.has_call_intent('murdoku(action="board")', TEXT))


class Schema(unittest.TestCase):
    def test_enum_type_required(self):
        v = text_calls.validate_arguments
        self.assertIsNone(v("murdoku", {"action": "board"}, TEXT))
        self.assertIn("is not one of", v("murdoku", {"action": "flip"}, TEXT))
        self.assertEqual(v("murdoku", {"action": "place", "cell": 4}, TEXT), "cell: expected string, got integer")
        self.assertEqual(v("murdoku", {}, TEXT), "arguments: missing required 'action'")
        self.assertEqual(v("murdoku", [], TEXT), "arguments: expected object, got array")
        self.assertEqual(v("solve", {}, TEXT), "unknown tool 'solve'")

    def test_additional_properties(self):
        v = text_calls.validate_arguments
        self.assertIsNone(v("murdoku", {"action": "board", "anything": [1, 2]}, TEXT))
        self.assertEqual(v("case_note", {"summary": "s", "extra": 1}, VISION), "arguments: unexpected property 'extra'")
        self.assertEqual(v("murdoku", {"action": "submit", "placements": {"A": ["c4"]}}, TEXT),
                         "placements.A: expected string, got array")
        self.assertEqual(v("case_note", {"summary": "s", "clue_ids": ["c1", 2]}, VISION),
                         "clue_ids[1]: expected string, got integer")

    def test_numbers(self):
        v = text_calls.validate_arguments
        self.assertIsNone(v("run_python", {"code": "x", "timeout": 300}, TEXT))
        self.assertIsNone(v("run_python", {"code": "x", "timeout": 0.5}, TEXT))
        self.assertEqual(v("run_python", {"timeout": 0}, TEXT), "timeout: must be > 0")
        self.assertEqual(v("run_python", {"timeout": 300.5}, TEXT), "timeout: must be <= 300")
        self.assertEqual(v("run_python", {"timeout": False}, TEXT), "timeout: expected number, got boolean")
        schema = [{"name": "t", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}]
        self.assertIsNone(v("t", {"n": 3}, schema))
        self.assertIsNone(v("t", {"n": 3.0}, schema))
        self.assertEqual(v("t", {"n": 3.5}, schema), "n: expected integer, got number")
        self.assertEqual(v("t", {"n": True}, schema), "n: expected integer, got boolean")

    def test_max_length(self):
        v = text_calls.validate_arguments
        self.assertIsNone(v("case_note", {"summary": "x" * 1200}, VISION))
        self.assertEqual(v("case_note", {"summary": "x" * 1201}, VISION), "summary: longer than 1200 characters")

    def test_the_workspace_python_schema_has_no_required_code(self):
        # The pinned lab's workspace run_python schema lists code, path and timeout without "required".
        self.assertIsNone(text_calls.validate_arguments("run_python", {"path": "solver.py"}, TEXT))


def random_string(rng):
    alphabet = ['a', 'Z', '0', ' ', '"', "'", '\\', '\n', '\t', '\r', '#', '(', ')', '{', '}', '"""', "'''",
                '\u00e9', '\u4e00', '\U0001f600', '\u2028', '\x00', '\x7f', 'murdoku(action="board")', ';']
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))


def random_value(rng, depth=0):
    kind = rng.randint(0, 8 if depth < 3 else 5)
    if kind == 0:
        return None
    if kind == 1:
        return rng.choice([True, False])
    if kind == 2:
        return rng.randint(-10 ** 12, 10 ** 12)
    if kind == 3:
        return rng.choice([0.0, -0.0, 1.5, -2.25, 1e16, 1e-7, 3.141592653589793, rng.uniform(-1e6, 1e6)])
    if kind in (4, 5):
        return random_string(rng)
    if kind == 6:
        return [random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {random_string(rng): random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))}


class RenderLiteral(unittest.TestCase):
    def test_roundtrip_500_random_calls(self):
        rng = random.Random(20261025)
        names = ["murdoku", "run_python", "memory", "workspace", "case_note", "x_1"]
        keys = ["action", "code", "placements", "content", "k2", "_private", "match", "type"]
        for index in range(500):
            name = rng.choice(names)
            arguments = {key: random_value(rng) for key in rng.sample(keys, rng.randint(0, len(keys)))}
            literal = text_calls.render_literal(name, arguments)
            schemas = [{"name": name, "parameters": {"type": "object"}}]
            for text in (literal, "Text first.\n```python\n" + literal + "\n```\nand after"):
                got = text_calls.extract_calls(text, schemas)
                with self.subTest(index=index, literal=literal[:80]):
                    self.assertEqual(got["rejected"], [])
                    self.assertEqual(len(got["calls"]), 1)
                    self.assertEqual(got["calls"][0]["name"], name)
                    self.assertEqual(canonical(got["calls"][0]["arguments"]), canonical(arguments))

    def test_examples(self):
        self.assertEqual(text_calls.render_literal("murdoku", {"action": "place", "person": "A", "cell": "c4"}),
                         'murdoku(action="place", person="A", cell="c4")')
        self.assertEqual(text_calls.render_literal("murdoku", {}), "murdoku()")
        self.assertEqual(text_calls.render_literal("t", {"v": [1, 2.5, None, True, {"k": "x"}]}),
                         't(v=[1, 2.5, None, True, {"k": "x"}])')

    def test_refusals(self):
        for name, arguments in [("murdoku.action", {}), ("1x", {}), ("class", {}), ("t", {"a-b": 1}),
                                ("t", {"None": 1}), ("t", {"k\u00e9": 1}), ("t", {"v": float("nan")}),
                                ("t", {"v": {1, 2}}), ("t", {"v": {1: "x"}}), ("t", {"v": b"x"}), ("t", [])]:
            with self.subTest(name=name, arguments=repr(arguments)):
                with self.assertRaises(ValueError):
                    text_calls.render_literal(name, arguments)


class ThinkSplit(unittest.TestCase):
    def test_custom_tags_and_lists(self):
        got = text_calls.split_think_text("<r>x</r>y", None, tags=[["<r>", "</r>"]])
        self.assertEqual(got, {"content": "y", "reasoning": "x", "kind": "closed"})
        got = text_calls.split_think_text([{"type": "text", "text": "<think>a</think>"}, {"type": "text", "text": "b"}], "")
        self.assertEqual(got, {"content": "b", "reasoning": "a", "kind": "closed"})

    def test_reasoning_content_unchanged_without_tags(self):
        self.assertEqual(text_calls.split_think_text("", "r")["kind"], "none")


class Module(unittest.TestCase):
    def test_import_has_no_side_effects(self):
        code = ("import sys, urllib.request as u; before = u.urlopen; mods = set(sys.modules); "
                f"sys.path.insert(0, {str(KIT)!r}); import text_calls; "
                "assert u.urlopen is before; new = set(sys.modules) - mods; "
                "bad = [m for m in new if m.split('.')[0] in ('murdoku_lab', 'long_horizon_rl', 'mpp1', 'onboard')]; "
                "assert not bad, bad; print('ok')")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_published_text_has_no_cjk(self):
        for path in (KIT / "text_calls.py", TESTS / "fixtures" / "text_calls_cases.json",
                     TESTS / "fixtures" / "tool_schemas_52f85f1.json", Path(__file__)):
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertFalse(any(0x3000 <= ord(ch) <= 0x9FFF or 0xAC00 <= ord(ch) <= 0xD7AF
                                     or 0xFF00 <= ord(ch) <= 0xFFEF for ch in text), path)

    def test_no_stderr_for_odd_escapes(self):
        code = (f"import sys; sys.path.insert(0, {str(KIT)!r}); import text_calls; "
                "r = text_calls.extract_calls('run_python(code=\"a = \\\\}\")', "
                "[{'name': 'run_python', 'parameters': {'type': 'object'}}]); print(len(r['calls']))")
        result = subprocess.run([sys.executable, "-B", "-W", "default", "-c", code], capture_output=True, text=True,
                                timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "1")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
