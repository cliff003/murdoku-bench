import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))
import fake_vllm  # noqa: E402
import self_test  # noqa: E402


def query(uid, answer="murderer"):
    # A 3x3 board: cell index = row * width + column, so 5 is row 2, column 3, "c2".
    return {
        "prompt_uid": uid,
        "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": f"puzzle {uid}"}],
        "murdoku_case": {
            "scene": {"W": 3, "H": 3},
            "characters": ["A", "B", "V"],
            "victim": "V",
            "solution": {"A": 0, "B": 5, "V": 7},
            "answer": answer,
            "answer_key": "B",
        },
        "murdoku_theme": {"names": {"A": "Alice", "B": "Ben", "V": "Vera"}},
    }


class SubmissionTest(unittest.TestCase):
    def test_cells_are_column_letter_and_one_based_row(self):
        self.assertEqual(fake_vllm.cell_label(0, 3), "a1")
        self.assertEqual(fake_vllm.cell_label(5, 3), "c2")
        self.assertEqual(fake_vllm.cell_label(7, 3), "b3")

    def test_a_correct_submission_is_the_solution_by_name(self):
        self.assertEqual(fake_vllm.submission(query("x"), "correct"),
                         {"action": "submit", "murderer": "Ben",
                          "placements": {"Alice": "a1", "Ben": "c2", "Vera": "b3"}})

    def test_a_wrong_murderer_keeps_the_board_and_never_names_the_victim(self):
        wrong = fake_vllm.submission(query("x"), "wrong_murderer")
        self.assertEqual(wrong["murderer"], "Alice")
        self.assertEqual(wrong["placements"], fake_vllm.submission(query("x"), "correct")["placements"])

    def test_a_wrong_arrangement_swaps_two_people_and_keeps_the_murderer(self):
        wrong = fake_vllm.submission(query("x"), "wrong_arrangement")
        self.assertEqual(wrong["murderer"], "Ben")
        self.assertEqual(wrong["placements"], {"Alice": "c2", "Ben": "a1", "Vera": "b3"})

    def test_other_question_types_are_refused(self):
        with self.assertRaises(ValueError):
            fake_vllm.submission(query("x", answer="victim_cell"), "correct")

    def test_two_puzzles_are_planned_wrong(self):
        self.assertEqual(fake_vllm.planned_outcomes(["c", "a", "d", "b"]),
                         {"a": "wrong_murderer", "b": "wrong_arrangement", "c": "correct", "d": "correct"})


class ScriptedModelTest(unittest.TestCase):
    def setUp(self):
        self.model = fake_vllm.ScriptedModel([query("a"), query("b"), query("c")])

    def calls(self, messages):
        return [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                for c in self.model.reply(messages)["tool_calls"]]

    def test_first_turn_uses_every_other_tool(self):
        calls = self.calls(query("c")["messages"])
        self.assertEqual([name for name, _ in calls], ["memory", "workspace", "run_python"])
        self.assertIn(fake_vllm.SANDBOX_MARKER, calls[1][1]["content"])
        self.assertEqual(calls[2][1]["path"], calls[1][1]["path"])

    def test_second_turn_submits_what_was_planned_for_that_puzzle(self):
        messages = query("a")["messages"] + [{"role": "assistant", "content": ""}]
        calls = self.calls(messages)
        self.assertEqual(calls[0], ("murdoku", {"action": "board"}))
        self.assertEqual(calls[1][1]["murderer"], "Alice")  # "a" is first in order: wrong murderer

    def test_an_unknown_prompt_is_an_error_not_a_guess(self):
        with self.assertRaises(KeyError):
            self.model.reply([{"role": "system", "content": "rules"}, {"role": "user", "content": "other"}])


class CheckResultsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, uid, solved, output=fake_vllm.SANDBOX_MARKER, termination="terminal", errors=0):
        (self.root / uid).mkdir()
        record = {"result": {"termination": termination, "execution_errors": errors, "score": {"solved": solved}},
                  "events": [{"observations": [{"output": output}]}]}
        (self.root / uid / f"{uid}.json").write_text(json.dumps(record))

    def test_expected_outcomes_pass(self):
        self.write("a", False)
        self.write("b", True)
        self.assertEqual(self_test.check_attempts(self.root, {"a": "wrong_murderer", "b": "correct"}), [])

    def test_a_wrong_submission_graded_solved_fails(self):
        self.write("a", True)
        self.assertIn("graded solved=True", self_test.check_attempts(self.root, {"a": "wrong_murderer"})[0])

    def test_a_correct_submission_graded_unsolved_fails(self):
        self.write("a", False)
        self.assertIn("graded solved=False", self_test.check_attempts(self.root, {"a": "correct"})[0])

    def test_a_probe_that_did_not_run_fails(self):
        self.write("a", True, output="")
        self.assertIn("sandbox", self_test.check_attempts(self.root, {"a": "correct"})[0])

    def test_failed_tool_calls_fail(self):
        self.write("a", True, errors=2)
        self.assertIn("tool calls failed", self_test.check_attempts(self.root, {"a": "correct"})[0])

    def test_an_episode_that_did_not_finish_fails(self):
        self.write("a", False, termination="request_or_environment_failure")
        self.assertIn("ended with", self_test.check_attempts(self.root, {"a": "correct"})[0])

    def test_a_missing_record_fails(self):
        self.assertIn("no episode record", self_test.check_attempts(self.root, {"a": "correct"})[0])

    def test_the_summary_must_agree(self):
        path = self.root / "summary.csv"
        path.write_text("run,group,value,valid,solved\nr,all,,3,2\nr,size,6x6,3,2\n")
        outcomes = {"a": "wrong_murderer", "b": "correct", "c": "correct"}
        self.assertEqual(self_test.check_summary(path, outcomes), [])
        path.write_text("run,group,value,valid,solved\nr,all,,3,3\n")
        self.assertIn("3/3 solved", self_test.check_summary(path, outcomes)[0])


if __name__ == "__main__":
    unittest.main()
