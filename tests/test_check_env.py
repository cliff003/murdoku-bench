import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import check_env  # noqa: E402


class LockFilesTest(unittest.TestCase):
    def test_every_lock_is_name_version_lines_without_local_paths(self):
        for name in ("lab.txt", "tool.txt", "vllm.txt"):
            locked = check_env.read_lock(REPO / "env" / name)
            self.assertGreater(len(locked), 5, name)
            for package, version in locked.items():
                self.assertRegex(package, r"^[a-z0-9-]+$")
                self.assertRegex(version, r"^[0-9][0-9A-Za-z.+!-]*$")

    def test_lab_lock_excludes_the_checkouts_it_installs_from_source(self):
        locked = check_env.read_lock(REPO / "env" / "lab.txt")
        self.assertNotIn("murdoku-lab", locked)
        self.assertNotIn("long-horizon-rl", locked)

    def test_grader_and_tool_runtime_share_the_scientific_stack(self):
        lab = check_env.read_lock(REPO / "env" / "lab.txt")
        tool = check_env.read_lock(REPO / "env" / "tool.txt")
        for package in ("numpy", "ortools", "pandas"):
            self.assertEqual(lab[package], tool[package])

    def test_pins_are_the_ones_used_elsewhere(self):
        pins = check_env.read_pins(REPO / "env" / "pins.env")
        self.assertIn(pins["MURDOKU_LAB_COMMIT"], (REPO / "analysis" / "rescore.py").read_text())
        self.assertIn(pins["DATASET_REVISION"], (REPO / "data" / "README.md").read_text())
        self.assertIn(pins["MURDOKU_LAB_COMMIT"][:7], (REPO / "docs" / "running.md").read_text())
        self.assertIn(pins["AGENT_HORIZON_COMMIT"][:7], (REPO / "docs" / "running.md").read_text())
        locked = check_env.read_lock(REPO / "env" / "vllm.txt")
        self.assertIn(f"vLLM {locked['vllm']}", (REPO / "docs" / "running.md").read_text())


class CompareLockTest(unittest.TestCase):
    def test_extra_packages_do_not_count_and_names_are_normalized(self):
        locked = {"typing-extensions": "4.16.0"}
        self.assertEqual(check_env.compare_lock(locked, {"typing_extensions": "4.16.0", "pytest": "9"}), [])

    def test_a_different_or_missing_version_is_reported(self):
        locked = {"numpy": "2.4.6", "scipy": "1.17.1"}
        self.assertEqual(check_env.compare_lock(locked, {"numpy": "2.3.0"}),
                         ["numpy 2.3.0 (locked: 2.4.6)", "scipy missing (locked: 1.17.1)"])


class ToolRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runtime = Path(self.tmp.name) / "runtime"
        (self.runtime / "bin").mkdir(parents=True)

    def test_a_complete_copy_passes(self):
        (self.runtime / "bin" / "python3.11").write_text("")
        (self.runtime / "bin" / "python").symlink_to("python3.11")
        self.assertIsNone(check_env.tool_runtime_problem(self.runtime))

    def test_a_missing_python_is_reported(self):
        self.assertIn("does not exist", check_env.tool_runtime_problem(self.runtime))

    def test_a_virtual_environment_on_an_interpreter_elsewhere_is_rejected(self):
        elsewhere = Path(self.tmp.name) / "python3.11"
        elsewhere.write_text("")
        (self.runtime / "bin" / "python").symlink_to(elsewhere)
        (self.runtime / "pyvenv.cfg").write_text("home = /elsewhere\n")
        self.assertIn("does not mount", check_env.tool_runtime_problem(self.runtime))

    def test_a_virtual_environment_on_the_system_python_is_left_to_the_probe(self):
        (self.runtime / "bin" / "python").symlink_to("/usr/bin/true")
        (self.runtime / "pyvenv.cfg").write_text("home = /usr/bin\n")
        self.assertIsNone(check_env.tool_runtime_problem(self.runtime))


class SettingsTest(unittest.TestCase):
    def test_defaults_follow_the_lab_checkout(self):
        with mock.patch.object(check_env, "REPO", Path("/nonexistent")):
            settings = check_env.load_settings({"MURDOKU_LAB": "/lab"})
        self.assertEqual(settings["PYTHON"], "/lab/.venv/bin/python")
        self.assertEqual(settings["TOOL_RUNTIME"], "/lab/.tool-env")
        self.assertEqual(settings["VLLM"], "vllm")

    def test_the_environment_wins_over_local_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "local.env").write_text("export MURDOKU_LAB=/from-file\nexport VLLM=/from-file/vllm\n")
            with mock.patch.object(check_env, "REPO", Path(tmp)):
                settings = check_env.load_settings({"MURDOKU_LAB": "/from-env", "PATH": os.environ["PATH"]})
        self.assertEqual(settings["MURDOKU_LAB"], "/from-env")
        self.assertEqual(settings["VLLM"], "/from-file/vllm")


class MainTest(unittest.TestCase):
    def run_main(self, environ, *argv):
        output = io.StringIO()
        with mock.patch.dict(os.environ, environ, clear=True), contextlib.redirect_stdout(output), \
                mock.patch.object(check_env, "load_settings", return_value=dict(environ)):
            status = check_env.main(list(argv))
        return status, output.getvalue()

    def test_a_missing_checkout_fails_with_the_way_out(self):
        status, output = self.run_main({"PATH": os.environ["PATH"], "VLLM": "vllm-that-is-not-installed"})
        self.assertEqual(status, 1)
        self.assertIn("FAIL  MURDOKU_LAB", output)
        self.assertIn("setup_env.sh", output)
        self.assertIn("FAIL  vLLM", output)

    def test_no_vllm_skips_the_server(self):
        _, output = self.run_main({"PATH": os.environ["PATH"], "VLLM": "vllm-that-is-not-installed"}, "--no-vllm")
        self.assertNotIn("vLLM", output)


if __name__ == "__main__":
    unittest.main()
