import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import check_release  # noqa: E402


class ScanTextTest(unittest.TestCase):
    def labels(self, text):
        return [label for _, label, _ in check_release.scan_text(text)]

    def test_clean_text_passes(self):
        text = "Run `bash scripts/setup_env.sh --prefix /path/to/dir` on /usr/bin/python3 at /tmp/x, 6×6 boards — done\n"
        self.assertEqual(self.labels(text), [])

    def test_non_english_text_is_found(self):
        self.assertEqual(self.labels("hello \u4e2d\u6587"), ["non-English text"])
        self.assertEqual(self.labels("a\uff0cb"), ["non-English text"])

    def test_paths_from_a_machine_are_found(self):
        for root in ("ho" + "me", "Us" + "ers", "scr" + "atch", "sto" + "rage"):
            self.assertEqual(self.labels(f"see /{root}/someone/file.txt"), ["machine-specific path"], root)

    def test_relative_and_nested_paths_are_not_machine_paths(self):
        self.assertEqual(self.labels("data/home/x and ./home/y and https://example.com/data/set/x"), [])

    def test_credentials_are_found(self):
        samples = ("hf_" + "a" * 34, "sk-" + "a" * 40, "ghp_" + "a" * 36, "AKIA" + "A" * 16,
                   "-----BEGIN RSA " + "PRIVATE KEY-----")
        for sample in samples:
            self.assertEqual(self.labels(f"token = {sample}"), ["credential"], sample)

    def test_cluster_names_and_job_ids_are_found(self):
        for sample in ("on " + "PA" + "CE", "job " + "6396529", "-q " + "coc" + "-ice"):
            self.assertEqual(self.labels(sample), ["cluster-specific text"], sample)

    def test_ordinary_words_are_not_cluster_names(self):
        self.assertEqual(self.labels("a space, the pace of runs, job 12, jobs 1-4"), [])

    def test_line_numbers_are_one_based(self):
        self.assertEqual(check_release.scan_text("ok\n\u4e2d\n")[0][0], 2)


if __name__ == "__main__":
    unittest.main()
