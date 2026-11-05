import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import vision_prep as VP  # noqa: E402

try:
    import murdoku_lab  # noqa: F401
    HAVE_LAB = True
except ImportError:
    HAVE_LAB = False
HAVE_LAB_COMMIT = importlib.util.find_spec("lab_commit") is not None
DATA = Path(os.environ.get("KIT_TEST_DATA", "/nonexistent"))
SMOKE9 = DATA / "validation.smoke9.both.jsonl"
SIX = ("1d9e75b35bfe6318", "3ab77f3db998dc35")


def run(argv):
    """vision_prep.main in-process; returns (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = VP.main(argv)
        except SystemExit as exc:  # assert_lab_commit, argparse
            code = exc.code if isinstance(exc.code, int) else 1
            err.write(str(exc.code))
    return code, out.getvalue(), err.getvalue()


def vision_row(case, side, url=None, text="Title\nBOARD: see the image.\nCLUES\n1: x\n"):
    return {"query": {
        "prompt_uid": f"{case}-vision", "paired_case_id": case, "split": "validation",
        "murdoku_observation": "vision",
        "messages": [{"role": "system", "content": "Solve the puzzle."},
                     {"role": "user", "content": [{"type": "text", "text": text},
                                                  {"type": "image_url", "image_url": {"url": url or f"images/{case}-fluent.png"}}]}],
        "tool_schemas": [{"name": "murdoku"}, {"name": "case_note"}],
        "murdoku_case": {"scene": {"W": side, "H": side}},
    }, "rollout": None}


def text_row(case, side, block):
    return {"query": {
        "prompt_uid": case, "paired_case_id": case, "split": "validation", "murdoku_observation": "text",
        "messages": [{"role": "system", "content": "Solve."},
                     {"role": "user", "content": f"TITLE\n\nPEOPLE\n  A, B\n\nSCENE\n{block}\n\nCLUES (1)\n  1. x\n"}],
        "murdoku_case": {"scene": {"W": side, "H": side}},
    }, "rollout": None}


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class BlockFunctionsTest(unittest.TestCase):
    def test_append_and_split_are_inverse(self):
        row = vision_row("c1", 6)
        vt = VP.append_block(row, "COMPACT SCENE\nGRID", "-vt")
        q = vt["query"]
        self.assertEqual(q["prompt_uid"], "c1-vision-vt")
        self.assertTrue(q["messages"][1]["content"][0]["text"].endswith("CLUES\n1: x\n\nSCENE\nCOMPACT SCENE\nGRID\n"))
        self.assertEqual(q["messages"][1]["content"][1], row["query"]["messages"][1]["content"][1])
        self.assertIsNone(vt["rollout"])
        stripped, block = VP.split_appended(vt)
        self.assertEqual(block, "COMPACT SCENE\nGRID")
        stripped["query"]["prompt_uid"] = "c1-vision"
        self.assertEqual(stripped, row)
        self.assertEqual(row["query"]["prompt_uid"], "c1-vision")  # the input is not modified

    def test_vx_equals_vt_beyond_the_uid(self):
        row = vision_row("c1", 6)
        vt, vx = VP.append_block(row, "B", "-vt"), VP.append_block(row, "B", "-vx")
        vx["query"]["prompt_uid"] = vt["query"]["prompt_uid"]
        self.assertEqual(VP.dump_row(vt), VP.dump_row(vx))

    def test_append_needs_a_trailing_newline_and_a_vision_row(self):
        with self.assertRaises(VP.PrepError):
            VP.append_block(vision_row("c1", 6, text="no newline"), "B", "-vt")
        with self.assertRaises(VP.PrepError):
            VP.append_block(text_row("c1", 6, "B"), "B", "-vt")

    def test_cut_and_replace(self):
        row = text_row("c1", 6, "COMPACT SCENE\nGRID A")
        self.assertEqual(VP.cut_text_block(row["query"]), "COMPACT SCENE\nGRID A")
        vxt = VP.replace_block(row, "COMPACT SCENE\nGRID A", "COMPACT SCENE\nGRID B", "c1-vxt")
        self.assertEqual(vxt["query"]["prompt_uid"], "c1-vxt")
        self.assertIn("SCENE\nCOMPACT SCENE\nGRID B\n\nCLUES", vxt["query"]["messages"][1]["content"])
        back = VP.replace_block(vxt, "COMPACT SCENE\nGRID B", "COMPACT SCENE\nGRID A", "c1")
        self.assertEqual(back, row)
        with self.assertRaises(VP.PrepError):  # the true block must occur exactly once
            VP.replace_block(row, "GRID Z", "x", "c1-vxt")

    def test_leak_patterns(self):
        self.assertEqual(VP.leak_hits("AREA LEGEND and DOORS / WINDOWS"), ["AREA LEGEND", "DOORS"])
        self.assertEqual(VP.leak_hits("Terrain is the ground layer"), [])
        with self.assertRaises(VP.PrepError):
            VP.check_vision_row(vision_row("c1", 6, text="COMPACT SCENE\n")["query"])


class DataSyntheticTest(unittest.TestCase):
    """`data` on synthetic rows with small image files and no receipt (sha256 computed)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "images").mkdir()
        self.rows = [vision_row(c, 6) for c in ("c3", "c1", "c2")] + [vision_row("d1", 7)]
        self.rows.append(text_row("c1", 6, "B"))
        other = vision_row("e1", 6)
        other["query"]["split"] = "train"
        self.rows.append(other)
        for c in ("c1", "c2", "c3", "d1", "e1"):
            (self.root / "images" / f"{c}-fluent.png").write_bytes(c.encode())
        self.input = self.root / "rows.jsonl"
        write_jsonl(self.input, self.rows)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rows_unchanged_and_cyclic_permutation(self):
        code, out, err = run(["data", str(self.input), "--out", str(self.root / "out" / "v.jsonl"), "--expect", "4"])
        self.assertEqual(code, 0, err)
        written = (self.root / "out" / "v.jsonl").read_text().splitlines()
        source = self.input.read_text().splitlines()
        self.assertEqual(written, source[:4])  # (validation, vision) rows, byte for byte, in file order
        perm = json.loads((self.root / "out" / "probe_permutation.json").read_text())
        self.assertEqual(perm["schema"], "kit.probe-permutation/1")
        self.assertEqual(perm["sizes"], {"6x6": 3, "7x7": 1})
        self.assertEqual(perm["singletons"], ["d1"])
        self.assertEqual({k: v["image_case"] for k, v in perm["pairs"].items()}, {"c1": "c2", "c2": "c3", "c3": "c1"})
        self.assertEqual(perm["pairs"]["c3"], {"image_case": "c1", "image": "images/c1-fluent.png",
                                               "sha256": hashlib.sha256(b"c1").hexdigest()})
        self.assertEqual(perm["sha256_source"], "computed")
        self.assertEqual(perm["input_sha256"], hashlib.sha256(self.input.read_bytes()).hexdigest())

    def test_receipt_is_used_and_checked(self):
        files = {f"images/{c}-fluent.png": hashlib.sha256(c.encode()).hexdigest() for c in ("c1", "c2", "c3", "d1")}
        (self.root / "receipt.json").write_text(json.dumps({"revision": "abc", "files": files}))
        code, _, err = run(["data", str(self.input), "--out", str(self.root / "v.jsonl"),
                            "--permutation", str(self.root / "p.json")])
        self.assertEqual(code, 0, err)
        perm = json.loads((self.root / "p.json").read_text())
        self.assertEqual((perm["sha256_source"], perm["receipt_revision"]), ("receipt", "abc"))
        (self.root / "images" / "c2-fluent.png").write_bytes(b"changed")
        code, _, err = run(["data", str(self.input), "--out", str(self.root / "v.jsonl")])
        self.assertEqual(code, 1)
        self.assertIn("differs from receipt", err)

    def test_input_errors(self):
        code, _, err = run(["data", str(self.input), "--out", str(self.root / "v.jsonl"), "--expect", "106"])
        self.assertEqual(code, 1)
        bad = copy.deepcopy(self.rows[:2])
        bad[1]["query"]["prompt_uid"] = "c3-vision"
        write_jsonl(self.root / "dup.jsonl", bad)
        self.assertEqual(run(["data", str(self.root / "dup.jsonl"), "--out", str(self.root / "v.jsonl")])[0], 1)
        absolute = [vision_row("c1", 6, url="/etc/passwd")]
        write_jsonl(self.root / "abs.jsonl", absolute)
        self.assertEqual(run(["data", str(self.root / "abs.jsonl"), "--out", str(self.root / "v.jsonl")])[0], 1)
        (self.root / "images" / "c2-fluent.png").unlink()
        self.assertEqual(run(["data", str(self.input), "--out", str(self.root / "v.jsonl")])[0], 2)

    def test_full_is_superseded(self):
        code, _, err = run(["full", "--out", "x"])
        self.assertEqual(code, 2)
        self.assertIn("not supported", err)


@unittest.skipUnless(SMOKE9.is_file(), "set KIT_TEST_DATA to a directory with validation.smoke9.both.jsonl")
class DataSmoke9Test(unittest.TestCase):
    def test_smoke9(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = run(["data", str(SMOKE9), "--out", f"{tmp}/v.jsonl", "--expect", "9"])
            self.assertEqual(code, 0, err)
            rows = [json.loads(line) for line in Path(tmp, "v.jsonl").read_text().splitlines()]
            perm = json.loads(Path(tmp, "probe_permutation.json").read_text())
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r["query"]["prompt_uid"].endswith("-vision") for r in rows))
        self.assertEqual(perm["singletons"], ["992c206c4bf740b7"])
        self.assertEqual(perm["sizes"], {"6x6": 2, "7x7": 2, "8x8": 2, "9x9": 2, "14x14": 1})
        self.assertEqual(perm["sha256_source"], "receipt")
        size = {r["query"]["paired_case_id"]: VP.board_size(r["query"]) for r in rows}
        pairs = perm["pairs"]
        self.assertEqual(len(pairs), 8)
        for case, pair in pairs.items():
            self.assertNotEqual(pair["image_case"], case)  # a derangement
            self.assertEqual(size[pair["image_case"]], size[case])  # within the board size
            self.assertEqual(pairs[pair["image_case"]]["image_case"], case)  # two per size: a swap
            self.assertEqual(pair["image"], f"images/{pair['image_case']}-fluent.png")
            data = (DATA / pair["image"]).read_bytes()
            self.assertEqual(pair["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(pairs[SIX[0]]["image_case"], SIX[1])


@unittest.skipUnless(HAVE_LAB, "murdoku_lab is not importable (run with the lab venv, see README)")
@unittest.skipUnless(HAVE_LAB_COMMIT, "lab_commit.py is not importable")
@unittest.skipUnless(SMOKE9.is_file(), "set KIT_TEST_DATA to a directory with validation.smoke9.both.jsonl")
class LabTest(unittest.TestCase):
    """vt and vx on the smoke9 rows (lab venv; a lab tree without .git needs KIT_LAB_COMMIT_STAMP)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.vision = cls.dir / "validation.vision.jsonl"
        code, _, err = run(["data", str(SMOKE9), "--out", str(cls.vision)])
        assert code == 0, err
        rows = [json.loads(line) for line in SMOKE9.read_text().splitlines()]
        cls.v = {r["query"]["paired_case_id"]: r for r in rows if r["query"]["murdoku_observation"] == "vision"}
        cls.t = {r["query"]["paired_case_id"]: r for r in rows if r["query"]["murdoku_observation"] == "text"}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_vt_all(self):
        out = self.dir / "vt.jsonl"
        code, _, err = run(["vt", "--all", "--vision", str(self.vision), "--text", str(SMOKE9), "--out", str(out)])
        self.assertEqual(code, 0, err)
        lines = out.read_text().splitlines()
        self.assertEqual(len(lines), 9)
        for line in lines:
            row = json.loads(line)
            case = row["query"]["paired_case_id"]
            self.assertEqual(row["query"]["prompt_uid"], f"{case}-vision-vt")
            block = VP.cut_text_block(self.t[case]["query"])
            expected = copy.deepcopy(self.v[case])
            expected["query"]["prompt_uid"] += "-vt"
            expected["query"]["messages"][1]["content"][0]["text"] += "\nSCENE\n" + block + "\n"
            self.assertEqual(row, expected)
            self.assertEqual(line, json.dumps(row, ensure_ascii=False))
        shards = self.dir / "shards-vt"
        done = subprocess.run([sys.executable, str(KIT.parent / "bench" / "make_shards.py"), str(out), "--observation", "vision",
                               "--shards", "2", "--out", str(shards)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(sum(len(p.read_text().splitlines()) for p in shards.glob("shard-*-of-02.jsonl")), 9)

    def test_vt_shards_dir(self):
        shard_dir = self.dir / "k"
        shard_dir.mkdir()
        smoke = [self.v[c] for c in sorted(self.v)][:3]
        write_jsonl(shard_dir / "smoke.jsonl", smoke)
        code, _, err = run(["vt", "--shards-dir", str(shard_dir), "--text", str(SMOKE9)])
        self.assertEqual(code, 0, err)
        both = (shard_dir / "smoke-vt6.jsonl").read_text().splitlines()
        only = (shard_dir / "smoke-vt-only3.jsonl").read_text().splitlines()
        self.assertEqual(both[:3], (shard_dir / "smoke.jsonl").read_text().splitlines())
        self.assertEqual(both[3:], only)
        self.assertTrue(all(json.loads(x)["query"]["prompt_uid"].endswith("-vision-vt") for x in only))

    def test_vx_selftests(self):
        for mode, extra in (("append", []), ("replace", ["--text", str(SMOKE9)])):
            out = self.dir / f"self-{mode}.jsonl"
            code, stdout, err = run(["vx", "--mode", mode, "--selftest", "--base", str(self.vision),
                                     "--out", str(out)] + extra)
            self.assertEqual(code, 0, err)
            self.assertIn("9/9 identical", stdout)
            status = json.loads((self.dir / f"vx_status.selftest.{mode}.json").read_text())
            self.assertEqual((status["schema"], status["selftest"], status["run"]), ("kit.vx-status/1", True, "selftest"))
            self.assertEqual((status["rows"], status["usable"], status["rebuild_version"]), (9, 9, "kit-rebuild/2"))
            self.assertTrue(all(e["vx_block_exact"] and e["scene_equal"] and e["board_exact"] and e["p_star"]
                                for e in status["entries"].values()))
            rows = [json.loads(x) for x in out.read_text().splitlines()]
            suffix = "-vision-vx" if mode == "append" else "-vxt"
            self.assertTrue(all(r["query"]["prompt_uid"].endswith(suffix) for r in rows))
        self.assertEqual(run(["vx", "--mode", "replace", "--selftest", "--base", str(self.vision),
                              "--out", str(self.dir / "x.jsonl")])[0], 2)  # replace needs --text

    def _probe_dir(self, contents, run_name="qwen3.8-27b-think.probe.vision-smoke", name="probes"):
        root = self.dir / name / "local" / "attempts"
        for case, content in contents.items():
            uid = f"{case}-vision"
            (root / uid).mkdir(parents=True, exist_ok=True)
            probe = {"schema": "kit.probe-result/1", "uid": uid, "paired_case_id": case, "run_name": run_name,
                     "finished_at": "2026-10-19T00:00:00+00:00",
                     "groups": {"V-off": {"status": "ok", "response": {"content": content}}}}
            (root / uid / f"{uid}.probe.json").write_text(json.dumps(probe))
        return self.dir / name

    def _perturbed(self):
        import probe_grading as G

        swapped = G.truth(self.v["3ab77f3db998dc35"]["query"])
        swapped["areas"] = [" ".join({"1": "2", "2": "1"}.get(x, x) for x in r.split()) for r in swapped["areas"]]
        q = self.v["1d9e75b35bfe6318"]["query"]
        broken = G.truth(q)
        W, H = q["murdoku_case"]["scene"]["W"], q["murdoku_case"]["scene"]["H"]
        grid = [int(x) for r in broken["areas"] for x in r.split()]
        for k in reversed(range(W * H)):  # move one far cell into a1's area so that area splits
            trial = list(grid)
            trial[k] = grid[0]
            if sorted(set(trial)) == sorted(set(grid)) and not G._connected_areas([a - 1 for a in trial], W, H):
                grid = trial
                break
        broken["areas"] = [" ".join(str(a) for a in grid[r * W:(r + 1) * W]) for r in range(H)]
        perfect = "```json\n" + json.dumps(G.truth(self.v["0d7718d2f6161912"]["query"])) + "\n```"
        return {"3ab77f3db998dc35": json.dumps(swapped), "1d9e75b35bfe6318": json.dumps(broken),
                "992c206c4bf740b7": "I cannot read this board.", "0d7718d2f6161912": perfect}

    def test_vx_from_probe_files(self):
        contents = self._perturbed()
        base = self.dir / "base4.jsonl"
        write_jsonl(base, [self.v[c] for c in contents])
        probes = self._probe_dir(contents)
        for mode, extra in (("append", []), ("replace", ["--text", str(SMOKE9)])):
            out = self.dir / f"vx-{mode}.jsonl"
            code, stdout, err = run(["vx", "--mode", mode, "--probe", str(probes / "*"), "--base", str(base),
                                     "--out", str(out)] + extra)
            self.assertEqual(code, 0, err)
            self.assertIn("usable 2/4", stdout)
            status = json.loads((self.dir / f"vx_status.qwen3.8-27b-think.{mode}.json").read_text())
            e = status["entries"]
            self.assertEqual((status["run"], status["threshold"], status["selftest"]), ("qwen3.8-27b-think", 2, False))
            self.assertEqual((e["3ab77f3db998dc35"]["status"], e["3ab77f3db998dc35"]["vx_block_exact"],
                              e["3ab77f3db998dc35"]["scene_equal"], e["3ab77f3db998dc35"]["board_exact"]),
                             ("ok", False, False, False))
            self.assertEqual((e["1d9e75b35bfe6318"]["status"], e["1d9e75b35bfe6318"]["code"]),
                             ("fallback_v", "area_disconnected"))
            self.assertEqual((e["992c206c4bf740b7"]["status"], e["992c206c4bf740b7"]["code"]), ("fallback_v", "unparsed"))
            self.assertEqual((e["0d7718d2f6161912"]["vx_block_exact"], e["0d7718d2f6161912"]["p_star"]), (True, True))
            rows = {json.loads(x)["query"]["paired_case_id"]: json.loads(x) for x in out.read_text().splitlines()}
            self.assertEqual(sorted(rows), ["0d7718d2f6161912", "3ab77f3db998dc35"])
            swapped = rows["3ab77f3db998dc35"]["query"]
            true = VP.cut_text_block(self.t["3ab77f3db998dc35"]["query"])
            if mode == "append":
                _, block = VP.split_appended(rows["3ab77f3db998dc35"])
                self.assertEqual(swapped["prompt_uid"], "3ab77f3db998dc35-vision-vx")
            else:
                block = VP.cut_text_block(swapped)
                self.assertEqual(swapped["prompt_uid"], "3ab77f3db998dc35-vxt")
                self.assertNotIn(true, swapped["messages"][1]["content"])
            self.assertNotEqual(block, true)
            self.assertEqual(hashlib.sha256(block.encode()).hexdigest(), e["3ab77f3db998dc35"]["block_sha256"])

    def test_vx_missing_probe_and_mixed_runs(self):
        contents = {c: json.dumps({"areas": []}) for c in ("3ab77f3db998dc35", "1d9e75b35bfe6318")}
        base = self.dir / "base2.jsonl"
        write_jsonl(base, [self.v[c] for c in contents])
        one = self._probe_dir({"3ab77f3db998dc35": contents["3ab77f3db998dc35"]}, name="one")
        code, _, err = run(["vx", "--mode", "append", "--probe", str(one / "*"), "--base", str(base),
                            "--out", str(self.dir / "m.jsonl")])
        self.assertEqual(code, 2)
        self.assertIn("1d9e75b35bfe6318-vision", err)
        self._probe_dir({"3ab77f3db998dc35": contents["3ab77f3db998dc35"]}, name="mixed")
        self._probe_dir({"1d9e75b35bfe6318": contents["1d9e75b35bfe6318"]}, run_name="qwen3.5-4b-think.probe.vision",
                        name="mixed")
        code, _, err = run(["vx", "--mode", "append", "--probe", str(self.dir / "mixed"), "--base", str(base),
                            "--out", str(self.dir / "m.jsonl")])
        self.assertEqual(code, 2)
        self.assertIn("several runs", err)


class RunNameTest(unittest.TestCase):
    def test_run_of(self):
        self.assertEqual(VP.run_of("qwen3.8-27b-think.probe.vision-smoke"), "qwen3.8-27b-think")
        self.assertEqual(VP.run_of("qwen3.5-4b-think.probe-smoke"), "qwen3.5-4b-think")


if __name__ == "__main__":
    unittest.main()
