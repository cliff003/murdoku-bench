import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import make_shards  # noqa: E402


def row(uid, side, band, split="validation", observation="text"):
    return {
        "query": {
            "prompt_uid": uid,
            "split": split,
            "murdoku_observation": observation,
            "murdoku_case": {"scene": {"W": side, "H": side}, "target_band": band},
        },
        "rollout": None,
    }


ROWS = (
    [row(f"a{i}", 6, "medium") for i in range(3)]
    + [row(f"b{i}", 6, "hard") for i in range(2)]
    + [row(f"c{i}", 7, "medium") for i in range(2)]
    + [row("d0", 14, "medium")]
)


def uids(rows):
    return [r["query"]["prompt_uid"] for r in rows]


class AssignTest(unittest.TestCase):
    def test_partition_is_complete_and_balanced(self):
        shards = make_shards.assign(ROWS, 3)
        flat = [u for shard in shards for u in uids(shard)]
        self.assertEqual(sorted(flat), sorted(uids(ROWS)))
        sizes = [len(s) for s in shards]
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_assignment_ignores_input_order(self):
        shuffled = list(ROWS)
        random.Random(7).shuffle(shuffled)
        self.assertEqual(
            [uids(s) for s in make_shards.assign(ROWS, 3)],
            [uids(s) for s in make_shards.assign(shuffled, 3)],
        )

    def test_strata_are_spread(self):
        shards = make_shards.assign(ROWS, 3)
        six_medium = [sum(u.startswith("a") for u in uids(s)) for s in shards]
        self.assertEqual(six_medium, [1, 1, 1])

    def test_rejects_nonpositive_shards(self):
        with self.assertRaises(ValueError):
            make_shards.assign(ROWS, 0)


class SmokeTest(unittest.TestCase):
    def test_one_per_stratum_up_to_max_side(self):
        smoke = make_shards.smoke_subset(ROWS, per_stratum=1, max_side=9)
        self.assertEqual(uids(smoke), ["a0", "b0", "c0"])


class LoadTest(unittest.TestCase):
    def write(self, rows):
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        for r in rows:
            handle.write(json.dumps(r) + "\n")
        handle.close()
        return handle.name

    def test_filters_split_and_observation(self):
        path = self.write(ROWS + [row("t0", 6, "hard", split="train"), row("v0", 6, "hard", observation="vision")])
        self.assertEqual(sorted(uids(make_shards.load_rows(path))), sorted(uids(ROWS)))

    def test_duplicate_uid_is_an_error(self):
        path = self.write(ROWS + [row("a0", 6, "medium")])
        with self.assertRaises(ValueError):
            make_shards.load_rows(path)

    def test_main_writes_shards_smoke_and_manifest(self):
        path = self.write(ROWS)
        with tempfile.TemporaryDirectory() as out:
            make_shards.main([path, "--out", out, "--shards", "2"])
            files = sorted(p.name for p in Path(out).iterdir())
            self.assertEqual(files, ["manifest.json", "shard-01-of-02.jsonl", "shard-02-of-02.jsonl", "smoke.jsonl"])
            manifest = json.loads((Path(out) / "manifest.json").read_text())
            self.assertEqual(manifest["rows"], len(ROWS))
            self.assertEqual(sum(s["rows"] for s in manifest["shards"]), len(ROWS))
            with self.assertRaises(SystemExit):
                make_shards.main([path, "--out", out, "--shards", "2"])


if __name__ == "__main__":
    unittest.main()
