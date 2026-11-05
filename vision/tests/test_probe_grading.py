import copy
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe_grading as G  # noqa: E402

try:
    import murdoku_lab  # noqa: F401
    HAVE_LAB = True
except ImportError:
    HAVE_LAB = False
DATA = Path(os.environ.get("KIT_TEST_DATA", "/nonexistent"))
SMOKE9 = DATA / "validation.smoke9.both.jsonl"


def synthetic_query():
    """A 3x3 board: three areas, a standable chair, a blocking piano, a two-cell sofa, one pond cell."""
    scene = {
        "W": 3, "H": 3,
        "area_of": [0, 0, 1, 0, 1, 1, 2, 2, 2],
        "obj_of": ["chair", None, None, None, None, "piano", "bed", "bed", None],
        "props": [
            {"pid": "chair", "standable": True, "cells": [0], "landmark": False},
            {"pid": "piano", "standable": False, "cells": [5], "landmark": True},
            {"pid": "bed", "standable": True, "cells": [6, 7], "landmark": False},
        ],
        "terrain_of": ["floor"] * 8 + ["water"],
        "doors": [[1, 2], [3, 6]],
    }
    theme = {"objects": {"chair": "armchair", "piano": "grand piano", "bed": "sofa", "water": "pond"},
             "areas": ["Atrium", "Cellar", "Yard"]}
    return {"prompt_uid": "syn-vision", "murdoku_case": {"id": "syn", "scene": scene}, "murdoku_theme": theme}


class TruthAndPromptsTest(unittest.TestCase):
    def setUp(self):
        self.q = synthetic_query()

    def test_truth_layers(self):
        t = G.truth(self.q)
        self.assertEqual(t["areas"], ["1 1 2", "1 2 2", "3 3 3"])
        self.assertEqual(list(t["objects"]), ["armchair", "grand piano", "sofa"])
        self.assertEqual(t["objects"]["sofa"], {"standable": True, "cells": ["a3", "b3"]})
        self.assertEqual(t["ground"], {"floor": {"standable": True, "cells": "*"},
                                       "pond": {"standable": False, "cells": ["c3"]}})
        self.assertEqual(t["blocked"], ["c2", "c3"])
        self.assertEqual(t["doors"], [["b1", "c1"], ["a2", "a3"]])

    def test_messages_put_the_image_first_and_n_text_equals_v_text(self):
        text = G.vision_text(self.q)
        v, n = G.messages(text, "data:image/png;base64,AAAA"), G.messages(text, None)
        self.assertEqual(v[0], {"role": "system", "content": G.SYSTEM})
        self.assertEqual([p["type"] for p in v[1]["content"]], ["image_url", "text"])
        self.assertEqual([p["type"] for p in n[1]["content"]], ["text"])
        self.assertEqual(v[1]["content"][1]["text"].encode(), n[1]["content"][0]["text"].encode())
        self.assertIn("AREA NAMES (number: name)\n1: Atrium\n2: Cellar\n3: Yard\n", text)
        self.assertIn("3 columns x 3 rows", text)
        self.assertNotIn("CLUES", text)

    def test_canary_is_exact_under_a_trimming_template(self):
        """Why the probe canary (V-off - N-off) passed exactly on vLLM while the
        vision_bench preflight saw 758 + 1: chat templates such as Qwen3.5's |trim each message's
        content, so text whitespace survives only next to an image. The probe puts the image FIRST,
        so only leading whitespace of the text could be protected, and the probe texts have none;
        trailing whitespace sits at the end of the content with or without the image. Keep it so."""
        import struct
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import image_tokens
        import mock_vllm
        png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 680, 1157)
               + b"\x08\x02\x00\x00\x00" + b"\x00" * 4)
        url = "data:image/png;base64," + __import__("base64").b64encode(png).decode()
        image = image_tokens.formula_tokens(680, 1157)

        def canary(text):
            return (mock_vllm.count_tokens({"messages": G.messages(text, url)})
                    - mock_vllm.count_tokens({"messages": G.messages(text, None)}))

        for text in (G.vision_text(self.q), G.full_text(self.q)):
            self.assertEqual(text, text.lstrip())
            self.assertEqual(canary(text), image)
            self.assertEqual(canary(text + "\n"), image)  # trailing whitespace: dropped either way
        self.assertEqual(canary("\n" + G.vision_text(self.q)), image + 1)  # what the guard above prevents

    def test_text_and_full_prompts(self):
        block = "COMPACT SCENE — test block"
        self.assertIn("\n\n" + block + "\n\n", G.text_text(self.q, block))
        full = G.full_text(self.q)
        for key in ('"area_names"', '"people"', '"clues"', "TERRAIN KEY"):
            self.assertIn(key, full)
        for name in ("Atrium", "Cellar", "Yard", "armchair", "pond"):  # names come from the image only
            self.assertNotIn(name, full)

    def test_source_sha256(self):
        self.assertEqual(G.source_sha256(), hashlib.sha256(Path(G.__file__).read_bytes()).hexdigest())
        self.assertEqual(G.REBUILD_VERSION, "kit-rebuild/2")


class ParseTest(unittest.TestCase):
    def test_parse_response_variants(self):
        obj = {"areas": ["1"], "doors": []}
        raw = json.dumps(obj)
        self.assertEqual(G.parse_response(raw), (obj, None))
        self.assertEqual(G.parse_response("<think>{\"areas\": [\"9\"]}</think>\n" + raw)[0], obj)
        self.assertEqual(G.parse_response("thinking without an opening tag {\"areas\": 1}</think>" + raw)[0], obj)
        fenced = "Here:\n```json\n" + json.dumps(obj, indent=2) + "\n```\nDone."
        self.assertEqual(G.parse_response(fenced)[0], obj)
        self.assertEqual(G.parse_response("no json here"), (None, "no JSON object with an 'areas' key"))
        self.assertEqual(G.parse_response('{"objects": {}}')[0], None)
        self.assertEqual(G.parse_response(None), (None, "empty"))


class GradeTest(unittest.TestCase):
    def setUp(self):
        self.q = synthetic_query()
        self.t = json.loads(json.dumps(G.truth(self.q)))

    def test_truth_grades_perfect(self):
        g = G.grade(self.t, self.q)
        for key in ("board_exact", "area_exact", "partition_exact", "object_exact", "blocked_exact",
                    "ground_exact", "door_exact", "blocked_self_consistent"):
            self.assertIs(g[key], True, key)
        for key in ("area_acc", "area_acc_perm", "wall_f1", "object_f1", "blocked_f1", "door_f1",
                    "cells_all_layers_acc", "legend_std_acc"):
            self.assertEqual(g[key], 1.0, key)
        self.assertEqual(g["format_problems"], {})
        self.assertFalse(g["ground_trivial"])

    def test_best_bijection_on_a_known_permutation(self):
        true = [1, 1, 2, 2, 3, 3]
        pred = [2, 2, 3, 3, 1, 1]
        self.assertEqual(G.best_bijection(list(zip(true, pred)), true, pred), 6)
        pred[0] = 3
        self.assertEqual(G.best_bijection(list(zip(true, pred)), true, pred), 5)
        self.assertEqual(G.best_bijection([], [], []), 0)

    def test_swapped_area_numbers_keep_the_partition(self):
        swapped = dict(self.t, areas=["2 2 1", "2 1 1", "3 3 3"])
        g = G.grade(swapped, self.q)
        self.assertTrue(g["partition_exact"])
        self.assertFalse(g["area_exact"])
        self.assertFalse(g["board_exact"])
        self.assertEqual(g["wall_f1"], 1.0)

    def test_layers_count_format_problems(self):
        bad = {"areas": ["1 1", "1 2 2"], "objects": {"x": {"standable": True, "cells": ["a1", "z9"]},
                                                     "y": {"standable": False, "cells": ["a1"]}},
               "ground": {"floor": {"cells": "*"}, "grass": {"cells": "*"}},
               "blocked": ["q1"], "doors": [["a1"], ["a1", "b1"]]}
        L = G.layers(bad, 3, 3)
        self.assertEqual(L["problems"], {"areas_wrong_row_count": 1, "areas_wrong_row_length": 1,
                                         "objects_bad_cell": 1, "objects_double_booked": 1,
                                         "ground_several_defaults": 1, "blocked_bad_cell": 1,
                                         "doors_bad_pair": 1})
        self.assertEqual(L["doors"], {frozenset({0, 1})})
        self.assertEqual(G.layers({}, 2, 2)["problems"],
                         {"areas_missing": 1, "objects_missing": 1, "ground_missing": 1})

    def test_missed_blocked_mark(self):
        g = G.grade(dict(self.t, blocked=["c2"]), self.q)
        self.assertFalse(g["blocked_exact"])
        self.assertFalse(g["blocked_self_consistent"])
        self.assertFalse(g["board_exact"])
        self.assertTrue(g["object_exact"])


class GradeFullTest(unittest.TestCase):
    def setUp(self):
        self.q = synthetic_query()
        self.true_full = dict(json.loads(json.dumps(G.truth(self.q))),
                              area_names={"1": "Atrium", "2": "Cellar", "3": "Yard"},
                              people=[{"id": "A", "name": "Ann Lee", "victim": False},
                                      {"id": "B", "name": "Bo Ray", "victim": True}],
                              clues={"01": "Ann Lee was beside the armchair.", "02": "Bo Ray was in the Yard."})

    def grade(self, pred, **kw):
        return G.grade_full(pred, self.q, true_full=self.true_full, **kw)

    def test_truth_is_exact(self):
        g = self.grade(copy.deepcopy(self.true_full), p_star=True)
        self.assertTrue(g["board_exact"])
        self.assertTrue(g["clue_all_exact"] and g["people_exact"] and g["area_names_exact"])
        self.assertEqual((g["clue_exact_rate"], g["clue_nows_rate"], g["clue_char_similarity"]), (1.0, 1.0, 1.0))
        self.assertTrue(g["p_star_s2"])
        self.assertIsNone(self.grade(copy.deepcopy(self.true_full))["p_star_s2"])
        self.assertFalse(self.grade(copy.deepcopy(self.true_full), p_star=False)["p_star_s2"])

    def test_normalisation(self):
        pred = copy.deepcopy(self.true_full)
        pred["clues"] = {"1": "  Ann Lee was beside\nthe   armchair. ", "clue-02": "Bo Ray was in the Yard."}
        pred["area_names"] = {"01": " Atrium", "2": "Cellar ", "3": "Yard"}
        pred["people"] = [{"id": "b", "name": "Bo  Ray", "victim": True}, {"id": "A", "name": "Ann Lee", "victim": False}]
        g = self.grade(pred, p_star=True)
        self.assertTrue(g["clue_all_exact"])
        self.assertTrue(g["area_names_exact"])
        self.assertTrue(g["people_exact"])
        self.assertTrue(g["p_star_s2"])

    def test_errors(self):
        pred = copy.deepcopy(self.true_full)
        pred["clues"] = {"01": "AnnLee was beside the armchair.", "02": "Bo Ray was in the Cellar."}
        pred["people"] = [{"id": "A", "name": "Ann Lee", "victim": True}, {"id": "B", "name": "Bo Ray", "victim": True}]
        pred["area_names"] = {"1": "Atrium", "2": "Cellar"}
        g = self.grade(pred, p_star=True)
        self.assertFalse(g["clue_all_exact"])
        self.assertEqual(g["clue_exact_rate"], 0.0)
        self.assertEqual(g["clue_nows_rate"], 0.5)  # only the missing space differs in clue 1
        self.assertTrue(0.8 < g["clue_char_similarity"] < 1.0)
        self.assertFalse(g["people_exact"])
        self.assertFalse(g["area_names_exact"])
        self.assertFalse(g["p_star_s2"])
        unparsed = self.grade(None, p_star=False)
        self.assertFalse(unparsed["parsed"] or unparsed["clue_all_exact"])

    def test_clue_key(self):
        self.assertEqual([G.clue_key(k) for k in ("01", "1", 7, "clue-03", "Clue 12", "x")],
                         ["clue-1", "clue-1", "clue-7", "clue-3", "clue-12", None])


@unittest.skipUnless(HAVE_LAB, "murdoku_lab is not importable (run with the lab venv, see README)")
@unittest.skipUnless(SMOKE9.is_file(), "set KIT_TEST_DATA to a directory with validation.smoke9.both.jsonl")
class RebuildTest(unittest.TestCase):
    """The lab half of probe_grading (kit-rebuild/2) on the smoke9 cases."""

    @classmethod
    def setUpClass(cls):
        rows = [json.loads(line)["query"] for line in SMOKE9.read_text().splitlines() if line.strip()]
        cls.text = {q["paired_case_id"]: q for q in rows if q["murdoku_observation"] == "text"}
        cls.vision = {q["paired_case_id"]: q for q in rows if q["murdoku_observation"] == "vision"}

    def truth(self, case_id):
        return json.loads(json.dumps(G.truth(self.vision[case_id])))

    def test_truth_rebuilds_the_scene_and_is_solvable(self):
        self.assertEqual(len(self.vision), 9)
        for case_id, qv in sorted(self.vision.items()):
            block = G.scene_block(self.text[case_id])
            self.assertEqual(self.text[case_id]["messages"][1]["content"].count(block), 1, case_id)
            res = G.rebuild(self.truth(case_id), qv)
            self.assertEqual((res.code, res.notes), (None, []), case_id)
            self.assertTrue(G.scene_equal(res.case, qv), case_id)
            self.assertEqual(G.scene_block(qv, res.case), block, case_id)
            self.assertFalse(res.case.scene.allow_disconnected_areas)
            sv = G.solvable(self.truth(case_id), qv)
            self.assertTrue(sv["solvable"], (case_id, sv))
            self.assertIsNone(sv["code"])

    def test_unknown_name_becomes_its_own_pid(self):
        q = self.vision["3ab77f3db998dc35"]
        t = self.truth("3ab77f3db998dc35")
        t["objects"]["Lamp  Post"] = t["objects"].pop("guitar")
        res = G.rebuild(t, q)
        self.assertIsNone(res.code)
        self.assertIn("unknown object 'lamp post'", res.notes)
        pids = {p.pid for p in res.case.scene.props}
        self.assertIn("lamp post", pids)
        self.assertFalse(any(x.startswith("unk:") for x in pids))
        block = G.scene_block(q, res.case)
        self.assertIn(" lamp post — ", block)
        self.assertNotIn("guitar", block)
        self.assertFalse(G.scene_equal(res.case, q))

    def test_name_collisions(self):
        q = self.vision["3ab77f3db998dc35"]
        for word in ("piano", "water", "floor"):  # a true pid, a terrain id, a terrain id
            t = self.truth("3ab77f3db998dc35")
            t["objects"][word] = t["objects"].pop("guitar")
            res = G.rebuild(t, q)
            self.assertEqual((res.case, res.code), (None, "name_collision"), word)
        golf = self.vision["992c206c4bf740b7"]  # theme object keys: flag, golf_cart, sand, tee, ...
        t = self.truth("992c206c4bf740b7")
        t["objects"]["tee"] = t["objects"].pop("chair")
        self.assertEqual(G.rebuild(t, golf).code, "name_collision")
        self.assertEqual(G.solvable(t, golf)["code"], "name_collision")

    def test_missing_ground_is_floor(self):
        q = self.vision["1d9e75b35bfe6318"]
        t = self.truth("1d9e75b35bfe6318")
        del t["ground"]
        res = G.rebuild(t, q)
        self.assertIsNone(res.code)
        self.assertIn("ground missing -> floor (36 cells)", res.notes)
        self.assertTrue(G.scene_equal(res.case, q))  # an all-floor board loses nothing
        golf = self.vision["992c206c4bf740b7"]
        t = self.truth("992c206c4bf740b7")
        t["ground"] = {name: spec for name, spec in t["ground"].items() if spec["cells"] != "*"}
        res = G.rebuild(t, golf)
        self.assertIsNone(res.code)
        self.assertTrue(any(n.startswith("ground missing -> floor (") for n in res.notes))
        self.assertFalse(G.scene_equal(res.case, golf))

    def test_disconnected_area(self):
        q = self.vision["1d9e75b35bfe6318"]
        t = self.truth("1d9e75b35bfe6318")
        rows = [r.split() for r in t["areas"]]
        rows[0][0], rows[5][5] = rows[5][5], rows[0][0]  # opposite corners of different areas
        self.assertNotEqual(rows[0][0], rows[5][5])
        t["areas"] = [" ".join(r) for r in rows]
        res = G.rebuild(t, q)
        self.assertEqual((res.case, res.code), (None, "area_disconnected"))

    def test_bad_area_ids_and_unparsed(self):
        q = self.vision["1d9e75b35bfe6318"]
        t = self.truth("1d9e75b35bfe6318")
        self.assertEqual(G.rebuild(dict(t, areas=t["areas"][:-1]), q).code, "area_grid_incomplete")
        self.assertEqual(G.rebuild(dict(t, areas=[r.replace("1", "9") for r in t["areas"]]), q).code,
                         "area_ids_not_1_m")
        self.assertEqual(G.rebuild(None, q).code, "unparsed")
        self.assertEqual(G.solvable(None, q)["code"], "unparsed")

    def test_non_adjacent_door_is_dropped(self):
        q = self.vision["3ab77f3db998dc35"]
        t = self.truth("3ab77f3db998dc35")
        t["doors"].append(["a1", "c1"])
        res = G.rebuild(t, q)
        self.assertIn("dropped non-adjacent door", res.notes)
        self.assertTrue(G.scene_equal(res.case, q))

    def test_truth_full_matches_the_vision_text(self):
        q = self.vision["1d9e75b35bfe6318"]
        tf = G.truth_full(q)
        statement = q["messages"][1]["content"][0]["text"]
        for number, text in tf["clues"].items():
            self.assertIn(f"clue-{int(number)}: {text}\n", statement)
        for number, name in tf["area_names"].items():
            self.assertIn(f"\n{number}: {name}\n", statement)
        self.assertEqual(sum(p["victim"] for p in tf["people"]), 1)
        g = G.grade_full(json.loads(json.dumps(tf)), q, p_star=True)
        self.assertTrue(g["board_exact"] and g["clue_all_exact"] and g["people_exact"] and g["area_names_exact"])
        self.assertTrue(g["p_star_s2"])


if __name__ == "__main__":
    unittest.main()
