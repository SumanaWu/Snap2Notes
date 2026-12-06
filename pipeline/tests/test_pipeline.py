import sys
from pathlib import Path
import unittest
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.image_geometry import clip_box, order_quad
from pipeline import assemble_blocks, apply_corrections, reading_order, math_candidate, join_inline_fragments, operator_disagreement
from ocr.ocr_ensemble import fuse, operator_normalizer, resolve_undeclared_symbol


class GeometryTests(unittest.TestCase):
    def test_clipping_and_rejecting_empty_box(self):
        self.assertEqual(clip_box([-5, -4, 110, 90], 100, 80), [0, 0, 100, 80])
        with self.assertRaises(ValueError):
            clip_box([2, 2, 2, 2], 100, 100)

    def test_perspective_roundtrip(self):
        q = order_quad([[120, 80], [15, 90], [20, 10], [110, 15]])
        self.assertEqual(q[0].tolist(), [20, 10])
        m = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [99, 0], [99, 79], [0, 79]]))
        points = np.float32([[[30, 30], [60, 55]]])
        result = cv2.perspectiveTransform(cv2.perspectiveTransform(points, m), np.linalg.inv(m))
        np.testing.assert_allclose(result, points, atol=0.001)

    def test_formula_preserves_image_and_suppresses_duplicate_ocr(self):
        raw = [{"label": "formula", "score": .8, "coordinate": [10, 20, 180, 50]}]
        lines = [{"bbox": [15, 24, 170, 45], "text": "x = wrong OCR", "confidence": .9}]
        result = assemble_blocks(raw, lines, 200, 100, .35)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["type"], "formula")

    def test_columns_not_interleaved(self):
        blocks = [{"id": "L1", "bbox": [0, 0, 40, 10]}, {"id": "R1", "bbox": [100, 0, 140, 10]},
                  {"id": "L2", "bbox": [0, 20, 40, 30]}, {"id": "R2", "bbox": [100, 20, 140, 30]}]
        self.assertEqual([b["id"] for b in reading_order(blocks, 140)], ["L1", "L2", "R1", "R2"])

    def test_full_width_heading_before_columns(self):
        blocks = [{"id": "heading", "bbox": [0, 0, 150, 12]},
                  {"id": "right", "bbox": [100, 30, 150, 140]},
                  {"id": "left", "bbox": [0, 32, 55, 142]}]
        self.assertEqual([b["id"] for b in reading_order(blocks, 150)], ["heading", "left", "right"])

    def test_structured_math_region_not_discarded_as_algorithm(self):
        raw = [{"label": "algorithm", "score": .9, "coordinate": [10, 20, 180, 90]}]
        lines = [{"bbox": [15, 24, 170, 45], "text": "x = y", "confidence": 1}]
        result = assemble_blocks(raw, lines, 200, 120, .35, model_name="PP-DocLayoutV3")
        self.assertEqual(result[0]["type"], "formula")
        self.assertEqual(result[0]["source_label"], "algorithm")

    def test_ocr_verifier_does_not_blindly_replace_primary(self):
        primary = [{"bbox": [0, 0, 100, 20], "text": "H implies A", "confidence": 1}]
        color = [{"bbox": [0, 0, 100, 20], "text": "H implies A", "confidence": 1}]
        result = fuse(primary, color, [{"text": "A implies A", "confidence": .99}])
        self.assertEqual(result[0]["text"], "H implies A")
        self.assertIn("paddle_rec", result[0]["alternatives"])

    def test_ocr_replacement_needs_cross_model_agreement(self):
        primary = [{"bbox": [0, 0, 100, 20], "text": "A implies A", "confidence": 1}]
        color = [{"bbox": [0, 0, 100, 20], "text": "H implies A", "confidence": .5}]
        result = fuse(primary, color, [{"text": "H implies A", "confidence": .8}])
        self.assertEqual(result[0]["text"], "H implies A")
        self.assertEqual(result[0]["selected_by"], "color_vision_and_paddle_agreement")

    def test_detached_predicate_label_stays_with_its_line(self):
        result = join_inline_fragments([{"bbox":[10,10,20,30],"text":"H","confidence":.5},
                                       {"bbox":[35,11,200,31],"text":"the hush button","confidence":1}])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["text"],"H the hush button")

    def test_connective_correction_requires_page_context(self):
        self.assertEqual(operator_normalizer("not, and, implies, iff")("P imples Q"),"P implies Q")
        self.assertEqual(operator_normalizer("unrelated page")("P imples Q"),"P imples Q")

    def test_symbol_constraint_does_not_rewrite_valid_variables(self):
        symbols={"P","Q","R"}
        self.assertEqual(resolve_undeclared_symbol("(not I) implies Q","(not R) implies Q",symbols),"(not R) implies Q")
        self.assertEqual(resolve_undeclared_symbol("(not P) implies Q","(not R) implies Q",symbols),"(not P) implies Q")
        self.assertEqual(resolve_undeclared_symbol("(not I) implies Q","(not R) implies P",symbols),"(not I) implies Q")

    def test_missing_operator_cannot_be_hidden_by_text_normalization(self):
        self.assertTrue(operator_disagreement({"a":"P vs. - Q","b":"P vs. Q"}))
        self.assertFalse(operator_disagreement({"a":"P - Q","b":"P — Q"}))

    def test_toolbar_suppressed_even_without_model_proposal(self):
        lines=[{"bbox":[1,1,95,9],"text":"History Bookmarks","confidence":1},
               {"bbox":[1,30,95,40],"text":"Actual lecture content","confidence":1}]
        result=assemble_blocks([],lines,100,100,.35)
        self.assertEqual([b['type'] for b in result],["ignore","text"])

    def test_inline_formula_keeps_the_whole_text_line(self):
        raw = [{"label": "formula", "score": .8, "coordinate": [50, 10, 80, 30]},
               {"label": "formula", "score": .7, "coordinate": [120, 10, 145, 30]}]
        lines = [{"bbox": [5, 10, 180, 30], "text": "definition with x and y", "confidence": 1}]
        result = assemble_blocks(raw, lines, 200, 100, .35)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["bbox"], [5, 10, 180, 30])

    def test_logic_is_preserved_as_math(self):
        self.assertTrue(math_candidate("(S and not H and not D) implies A"))
        self.assertFalse(math_candidate("Translate the following sentences"))
        self.assertFalse(math_candidate("Exam 1 - CS29a Fall23 9/13/2023"))

    def test_browser_toolbar_is_not_a_lecture_figure(self):
        raw = [{"label": "image", "score": .8, "coordinate": [0, 0, 199, 15]}]
        lines = [{"bbox": [5, 2, 150, 12], "text": "History Bookmarks Profiles", "confidence": 1},
                 {"bbox": [5, 35, 180, 50], "text": "A useful lecture paragraph", "confidence": 1}]
        result = assemble_blocks(raw, lines, 200, 100, .35, np.full((100, 200, 3), 220, np.uint8))
        self.assertEqual([b["type"] for b in result], ["ignore", "text"])
        self.assertEqual(result[1]["text"], "A useful lecture paragraph")

    def test_corrections_reject_path_traversal(self):
        document = {"pages": [{"id": "p001", "rectified_size": [100, 100], "blocks": []}]}
        edits = {"pages": [{"id": "p001", "blocks": [{"id": "../../bad", "type": "figure", "bbox": [0, 0, 10, 10]}]}]}
        with self.assertRaises(ValueError):
            apply_corrections(document, edits)

    def test_correction_order_and_bounds(self):
        document = {"pages": [{"id": "p001", "rectified_size": [100, 100], "blocks": []}]}
        edits = {"pages": [{"id": "p001", "blocks": [{"id": "manual_1", "type": "figure", "bbox": [-1, 0, 110, 50]}]}]}
        apply_corrections(document, edits)
        self.assertEqual(document["pages"][0]["blocks"][0]["bbox"], [0, 0, 100, 50])


if __name__ == "__main__":
    unittest.main()
