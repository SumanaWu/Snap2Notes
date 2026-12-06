from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export.markdown_content import make_markdown


class MarkdownExportTests(unittest.TestCase):
    def test_cached_math_color_commands_leave_nested_math_intact(self):
        content = {"pages": [{"items": [
            {"kind": "math", "latex": r"\color[HTML]{AB2200}x=\textcolor{blue}{\frac{a}{b}}"},
            {"kind": "paragraph", "segments": [{"latex": r"\color{red}y"}]},
        ]}]}
        self.assertEqual(make_markdown(content), "$$\nx={\\frac{a}{b}}\n$$\n\n$y$\n")

    def test_markdown_preserves_prose_math_tables_and_page_order(self):
        content = {"pages": [{"items": [
            {"kind": "heading", "segments": [{"text": "笔记"}]},
            {"kind": "paragraph", "segments": [
                {"text": "• Let "}, {"latex": "a_i"}, {"text": " cost $5."},
            ]},
            {"kind": "table", "header": False, "rows": [
                [[{"text": "A|B"}], [{"latex": r"\frac{1}{2}"}]],
                [[{"text": "Next"}]],
            ]},
        ]}, {"items": [{"kind": "math", "latex": r"\sum_i a_i"}]}]}
        self.assertEqual(make_markdown(content), (
            "# 笔记\n\n- Let $a_i$ cost \\$5.\n\n"
            "|  |  |\n| --- | --- |\n| A\\|B | $\\frac{1}{2}$ |\n| Next |  |\n\n"
            "---\n\n$$\n\\sum_i a_i\n$$\n"
        ))

    def test_geometry_orders_columns_before_export(self):
        def paragraph(label, bbox):
            return {"kind": "paragraph", "segments": [{"text": label}],
                    "layout": {"region": label, "bbox": bbox}}
        content = {"pages": [{"source_size": [100, 100], "items": [
            paragraph("Right", [60, 0, 100, 80]),
            paragraph("Left", [0, 0, 40, 80]),
        ]}]}
        self.assertEqual(make_markdown(content), "Left\n\nRight\n")
