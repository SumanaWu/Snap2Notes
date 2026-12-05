import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from latex_content import math_text, math_risk, make_tex, text_tex, clean_math, numeric_percent_candidate, numeric_identity_loss


class ContentExportTests(unittest.TestCase):
    def test_fractions_and_exponents_are_real_latex(self):
        value=math_text('1/4 + x^2 = 25%')
        self.assertIn(r'\frac{1}{4}',value)
        self.assertIn(r'x^{2}',value)
        self.assertIn(r'25\%',value)

    def test_logic_words_compile_as_mathematical_operators(self):
        value=math_text('(S and not H) implies A')
        self.assertIn(r'\land',value);self.assertIn(r'\neg',value);self.assertIn(r'\Rightarrow',value)

    def test_external_io_commands_cannot_enter_model_math(self):
        self.assertGreaterEqual(math_risk(r'\input{/tmp/a}'),100)
        self.assertGreaterEqual(math_risk(r'\includegraphics{formula.png}'),100)

    def test_pdf_source_contains_only_content_and_true_figures(self):
        content={'pages':[{'items':[{'kind':'paragraph','segments':[{'text':'Example'}]},
                                   {'kind':'math','latex':r'\frac{5}{11}'},
                                   {'kind':'figure','path':'figures/chart.png','width_fraction':.7}]}]}
        tex=make_tex(content)
        self.assertIn(r'\frac{5}{11}',tex)
        self.assertEqual(tex.count(r'\includegraphics'),1)
        for auxiliary in ['待核对','图示','Organized notes','OCR draft','source_name','b001']:
            self.assertNotIn(auxiliary,tex)
        self.assertIn(r'\pagestyle{empty}',tex)

    def test_literal_text_is_not_interpreted_as_tex(self):
        self.assertEqual(text_tex('A&B_1%'),r'A\&B\_1\%')

    def test_math_homoglyphs_do_not_leave_missing_cyrillic_glyphs(self):
        self.assertEqual(math_text('х^2 + у^2'),r'x^{2} + y^{2}')
        self.assertEqual(clean_math('х+у'),'x+y')

    def test_math_delimiter_cleanup_preserves_arrow_commands(self):
        self.assertEqual(clean_math(r'X\rightarrow Y\leftarrow Z'),r'X\rightarrow Y\leftarrow Z')
        self.assertEqual(clean_math(r'\left|x\right|'),r'\left|x\right|')
        self.assertEqual(clean_math(r'\left|x'),'|x')

    def test_bare_prose_in_model_math_is_typeset_as_text(self):
        self.assertEqual(clean_math(r'\Rightarrow arbitrage-free:'),r'\Rightarrow \text{arbitrage-free}:')

    def test_numeric_percentage_identity_selects_matching_candidate(self):
        correct=r'\frac{1}{6}=16\frac{2}{3}\%,\frac{5}{6}=83\frac{1}{3}\%'
        wrong=correct.replace('83','63')
        self.assertEqual(numeric_identity_loss(correct),0)
        self.assertGreater(numeric_identity_loss(wrong),0)
        self.assertIsNone(numeric_identity_loss('x=2'))

    def test_percent_constraint_preserves_actual_multiplication(self):
        candidate=r'\frac{1}{5}=20x,\frac{3}{5}=3\times20x=60x'
        normalized=numeric_percent_candidate(candidate)
        self.assertEqual(numeric_identity_loss(normalized),0)
        self.assertIn(r'3\times20\%',normalized)
        self.assertEqual(numeric_percent_candidate('y=2x'),'y=2x')


if __name__=='__main__':unittest.main()
