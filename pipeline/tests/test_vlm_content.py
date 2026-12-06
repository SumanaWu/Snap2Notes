import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recognition.vlm_content import (
    apply_focus, focus_answer, markdown_items, recognition_regions, region_transcription,
)
from export.latex_content import make_tex
from recognition.math_geometry import superscript_loop_count
import numpy as np
import cv2


class DocumentVLMTests(unittest.TestCase):
    def test_loop_evidence_distinguishes_raised_eight(self):
        image=np.full((100,100,3),255,np.uint8)
        cv2.putText(image,'2',(8,90),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),2)
        cv2.putText(image,'8',(40,60),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,0,0),2)
        self.assertEqual(superscript_loop_count(image,[0,0,100,100]),2)
    def test_mixed_handwritten_note_keeps_prose_and_native_math(self):
        items=markdown_items('Circulation: $\\int_C \\vec{F}\\cdot d\\vec{r}$\n\n$$\\oint_C M\\,dy-N\\,dx$$')
        self.assertEqual([v['kind'] for v in items],['paragraph','math'])
        self.assertIn(r'\oint_C',items[1]['latex'])
        self.assertIn('Circulation:',items[0]['segments'][0]['text'])

    def test_multiline_determinant_is_not_split_into_prose(self):
        items=markdown_items(r'$$\begin{vmatrix}i&j&k\\a&b&0\\0&0&1\end{vmatrix}$$')
        self.assertEqual(len(items),1)
        self.assertIn(r'\begin{vmatrix}',items[0]['latex'])
        self.assertIn('&',items[0]['latex'])

    def test_inline_matrix_gets_a_width_constrained_display(self):
        content={'pages':[{'items':[{'kind':'paragraph','segments':[
            {'text':'Orientation assumed.'},{'latex':r'\begin{vmatrix}i&j\\a&b\end{vmatrix}'}]}]}]}
        tex=make_tex(content)
        self.assertIn(r'Orientation assumed.\par',tex)
        self.assertIn(r'\begin{adjustbox}{max width=\linewidth}',tex)

    def test_tex_delimiters_and_header(self):
        items=markdown_items('# Lecture\nA \\(x^2\\)\n\\[a=b\\]')
        self.assertEqual([v['kind'] for v in items],['heading','paragraph','math'])
        tex=make_tex({'pages':[{'items':items}]})
        self.assertIn(r'\large\bfseries Lecture',tex)

    def test_model_table_is_editable_and_placeholder_is_omitted(self):
        items=markdown_items('<table><tr><td>VA</td><td>$2^8$</td></tr></table>\n![figure](x.png)')
        self.assertEqual(len(items),1);self.assertEqual(items[0]['kind'],'table')
        self.assertNotIn(r'\includegraphics',make_tex({'pages':[{'items':items}]}))

    def test_markdown_table_preserves_currency_and_native_math(self):
        items = markdown_items('Wage | Hourly | Expression\n---|---|:---:\nI | $35.13 | $x^2$\n\nNext topic')
        self.assertEqual([item['kind'] for item in items], ['table', 'paragraph'])
        self.assertEqual(items[0]['rows'][1], [[{'text': 'I'}], [{'text': '$35.13'}], [{'latex': 'x^2'}]])
        self.assertIn(r'I & \$35.13 & \(x^2\)', make_tex({'pages': [{'items': items}]}))

    def test_fine_layout_cannot_restore_excluded_figures(self):
        toolbar, person, diagram = [0, 0, 1000, 100], [820, 595, 1000, 800], [200, 300, 510, 550]
        page = {'rectified_size': [1000, 800], 'ocr_lines': [{'text': 'History', 'bbox': [40, 20, 120, 45]}],
                'blocks': [{'type': 'ignore', 'bbox': box} for box in (toolbar, person)]}
        raw = [{'label': 'text', 'score': .8, 'coordinate': [5, 0, 998, 102]}]
        fine = [{'label': 'image', 'score': .8, 'coordinate': box} for box in (toolbar, person, diagram)]
        self.assertEqual(recognition_regions(page, raw, fine), [{'bbox': diagram, 'task': 'figure', 'role': 'figure'}])

    def test_two_column_board_is_read_by_columns(self):
        page={'rectified_size':[1000,800],'blocks':[],'ocr_lines':[]}
        raw=[{'label':'text','score':.9,'coordinate':[40,160,540,760]},
             {'label':'text','score':.9,'coordinate':[560,170,980,740]},
             {'label':'text','score':.9,'coordinate':[120,80,500,140]}]
        regions=recognition_regions(page,raw)
        self.assertEqual([r['role'] for r in regions],['heading','column','column'])
        self.assertLess(regions[1]['bbox'][0],regions[2]['bbox'][0])

    def test_prose_in_formula_proposal_is_still_read_as_text(self):
        page={'rectified_size':[1000,800],'blocks':[],'ocr_lines':[
            {'text':'effective interest rate','bbox':[20,20,700,80]}]}
        raw=[{'label':'display_formula','score':.9,'coordinate':[10,10,800,170]}]
        self.assertEqual(recognition_regions(page,raw)[0]['task'],'text')

    def test_unsafe_model_math_fails_explicitly(self):
        with self.assertRaises(ValueError):markdown_items(r'$$\input{/etc/passwd}$$')

    def test_unbalanced_fraction_has_unique_repair(self):
        region = {'id': 'p003_003', 'task': 'text'}
        broken = r'The weights sum to $1$ so $\frac{e^{-x}{Z_t}$ $\Rightarrow Z_t>0$'
        corrected = broken.replace(r'e^{-x}{Z_t}', r'e^{-x}}{Z_t}')
        checked, used_verifier = region_transcription(region, broken, corrected)
        self.assertTrue(used_verifier)
        self.assertIn({'latex': r'\frac{e^{-x}}{Z_t}'}, checked[0]['segments'])

        fallback, used_verifier = region_transcription(region, broken, None)
        self.assertFalse(used_verifier)
        self.assertEqual(fallback, checked)

    def test_unrecoverable_formula_is_escaped_and_surrounding_math_survives(self):
        region = {'id': 'p003_003', 'task': 'text'}
        for malformed in (r'\frac{a}{b', r'\frac{e^{x}{a}{b}'):
            with self.subTest(malformed=malformed):
                broken = f'Given $x$, consider ${malformed}$, so $x>0$.'
                items, _ = region_transcription(region, broken, broken)
                segments = items[0]['segments']
                self.assertEqual([segment['latex'] for segment in segments if 'latex' in segment], ['x', 'x>0'])
                self.assertIn({'text': malformed}, segments)
                self.assertIn(r'\textbackslash{}frac', make_tex({'pages': [{'items': items}]}))

    def test_invalid_verification_uses_valid_model_draft(self):
        region = {'id': 'p001_000', 'task': 'formula'}
        items, used_verifier = region_transcription(region, r'\frac{1}{x}', r'$$\frac{1}{x$$')
        self.assertFalse(used_verifier)
        self.assertEqual(items, [{'kind':'math','latex':r'\frac{1}{x}'}])

    def test_focused_subscript_is_replaced_inside_a_larger_fraction(self):
        items=[{'kind':'math','latex':r'\frac{k}{(1+R\ast(T))^T}'}]
        changes=apply_focus(items,[{'latex':r'R_{\ast}(T)','bbox':[1,2,3,4]}])
        self.assertTrue(changes)
        self.assertIn(r'R_{\ast}(T)',items[0]['latex'])

    def test_focused_equation_does_not_replace_unrelated_formula(self):
        items=[{'kind':'math','latex':r'x^2+y^2=1'}]
        self.assertFalse(apply_focus(items,[{'latex':r'R_{\ast}(T)','bbox':[1,2,3,4]}]))

    def test_focus_cannot_replace_a_product_with_a_hallucinated_fraction(self):
        latex=r'T(x,y,z)=\prod_{i=1}^n(1-(x_i+y_i+z_i)^2)'
        items=[{'kind':'math','latex':latex}]
        apply_focus(items,[{'latex':r'T(x,y,z)=\frac{n}{n}(1-(x_i+y_i+z_i)^2)','bbox':[1,2,3,4]}])
        self.assertEqual(items[0]['latex'],latex)

    def test_focus_preserves_contextual_sum_limit_and_rejects_unpaired_bar(self):
        latex=r'\min\{r:T=\sum_{j=1}^r f_j\}'
        items=[{'kind':'math','latex':latex}]
        apply_focus(items,[{'latex':latex.replace('^r','^k'),'bbox':[1,2,3,4]}])
        self.assertEqual(items[0]['latex'],latex)
        self.assertFalse(apply_focus([{'kind':'math','latex':'x+y=0'}],[{'latex':'|x+y=0','bbox':[1,2,3,4]}]))

    def test_contour_integral_survives_math_spacing(self):
        items=[{'kind':'math','latex':'Mdy-Nds'}]
        self.assertTrue(apply_focus(items,[{'latex':r'=\oint M\,dy-N\,ds','bbox':[1,2,3,4]}]))
        self.assertIn(r'\oint',items[0]['latex'])

    def test_numeric_index_uses_independent_digit_evidence(self):
        self.assertEqual(focus_answer(r'$$X_1\geq0$$',r'$$x_i\geq0$$','1p≥0'),r'$$X_1\geq0$$')
        self.assertEqual(focus_answer(r'$$X_{1}\geq0$$',r'$$x _ { i } \geq0$$','1p≥0'),r'$$X_{1}\geq0$$')
        self.assertEqual(focus_answer(r'$$R\ast(T)$$',r'$$R_{*}(T)$$','R+(T)'),r'$$R_{*}(T)$$')

    def test_case_only_disagreement_uses_visible_word_case(self):
        self.assertEqual(focus_answer(r'$$x_1\geq x_0$$',r'$$X_1\geq X_0$$','X, > X.'),r'$$X_1\geq X_0$$')

    def test_local_index_fix_preserves_other_inequality_and_strict_condition(self):
        items=[{'kind':'math','latex':r'X_0\leq0,X_i\geq0'},
               {'kind':'math','latex':r'>(1+r)x_0'}]
        apply_focus(items,[{'latex':r'X_1\geq0','bbox':[1,2,3,4],'numeric_index_evidence':True}])
        self.assertEqual(items[0]['latex'],r'X_0\leq0,X_1\geq0')
        apply_focus(items,[{'latex':r'x_1\geq(1+r)x_0','bbox':[1,2,3,4]}])
        self.assertEqual(items[1]['latex'],r'>(1+r)x_0')

    def test_uncovered_heading_is_recovered_without_background_ui(self):
        page={'rectified_size':[1000,800],'blocks':[{'type':'ignore','bbox':[0,0,1000,40]}],
              'ocr_lines':[{'text':'Toolbar','bbox':[0,0,1000,30]},
                           {'text':'Second case','bbox':[10,400,500,450]}]}
        raw=[{'label':'text','score':.9,'coordinate':[10,80,900,350]}]
        regions=recognition_regions(page,raw)
        self.assertEqual(sum(r['role']=='recovered_text' for r in regions),1)

    def test_weak_ocr_only_ghost_is_skipped_but_dark_uncovered_text_is_kept(self):
        rgb = np.full((140, 440, 3), 245, np.uint8)
        lines = [
            {'text': 'Light ghost', 'bbox': [10, 10, 220, 55], 'confidence': .37},
            {'text': 'Dark heading', 'bbox': [10, 70, 240, 115], 'confidence': .37},
        ]
        cv2.putText(rgb, 'Light ghost', (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (175, 175, 175), 2)
        cv2.putText(rgb, 'Dark heading', (15, 104), cv2.FONT_HERSHEY_SIMPLEX, 1, (25, 25, 25), 2)
        page = {'rectified_size': [440, 140], 'blocks': [], 'ocr_lines': lines}
        regions = recognition_regions(page, [], rgb=rgb)
        self.assertEqual(regions, [{'bbox': lines[1]['bbox'], 'task': 'text', 'role': 'recovered_text'}])


if __name__=='__main__':unittest.main()
