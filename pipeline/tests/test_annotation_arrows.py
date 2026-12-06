import unittest
import cv2
import numpy as np
from recognition.annotation_arrows import recover_leading_arrows, horizontal_arrow


class AnnotationArrowTests(unittest.TestCase):
    def recover(self, direction=None, text='positive terms', duplicate=False, dash=False):
        rgb = np.full((110, 280, 3), 255, np.uint8)
        color = (210, 25, 30)
        if direction == 'left':
            cv2.arrowedLine(rgb, (85, 44), (48, 44), color, 2, tipLength=.35)
        elif direction == 'right':
            cv2.arrowedLine(rgb, (48, 44), (85, 44), color, 2, tipLength=.35)
        elif dash:
            cv2.line(rgb, (48, 44), (85, 44), color, 2)
        lines = [{'text': 'positive', 'bbox': [100, 30, 155, 60]}]
        if duplicate:
            lines.append({'text': 'positive', 'bbox': [100, 70, 155, 100]})
        segment = {'text': text, 'ink_color': 'D2191E'}
        item = {'kind': 'paragraph', 'segments': [segment], 'layout': {'bbox': [0, 0, 280, 110]}}
        recover_leading_arrows([item], rgb, lines, lambda b: 'D2191E')
        return segment

    def test_left(self):
        self.assertEqual(self.recover('left')['text'], '← positive terms')

    def test_right(self):
        self.assertEqual(self.recover('right')['text'], '→ positive terms')

    def test_no_arrow(self):
        self.assertEqual(self.recover()['text'], 'positive terms')

    def test_dash(self):
        self.assertEqual(self.recover(dash=True)['text'], 'positive terms')

    def test_no_duplicate(self):
        self.assertEqual(self.recover('left', '← positive terms')['text'], '← positive terms')

    def test_ambiguous_anchor(self):
        self.assertEqual(self.recover('left', duplicate=True)['text'], 'positive terms')

    def test_color_run(self):
        self.assertEqual(self.recover('left')['ink_runs'], [{'start': 0, 'end': 1, 'color': 'D2191E'}])

if __name__ == '__main__':
    unittest.main()
