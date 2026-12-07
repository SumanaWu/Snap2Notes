"""Iteration-3 M6 speed helpers: crop sizing, selective verification, token budgets, resident VLM server."""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition import vlm_server
from recognition.vlm_content import crop_scale, needs_verification, region_transcription, token_budget, vote_lines
from runtime.runtime_support import model_ready


def line(box, text='word'):
    return {'bbox': box, 'text': text}


class CropScaleTests(unittest.TestCase):
    def test_legacy_rule_enlarges_towards_1400(self):
        self.assertEqual(crop_scale((700, 300), [0, 0, 700, 300], []), 2)
        self.assertEqual(crop_scale((2800, 300), [0, 0, 2800, 300], []), 1)

    def test_line_height_sizes_by_handwriting(self):
        lines = [line([0, y, 500, y + 40]) for y in (0, 60, 120)]
        self.assertAlmostEqual(crop_scale((600, 200), [0, 0, 600, 200], lines, 56), 1.4)
        tall = [line([0, y, 500, y + 160]) for y in (0, 200)]
        self.assertEqual(crop_scale((600, 400), [0, 0, 600, 400], tall, 56), .5)

    def test_line_height_without_lines_falls_back(self):
        self.assertEqual(crop_scale((700, 300), [0, 0, 700, 300], [], 56), 2)


class SelectiveVerificationTests(unittest.TestCase):
    request = {'task': 'text', 'role': 'body', 'source_bbox': [0, 0, 400, 100]}
    lines = [line([10, 10, 390, 40], 'Virtual memory maps pages'), line([10, 50, 390, 90], 'to physical frames')]

    def test_policies(self):
        focus = {'task': 'focus', 'role': 'focus'}
        self.assertTrue(needs_verification(self.request, 'x', self.lines, 'all'))
        self.assertTrue(needs_verification(focus, 'x', self.lines, 'all'))
        self.assertFalse(needs_verification(self.request, 'x', self.lines, 'none'))
        self.assertTrue(needs_verification(self.request, 'Virtual memory maps pages\nto physical frames', self.lines, 'regions'))
        self.assertFalse(needs_verification(focus, 'x', self.lines, 'regions'))
        self.assertFalse(needs_verification(focus, 'x', self.lines, 'selective'))

    def test_agreeing_prose_is_accepted(self):
        draft = 'Virtual memory maps pages\nto physical frames'
        self.assertFalse(needs_verification(self.request, draft, self.lines, 'selective'))

    def test_disagreement_or_math_or_formula_is_verified(self):
        self.assertTrue(needs_verification(self.request, 'Vitual memry mops pgs to phy frams', self.lines, 'selective'))
        draft = 'Virtual memory maps pages $a$ $b$ to physical frames'
        self.assertTrue(needs_verification(self.request, draft, self.lines, 'selective'))
        for other in ({**self.request, 'task': 'formula'}, {**self.request, 'role': 'column'}):
            self.assertTrue(needs_verification(other, 'Virtual memory maps pages\nto physical frames', self.lines, 'selective'))

    def test_token_budget(self):
        self.assertEqual(token_budget({'task': 'focus'}, True), 768)
        self.assertEqual(token_budget({'task': 'text'}), 3072)
        self.assertEqual(token_budget({'task': 'text', 'draft': 'x' * 100}, True), 1224)
        self.assertEqual(token_budget({'task': 'text', 'draft': 'x' * 5000}, True), 3072)


class VerifierTests(unittest.TestCase):
    def test_vote_keeps_lines_the_draft_supports(self):
        draft = 'a = 1\nsum of x^a y^b'
        first = 'a = 1\nsum of x^n y^n'
        second = 'a = 1\nsum of x^a y^b'
        self.assertEqual(vote_lines(draft, first, second), second)
        self.assertEqual(vote_lines(draft, first, None), first)
        self.assertEqual(vote_lines('zzz', first, second), first)

    def test_model_with_own_shards_and_stale_index_is_ready(self):
        import json
        folder = Path(tempfile.mkdtemp())
        (folder / 'config.json').write_text('{}')
        (folder / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'model-00001-of-00004.safetensors'}}))
        (folder / 'model-00001-of-00002.safetensors').write_bytes(b'0')
        self.assertFalse(model_ready(folder))
        (folder / 'model-00002-of-00002.safetensors').write_bytes(b'0')
        self.assertTrue(model_ready(folder))


class FakeModel:
    loads = 0

    def __init__(self, *args):
        FakeModel.loads += 1

    def generate(self, image, prompt, max_tokens=3072):
        return f'{Path(image).name}|{prompt}|{max_tokens}'

    def clear_cache(self):
        pass


class EmptyTranscriptionTests(unittest.TestCase):
    def test_an_empty_crop_is_an_empty_region_not_a_failure(self):
        request = {'task': 'formula', 'role': 'formula', 'source_bbox': [0, 0, 10, 10]}
        self.assertFalse(needs_verification(request, '  ', [], 'all'))
        self.assertEqual(region_transcription({'id': 'p001_000', 'task': 'formula'}, '', None), ([], False))


@unittest.skipUnless(hasattr(__import__('socket'), 'AF_UNIX'), 'resident server needs Unix sockets')
class ServerTests(unittest.TestCase):
    def test_server_keeps_one_model_for_many_requests(self):
        folder = tempfile.mkdtemp(prefix='s2n')
        address = os.path.join(folder, 'vlm.sock')
        FakeModel.loads = 0
        with mock.patch('recognition.vlm_backends.create_backend', FakeModel), \
             mock.patch.dict(os.environ, {}, clear=False):
            threading.Thread(target=vlm_server.serve, args=(address,), daemon=True).start()
            for _ in range(100):
                if vlm_server.available(address):
                    break
                time.sleep(.02)
            self.assertTrue(vlm_server.available(address))
            remote = vlm_server.RemoteBackend(address, '/models/glm')
            self.assertEqual(remote.generate('/tmp/a.png', 'Text Recognition:', 99), 'a.png|Text Recognition:|99')
            self.assertEqual(remote.generate('/tmp/b.png', 'Formula Recognition:'), 'b.png|Formula Recognition:|3072')
        self.assertEqual(FakeModel.loads, 1)

    def test_unavailable_without_socket(self):
        self.assertFalse(vlm_server.available('/nonexistent/vlm.sock'))


if __name__ == '__main__':
    unittest.main()
