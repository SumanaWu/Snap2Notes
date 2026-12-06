import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime.runtime_support as runtime
from bootstrap import env_python
from export.font_support import latex_font_setup, font_command
from ocr.ocr_backends import normalize_paddle_result, merge_paddle_views, TesseractOCRBackend, VisionOCRBackend, select_ocr_engine
from recognition.vlm_backends import TransformersBackend, torch_device


class PortableOCRTests(unittest.TestCase):
    def test_attached_whitespace_keeps_subscript_and_operator_words(self):
        tokens=['X','_','1',' ≥(','1','+','r',')']
        line=normalize_paddle_result({'rec_texts':['X_1 ≥(1+r)'],'rec_scores':[.9],
            'rec_boxes':[[0,0,80,10]],'text_word':[tokens],
            'text_word_boxes':[[[i*10,0,(i+1)*10,10] for i in range(len(tokens))]]})[0]
        self.assertEqual([w['text'] for w in line['words']],['X_1','≥(1+r)'])

    def test_color_view_recovers_glare_line_without_duplicates(self):
        line=lambda text,box,score:{'text':text,'bbox':box,'confidence':score,'words':[{'text':text,'bbox':box}]}
        enhanced=[line('Noisy',[10,10,80,30],.7),line('Large block',[10,40,90,80],.9)]
        color=[line('Clear',[11,10,81,30],.95),line('fragment',[20,50,50,60],.9),line('Missing',[10,100,80,120],.9)]
        result=merge_paddle_views(enhanced,color)
        self.assertEqual([v['text'] for v in result],['Clear','Large block','Missing'])
        self.assertEqual(result[0]['words'][0]['bbox'],[11,10,81,30])

    def test_paddle_punctuation_keeps_math_word_and_source_coordinates(self):
        value={'res':{'rec_texts':['rate R*(T) 中文'], 'rec_scores':[.91], 'rec_boxes':[[0,1,100,20]],
            'text_word':[['rate',' ','R','*','(','T',')',' ','中文']],
            'text_word_boxes':[[[0,1,20,20],[20,1,22,20],[22,1,32,20],[32,3,35,12],
                                [35,1,38,20],[38,1,44,20],[44,1,48,20],[48,1,50,20],[50,1,100,20]]]}}
        line=normalize_paddle_result(value)[0]
        self.assertEqual([w['text'] for w in line['words']],['rate','R*(T)','中文'])
        self.assertEqual(line['words'][1]['bbox'],[22,1,48,20])
        self.assertEqual(line['confidence'],.91)

    def test_polygon_only_ocr_retains_no_fabricated_word_boxes(self):
        line=normalize_paddle_result({'rec_texts':['中文'], 'rec_scores':[.9],
            'rec_polys':[[[3,2],[20,1],[22,11],[2,12]]]})[0]
        self.assertEqual(line['bbox'],[2,1,22,12]);self.assertEqual(line['words'],[])

    def test_bad_word_alignment_fails_instead_of_using_wrong_coordinates(self):
        with self.assertRaises(ValueError):normalize_paddle_result({'rec_texts':['x'], 'rec_scores':[1],
            'rec_boxes':[[0,0,10,10]], 'text_word':[['x']], 'text_word_boxes':[[]]})

    def test_tesseract_decodes_unicode_and_groups_actual_words(self):
        header='level\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\theight\tconf\ttext\n'
        tsv=header+'5\t1\t1\t1\t10\t20\t20\t10\t90\t中文\n5\t1\t1\t1\t35\t20\t20\t10\t80\tNotes\n'
        with patch('ocr.ocr_backends.shutil.which',return_value='tesseract'),patch('ocr.ocr_backends.subprocess.run',return_value=subprocess.CompletedProcess([],0,tsv,'')) as run:
            line=TesseractOCRBackend().recognize(Path('中文 照片.png'))[0]
        self.assertEqual(line['text'],'中文 Notes');self.assertEqual(line['bbox'],[10,20,55,30])
        self.assertEqual(line['words'][1]['bbox'],[35,20,55,30])
        self.assertEqual(run.call_args.kwargs['encoding'],'utf-8')

    def test_windows_rejects_apple_vision(self):
        with patch('ocr.ocr_backends.sys.platform','win32'),self.assertRaisesRegex(RuntimeError,'paddle'):
            VisionOCRBackend()

    def test_windows_auto_prefers_local_paddle(self):
        with tempfile.TemporaryDirectory() as directory,patch('ocr.ocr_backends.sys.platform','win32'):
            self.assertEqual(select_ocr_engine('auto',Path(directory)), 'paddle')


class PortableRuntimeTests(unittest.TestCase):
    def model(self,root,name='model',mlx=False):
        path=root/name;path.mkdir();(path/'config.json').write_text(json.dumps({'quantization':{'bits':4,'group_size':64}} if mlx else {}),encoding='utf-8')
        (path/'model.safetensors').write_bytes(b'fixture');return path

    def test_converted_single_file_overrides_stale_upstream_index(self):
        with tempfile.TemporaryDirectory() as directory:
            path=self.model(Path(directory),mlx=True)
            (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'missing-upstream-shard.safetensors'}}),encoding='utf-8')
            self.assertTrue(runtime.model_ready(path))

    def test_partial_sharded_download_is_not_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            path=self.model(Path(directory));(path/'model.safetensors').unlink()
            (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'one.safetensors','y':'two.safetensors'}}),encoding='utf-8')
            (path/'one.safetensors').touch();self.assertFalse(runtime.model_ready(path))
            (path/'two.safetensors').touch();self.assertTrue(runtime.model_ready(path))

    def test_windows_selects_transformers_and_discovers_verifier(self):
        with tempfile.TemporaryDirectory() as directory,patch('runtime.runtime_support.apple_silicon',return_value=False),patch('runtime.runtime_support.find_runtime',return_value=sys.executable) as find:
            root=Path(directory);(root/'models').mkdir()
            self.model(root/'models','GLM-OCR');second=self.model(root/'models','Qwen3-VL-4B-Instruct')
            value=runtime.resolve_vlm(root)
            self.assertEqual(value['backend'],'transformers');self.assertEqual(value['verifier'],second.resolve())
            find.assert_called_once_with(root,'transformers',None)

    def test_pytorch_refuses_mlx_weights(self):
        with tempfile.TemporaryDirectory() as directory,patch('runtime.runtime_support.find_runtime',return_value=sys.executable):
            path=self.model(Path(directory),mlx=True)
            with self.assertRaisesRegex(RuntimeError,'not interchangeable'):runtime.resolve_vlm(directory,'transformers',model=path)

    def test_backend_cache_fingerprint_changes_with_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path=self.model(Path(directory));before=runtime.model_fingerprint(path)
            (path/'model.safetensors').write_bytes(b'changed fixture weights')
            self.assertNotEqual(before,runtime.model_fingerprint(path))

    def test_windows_python_discovery_and_bootstrap_paths(self):
        with patch('bootstrap.sys.platform','win32'):
            self.assertEqual(env_python(Path('root/.venv')),Path('root/.venv/Scripts/python.exe'))
        self.assertTrue(any(p.endswith('Scripts/python.exe') for p in runtime.python_candidates(Path('root'))))

    def test_apple_detection_excludes_intel_mac_and_windows_arm(self):
        self.assertTrue(runtime.apple_silicon('Darwin','arm64'))
        self.assertFalse(runtime.apple_silicon('Darwin','x86_64'))
        self.assertFalse(runtime.apple_silicon('Windows','ARM64'))

    def test_cuda_error_is_actionable_and_auto_cpu_works(self):
        torch=MagicMock();torch.cuda.is_available.return_value=False
        self.assertEqual(torch_device(torch),'cpu')
        with self.assertRaisesRegex(RuntimeError,'CUDA'):torch_device(torch,'cuda')

    def test_transformers_generation_strips_prompt_and_transfers_vision_inputs(self):
        from PIL import Image
        backend=TransformersBackend.__new__(TransformersBackend)
        backend.device='cpu';backend.dtype='float32';backend.torch=MagicMock()
        backend.processor=MagicMock();backend.model=MagicMock()
        batch=MagicMock();batch.to.return_value=batch
        batch.keys.return_value=['input_ids','pixel_values'];batch['input_ids'].shape=[1,9]
        backend.processor.apply_chat_template.return_value=batch
        output=MagicMock();backend.model.generate.return_value=output
        backend.processor.batch_decode.return_value=['native LaTeX']
        with tempfile.TemporaryDirectory() as directory:
            image=Path(directory)/'图片.png';Image.new('RGB',(10,10)).save(image)
            self.assertEqual(backend.generate(image,'Read this',30),'native LaTeX')
        batch.to.assert_called_once_with('cpu',dtype='float32')
        output.__getitem__.assert_called_once_with((slice(None),slice(9,None)))
        self.assertEqual(backend.model.generate.call_args.kwargs['do_sample'],False)


class PortableFontTests(unittest.TestCase):
    def test_default_tex_uses_distribution_fonts_without_os_paths(self):
        with patch.dict(os.environ,{},clear=True):value=latex_font_setup()
        self.assertIn('FandolSong-Regular.otf',value);self.assertIn('texgyretermes-regular.otf',value)
        for forbidden in ['/System/','/Library/','C:/Windows','Times New Roman']:self.assertNotIn(forbidden,value)

    def test_unicode_font_file_and_spaces_use_portable_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'中文 font.ttf';path.touch()
            value=font_command('setmainfont',str(path))
            self.assertIn(path.parent.resolve().as_posix()+'/',value);self.assertIn('{中文 font.ttf}',value)

    def test_font_override_rejects_tex_commands(self):
        with self.assertRaises(ValueError):font_command('setmainfont',r'font}\input{bad')


if __name__=='__main__':unittest.main()
