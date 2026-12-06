import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from export import tex_support
from export.latex_content import compile_content


class TeXEnvironmentTests(unittest.TestCase):
    def executable(self,path):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('fixture',encoding='utf-8');path.chmod(0o755);return path

    def test_project_installation_works_without_shell_path(self):
        with tempfile.TemporaryDirectory() as directory,patch('export.tex_support.shutil.which',return_value=None),patch.dict(os.environ,{'NOTES_TEX_ENGINE':''}):
            root=Path(directory);expected=self.executable(root/'.tools/TinyTeX/bin/universal-darwin/xelatex')
            with patch('export.tex_support.sys.platform','darwin'):
                self.assertEqual(tex_support.find_tex_executable(root=root),str(expected.absolute()))

    def test_explicit_engine_mistake_does_not_silently_use_other_installation(self):
        with patch('export.tex_support.shutil.which',return_value=None),self.assertRaisesRegex(RuntimeError,'--tex-engine'):
            tex_support.find_tex_executable('/nonexistent/custom/xelatex')

    def test_tex_format_symlink_name_is_preserved(self):
        if sys.platform=='win32':self.skipTest('Windows symlink creation may need privilege')
        with tempfile.TemporaryDirectory() as directory,patch('export.tex_support.shutil.which',return_value=None):
            engine=self.executable(Path(directory)/'xetex');link=engine.with_name('xelatex');link.symlink_to(engine.name)
            self.assertEqual(Path(tex_support.find_tex_executable(str(link))).name,'xelatex')

    def test_windows_project_executable_layout(self):
        with tempfile.TemporaryDirectory() as directory,patch('export.tex_support.sys.platform','win32'),patch('export.tex_support.shutil.which',return_value=None),patch.dict(os.environ,{'NOTES_TEX_ENGINE':''}):
            root=Path(directory);expected=self.executable(root/'.tools/TinyTeX/bin/windows/xelatex.exe')
            self.assertEqual(tex_support.find_tex_executable(root=root),str(expected.absolute()))

    def test_missing_tex_package_is_reported_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=self.executable(Path(directory)/'xelatex');self.executable(Path(directory)/'kpsewhich')
            def run(args,**kwargs):
                missing=args[-1]=='xeCJK.sty'
                return subprocess.CompletedProcess(args,int(missing),'ok' if not missing else '','')
            with patch('export.tex_support.find_tex_executable',return_value=str(engine)),patch('export.tex_support.subprocess.run',side_effect=run),self.assertRaisesRegex(RuntimeError,'tlmgr install xecjk'):
                tex_support.check_tex_environment()

    def test_missing_compiler_still_preserves_expensive_transcription(self):
        content={'pages':[{'items':[{'kind':'math','latex':r'\frac{1}{2}'}]}]}
        with tempfile.TemporaryDirectory() as directory,patch('export.tex_support.check_tex_environment',side_effect=RuntimeError('missing compiler')):
            with self.assertRaisesRegex(RuntimeError,'missing compiler'):compile_content(content,Path(directory))
            self.assertEqual(json.loads((Path(directory)/'content.json').read_text(encoding='utf-8')),content)
            self.assertIn(r'\frac{1}{2}',(Path(directory)/'content.tex').read_text(encoding='utf-8'))

    def test_cli_rejects_missing_compiler_before_loading_models(self):
        result=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'pipeline.py'),
            '--tex-engine','/nonexistent/custom/xelatex','--input','nonexistent.png'],
            capture_output=True,text=True,encoding='utf-8',timeout=30)
        self.assertEqual(result.returncode,2)
        self.assertIn('XeLaTeX not found',result.stderr);self.assertNotIn('Creating model',result.stdout)
        self.assertNotIn('Traceback',result.stderr)


if __name__=='__main__':unittest.main()
