"""Locate a TeX installation without requiring shell PATH configuration."""
from __future__ import annotations
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).absolute().parents[1]
REQUIRED_FILES={
    'geometry.sty':'geometry','fontspec.sty':'fontspec','xeCJK.sty':'xecjk',
    'amsmath.sty':'amsmath','amssymb.sty':'amsfonts','graphicx.sty':'graphics',
    'booktabs.sty':'booktabs','array.sty':'tools','adjustbox.sty':'adjustbox','enumitem.sty':'enumitem',
    'tabularx.sty':'tools','xcolor.sty':'xcolor',
}


def tex_bin_directories(root=ROOT):
    # Project-local TinyTeX takes precedence over common installations when PATH
    # has no usable TeX executable. No system symlinks or shell files are changed.
    bases=[Path(root)/'.tools/TinyTeX',Path.home()/'Library/TinyTeX',Path.home()/'.TinyTeX',
           Path(os.environ.get('APPDATA',str(Path.home())))/'TinyTeX']
    for base in bases:
        yield from sorted((base/'bin').glob('*'),reverse=True)
    yield Path('/Library/TeX/texbin')
    for base in [Path('/usr/local/texlive'),Path(os.environ.get('SystemDrive','C:')+'/texlive')]:
        yield from sorted(base.glob('20*/bin/*'),reverse=True)
    for base in [Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'Programs',Path(os.environ.get('ProgramFiles','C:/Program Files'))]:
        yield base/'MiKTeX/miktex/bin/x64'
        yield base/'MiKTeX 2.9/miktex/bin/x64'


def find_tex_executable(command=None,root=ROOT):
    command=str(command or os.environ.get('NOTES_TEX_ENGINE') or 'xelatex')
    found=shutil.which(command)
    if found:return found
    path=Path(command).expanduser()
    if path.is_file() and (sys.platform=='win32' or os.access(path,os.X_OK)):
        # Preserve the xelatex symlink name: xetex selects its format by argv[0].
        return str(path.absolute())
    if command.lower() in {'xelatex','xelatex.exe'}:
        name='xelatex.exe' if sys.platform=='win32' else 'xelatex'
        for directory in tex_bin_directories(root):
            candidate=directory/name
            if candidate.is_file() and (sys.platform=='win32' or os.access(candidate,os.X_OK)):
                return str(candidate.absolute())
    raise RuntimeError('XeLaTeX not found: '+command+'. Install TeX Live/TinyTeX/MiKTeX, '
                       'or specify --tex-engine /full/path/to/xelatex. '
                       'Existing OCR and model caches are retained.')


def check_tex_environment(command=None):
    engine=find_tex_executable(command)
    try:
        result=subprocess.run([engine,'--version'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=20)
    except (OSError,subprocess.TimeoutExpired) as error:
        raise RuntimeError('XeLaTeX cannot start: '+engine+'. '+str(error)) from error
    if result.returncode:raise RuntimeError('XeLaTeX cannot start: '+engine+'. '+result.stderr.strip())
    kpse=Path(engine).parent/('kpsewhich.exe' if sys.platform=='win32' else 'kpsewhich')
    finder=str(kpse) if kpse.is_file() else shutil.which('kpsewhich')
    if finder:
        files=dict(REQUIRED_FILES)
        if not os.environ.get('NOTES_CJK_FONT'):
            files.update({'FandolSong-Regular.otf':'fandol','FandolSong-Bold.otf':'fandol'})
        if not os.environ.get('NOTES_TEXT_FONT'):files['texgyretermes-regular.otf']='tex-gyre'
        missing=[]
        for name,package in files.items():
            result=subprocess.run([finder,name],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=20)
            if result.returncode or not result.stdout.strip():missing.append(package)
        if missing:raise RuntimeError('TeX packages/fonts missing. Install with tlmgr install '+
                                      ' '.join(dict.fromkeys(missing))+'. XeLaTeX: '+engine)
    return engine
