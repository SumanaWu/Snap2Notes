#!/usr/bin/env python3
"""Create isolated environments and download the local OCR and VLM models."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import venv
from runtime.runtime_support import apple_silicon,configure_environment

ROOT=Path(__file__).resolve().parent


def env_python(directory):
    return directory/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')


def main():
    configure_environment();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['vlm'],help=argparse.SUPPRESS)
    p.add_argument('--backend',choices=['auto','mlx','transformers'],default='auto')
    p.add_argument('--skip-download',action='store_true')
    p.add_argument('--torch-index-url',help='Optional official PyTorch wheel index for your CUDA version')
    args=p.parse_args()
    if not (3,10)<=sys.version_info[:2]<(3,14):p.error('Use 64-bit Python 3.10–3.13 for the pinned Paddle environment.')
    backend=args.backend if args.backend!='auto' else ('mlx' if apple_silicon() else 'transformers')
    if backend=='mlx' and not apple_silicon():p.error('MLX is only for Apple Silicon; select transformers on Windows/Linux.')
    def run(command):subprocess.run([str(v) for v in command],cwd=ROOT,check=True)
    def environment(name):
        target=ROOT/name
        if not env_python(target).exists():venv.EnvBuilder(with_pip=True).create(target)
        return env_python(target)
    python=environment('.venv');run([python,'-m','pip','install','-r',ROOT/'requirements.txt'])
    if not args.skip_download:run([python,ROOT/'download_model.py'])
    worker=environment('.venv-vlm')
    if args.torch_index_url:run([worker,'-m','pip','install','torch','--index-url',args.torch_index_url])
    requirements='requirements-vlm.txt' if backend=='mlx' else 'requirements-vlm-transformers.txt'
    uv=shutil.which('uv')
    if uv and not args.torch_index_url:
        run([uv,'pip','install','--python',worker,'-r',ROOT/requirements])
    else:
        run([worker,'-m','pip','install','--upgrade','pip'])
        run([worker,'-m','pip','install','-r',ROOT/requirements])
    if not args.skip_download:
        for model in ['document-vlm','vlm-verifier']:run([worker,ROOT/'download_model.py','--model',model,'--backend',backend])
    print('Ready. Run:',python,'pipeline.py --input <image-or-directory> --output <run-directory>')
    print('Check dependencies:',python,'doctor.py')


if __name__=='__main__':main()
