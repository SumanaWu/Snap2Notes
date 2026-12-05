"""Platform-independent runtime discovery and model format selection."""
from __future__ import annotations
import json
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

MODEL_REPOS={
    'mlx':{'primary':'mlx-community/GLM-OCR-4bit','verifier':'mlx-community/Qwen3-VL-4B-Instruct-4bit'},
    'transformers':{'primary':'zai-org/GLM-OCR','verifier':'Qwen/Qwen3-VL-4B-Instruct'},
}


def configure_environment():
    for name,value in {'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1',
                       'HF_HUB_DISABLE_TELEMETRY':'1','PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK':'True'}.items():
        os.environ.setdefault(name,value)
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='replace')


def apple_silicon(system=None,machine=None):
    return (system or platform.system())=='Darwin' and (machine or platform.machine()).lower() in {'arm64','aarch64'}


def python_candidates(root,requested=None):
    if requested:return [str(requested)]
    root=Path(root);paths=[sys.executable]
    for base in [root,root.parent.parent]:
        paths[0:0]=[str(base/'.venv-vlm/Scripts/python.exe'),str(base/'.venv-vlm/bin/python')]
    return list(dict.fromkeys(paths))


def find_runtime(root,backend,requested=None):
    if backend=='mlx' and not apple_silicon():return None
    modules=['mlx_vlm'] if backend=='mlx' else ['torch','transformers','accelerate']
    code='import importlib.util;raise SystemExit(not all(importlib.util.find_spec(n) is not None for n in '+repr(modules)+'))'
    for candidate in python_candidates(root,requested):
        if not Path(candidate).is_file():continue
        try:
            result=subprocess.run([candidate,'-c',code],capture_output=True,timeout=30)
        except (OSError,subprocess.TimeoutExpired):continue
        if result.returncode==0:return candidate
    return None


def model_format(path):
    config=Path(path)/'config.json'
    if not config.is_file():return None
    value=json.loads(config.read_text(encoding='utf-8'))
    quant=value.get('quantization',{})
    return 'mlx' if isinstance(quant,dict) and 'bits' in quant and 'group_size' in quant else 'transformers'


def model_ready(path):
    path=Path(path)
    if not (path/'config.json').is_file():return False
    # Converted MLX repositories may retain an upstream sharded index alongside
    # their complete single-file weights. Both loaders prefer a single file.
    if (path/'model.safetensors').is_file() or (path/'pytorch_model.bin').is_file():return True
    index=path/'model.safetensors.index.json'
    if index.is_file():
        value=json.loads(index.read_text(encoding='utf-8'))
        shards=set(value.get('weight_map',{}).values())
        return bool(shards) and all((path/name).is_file() for name in shards)
    return False


def model_fingerprint(path):
    path=Path(path);digest=hashlib.sha256((path/'config.json').read_bytes())
    for file in sorted([*path.glob('*.safetensors'),*path.glob('*.bin')]):
        stat=file.stat();digest.update(f'{file.name}:{stat.st_size}:{stat.st_mtime_ns}'.encode('utf-8'))
    return digest.hexdigest()


def resolve_vlm(root,backend='auto',python=None,model=None,verifier=None,device='auto',quantization='none'):
    root=Path(root)
    if backend=='auto':
        if model and model_format(model):choices=[model_format(model)]
        else:choices=['mlx','transformers'] if apple_silicon() and device not in {'cpu','cuda'} else ['transformers']
    else:choices=[backend]
    attempts=[]
    for selected in choices:
        runtime=find_runtime(root,selected,python)
        primary=Path(model) if model else root/'models'/MODEL_REPOS[selected]['primary'].split('/')[-1]
        secondary=Path(verifier) if verifier else root/'models'/MODEL_REPOS[selected]['verifier'].split('/')[-1]
        reason=None
        if selected=='mlx' and device not in {'auto','mps'}:reason='MLX requires Apple Metal; choose transformers for CPU/CUDA.'
        elif not runtime:reason='Python environment for '+selected+' is unavailable.'
        elif model_format(primary) not in (None,selected):reason='Model format does not match '+selected+'; MLX and PyTorch weights are not interchangeable.'
        elif not model_ready(primary):reason='Primary model is incomplete: '+str(primary)
        elif model_ready(secondary) and model_format(secondary)!=selected:reason='Verifier model format does not match '+selected
        if reason:attempts.append(reason);continue
        return {'backend':selected,'python':runtime,'model':primary.resolve(),
                'verifier':secondary.resolve() if model_ready(secondary) else None,'device':device,'quantization':quantization}
    raise RuntimeError('Local VLM is not ready. '+' '.join(attempts)+
        ' Install the matching requirements-vlm-*.txt and run download_model.py --model document-vlm --backend '+choices[0]+'.')


def executable(command):
    found=shutil.which(str(command))
    if found:return found
    path=Path(command).expanduser()
    if path.is_file():return str(path.absolute())
    raise RuntimeError('Executable not found: '+str(command)+'. Install it and add it to PATH, or specify its full path.')
