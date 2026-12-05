#!/usr/bin/env python3
"""Read-only dependency and local-model diagnostics for Windows, Linux and macOS."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
from runtime_support import resolve_vlm,configure_environment
from tex_support import check_tex_environment

ROOT=Path(__file__).resolve().parent


def inspect(require_vlm=False,backend='auto',python=None):
    report={'platform':platform.system(),'architecture':platform.machine(),'python':platform.python_version(),'checks':{}}
    checks=report['checks']
    for module in ['numpy','PIL','cv2','paddle','paddleocr']:checks['module:'+module]=importlib.util.find_spec(module) is not None
    models=['PP-DocLayoutV3','PP-DocLayout_plus-L','PP-OCRv5_server_det','PP-OCRv5_server_rec']
    if not require_vlm:models+=['PP-FormulaNet_plus-M','PP-FormulaNet-S']
    for name in models:
        checks['model:'+name]=(ROOT/'models'/(name+'_infer')/'inference.pdiparams').is_file()
    try:report['tex_engine']=check_tex_environment();checks['tex_environment']=True
    except RuntimeError as error:report['tex_error']=str(error);checks['tex_environment']=False
    try:
        runtime=resolve_vlm(ROOT,backend,python)
        report['vlm']={k:str(v) if isinstance(v,Path) else v for k,v in runtime.items()};checks['vlm']=True
    except RuntimeError as error:report['vlm']={'error':str(error)};checks['vlm']=False
    report['ready']=all(value for name,value in checks.items() if name!='vlm' or require_vlm)
    return report


def main():
    configure_environment();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-vlm',action='store_true');p.add_argument('--vlm-backend',choices=['auto','mlx','transformers'],default='auto');p.add_argument('--vlm-python')
    args=p.parse_args();report=inspect(args.require_vlm,args.vlm_backend,args.vlm_python)
    print(json.dumps(report,ensure_ascii=False,indent=2));raise SystemExit(0 if report['ready'] else 1)


if __name__=='__main__':main()
