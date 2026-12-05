#!/usr/bin/env python3
"""Download public local-inference weights; no input images or API credentials are uploaded."""
import argparse
from pathlib import Path
import tarfile
import urllib.request
from runtime_support import MODEL_REPOS,apple_silicon,configure_environment

MODELS = {"layout": "PP-DocLayoutV3", "recognizer": "PP-OCRv5_server_rec", "baseline": "PP-DocLayout_plus-L",
          "detector":"PP-OCRv5_server_det",
          "formula": "PP-FormulaNet_plus-M", "formula-fallback": "PP-FormulaNet-S"}
VLM_MODELS={"document-vlm":"primary","vlm-verifier":"verifier"}

def main():
    configure_environment()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["default",*MODELS,*VLM_MODELS],default="default")
    parser.add_argument('--profile',choices=['ocr','classic','vlm'],default='classic')
    parser.add_argument('--backend',choices=['auto','mlx','transformers'],default='auto')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent/"models"
    root.mkdir(exist_ok=True)
    backend=args.backend if args.backend!='auto' else ('mlx' if apple_silicon() else 'transformers')
    def download_vlm(key):
        from huggingface_hub import snapshot_download
        repo=MODEL_REPOS[backend][VLM_MODELS[key]]
        snapshot_download(repo,local_dir=root/repo.split('/')[-1],token=False,max_workers=2,
                          allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.md','*.model','*.tiktoken'])
    if args.model in VLM_MODELS:
        download_vlm(args.model)
        return
    keys=(list(MODELS) if args.profile=='classic' else ['layout','recognizer','baseline','detector']) if args.model=='default' else [args.model]
    for key in keys:
        name=MODELS[key]
        target=root/(name+"_infer")
        if (target/"inference.pdiparams").is_file() and (target/"inference.yml").is_file():
            print("Already present:",name);continue
        url="https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/"+name+"_infer.tar"
        archive=root/(name+".tar.part")
        print("Downloading",name,flush=True)
        urllib.request.urlretrieve(url,archive)
        with tarfile.open(archive) as tar:
            members=tar.getmembers()
            for member in members:
                destination=(root/member.name).resolve()
                if not destination.is_relative_to(root.resolve()) or member.issym() or member.islnk():
                    raise ValueError("Unsafe model archive")
            tar.extractall(root,members=members)
        archive.unlink()
        print("Saved:",target)
    if args.model=='default' and args.profile=='vlm':
        download_vlm('document-vlm');download_vlm('vlm-verifier')

if __name__=="__main__":
    main()
