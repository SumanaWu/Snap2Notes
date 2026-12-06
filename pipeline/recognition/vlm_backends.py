"""Lazy local VLM implementations for MLX/Metal and PyTorch CPU/CUDA/MPS."""
from __future__ import annotations
import json
from pathlib import Path
from PIL import Image
from runtime.runtime_support import apple_silicon,model_format


class MLXBackend:
    def __init__(self,path,device='auto',quantization='none'):
        if not apple_silicon():raise RuntimeError('MLX requires Apple Silicon. Select --vlm-backend transformers.')
        if model_format(path)!='mlx':raise RuntimeError('MLX needs converted MLX weights, not PyTorch weights.')
        if device not in {'auto','mps'}:raise ValueError('MLX uses Metal; select transformers for CPU or CUDA.')
        from mlx_vlm import load
        self.model,self.processor=load(str(path))
    def generate(self,image,prompt,max_tokens=3072):
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        formatted=apply_chat_template(self.processor,self.model.config,prompt,num_images=1)
        return generate(self.model,self.processor,formatted,image=[str(image)],max_tokens=max_tokens,temperature=0.0,verbose=False).text
    def clear_cache(self):
        import mlx.core as mx
        mx.clear_cache()


def torch_device(torch,requested='auto'):
    if requested=='auto':return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable. Install CUDA-enabled PyTorch or use --vlm-device cpu.')
    if requested=='mps' and not (hasattr(torch.backends,'mps') and torch.backends.mps.is_available()):raise RuntimeError('MPS requested but unavailable.')
    return requested


class TransformersBackend:
    def __init__(self,path,device='auto',quantization='none'):
        if model_format(path)=='mlx':raise RuntimeError('MLX 4-bit weights cannot load in PyTorch. Download --backend transformers weights.')
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText
        self.torch=torch;self.device=torch_device(torch,device)
        self.dtype=torch.float32 if self.device=='cpu' else (torch.bfloat16 if self.device=='cuda' and torch.cuda.is_bf16_supported() else torch.float16)
        options={'local_files_only':True,'trust_remote_code':False,'dtype':self.dtype,
                 'device_map':{'':self.device},'attn_implementation':'sdpa'}
        if quantization=='4bit':
            if self.device!='cuda':raise ValueError('4-bit PyTorch inference requires CUDA in this project; use --vlm-quantization none for CPU/MPS.')
            try:
                import bitsandbytes  # noqa: F401
            except ImportError as error:raise RuntimeError('Install requirements-vlm-cuda.txt for 4-bit inference.') from error
            from transformers import BitsAndBytesConfig
            options['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=self.dtype)
        self.processor=AutoProcessor.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForImageTextToText.from_pretrained(str(path),**options).eval()
    def generate(self,image,prompt,max_tokens=3072):
        with Image.open(image) as source:picture=source.convert('RGB')
        messages=[{'role':'user','content':[{'type':'image','image':picture},{'type':'text','text':prompt}]}]
        inputs=self.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
        inputs=inputs.to(self.device,dtype=self.dtype)
        prompt_length=inputs['input_ids'].shape[-1]
        with self.torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,use_cache=True)
        return self.processor.batch_decode(output[:,prompt_length:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
    def clear_cache(self):
        if self.device=='cuda':self.torch.cuda.empty_cache()


def create_backend(name,path,device='auto',quantization='none'):
    if name=='mlx':return MLXBackend(path,device,quantization)
    if name=='transformers':return TransformersBackend(path,device,quantization)
    raise ValueError('Unknown VLM backend: '+name)
