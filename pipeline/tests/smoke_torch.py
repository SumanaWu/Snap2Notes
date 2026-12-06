"""Offline real PyTorch image inference using tiny random GLM/Qwen fixtures.

This verifies processor/loading/generation on each OS, not recognition accuracy.
No pretrained weights, photos, or network connections are required.
"""
import os
from pathlib import Path
import sys
import tempfile

os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (PreTrainedTokenizerFast, Qwen3VLConfig, Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor, Qwen2VLImageProcessor, Qwen3VLVideoProcessor,
    GlmOcrConfig, GlmOcrForConditionalGeneration, Glm46VProcessor, Glm46VImageProcessor, Glm46VVideoProcessor)
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig,Qwen3VLVisionConfig
from transformers.models.glm_ocr.configuration_glm_ocr import GlmOcrTextConfig,GlmOcrVisionConfig
from PIL import Image
from recognition.vlm_backends import TransformersBackend


def fixture(path,family):
    special=['<|image_pad|>','<|vision_start|>','<|vision_end|>','<|video_pad|>'] if family=='qwen' else ['<|image|>','<|begin_of_image|>','<|end_of_image|>','<|video|>']
    vocab={'[PAD]':0,'[EOS]':1,**{token:i+2 for i,token in enumerate(special)},'[UNK]':6}
    vocab.update({'token'+str(i):i for i in range(7,64)})
    tokenizer=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]',additional_special_tokens=special)
    template="{% for message in messages %}{% for content in message['content'] %}{% if content['type']=='image' %}"+special[1]+special[0]+special[2]+"{% elif content['type']=='text' %}{{ content['text'] }}{% endif %}{% endfor %}{% endfor %}"
    rope={'rope_type':'default','rope_theta':10000,'mrope_section':[1,1,2]}
    if family=='qwen':
        processor=Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(patch_size=2,temporal_patch_size=1,merge_size=2,min_pixels=16,max_pixels=64),
            tokenizer=tok,video_processor=Qwen3VLVideoProcessor(patch_size=2,temporal_patch_size=1,merge_size=2,size={'shortest_edge':16,'longest_edge':64}),chat_template=template)
        text=Qwen3VLTextConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,rope_parameters=rope)
        vision=Qwen3VLVisionConfig(depth=1,hidden_size=32,intermediate_size=64,num_heads=4,patch_size=2,spatial_merge_size=2,temporal_patch_size=1,out_hidden_size=32,num_position_embeddings=16,deepstack_visual_indexes=[])
        config=Qwen3VLConfig(text_config=text,vision_config=vision,image_token_id=2,video_token_id=5,vision_start_token_id=3,vision_end_token_id=4,eos_token_id=1,pad_token_id=0)
        model_class=Qwen3VLForConditionalGeneration
    else:
        processor=Glm46VProcessor(image_processor=Glm46VImageProcessor(patch_size=2,temporal_patch_size=1,merge_size=2,size={'shortest_edge':16,'longest_edge':64}),
            tokenizer=tok,video_processor=Glm46VVideoProcessor(patch_size=2,temporal_patch_size=1,merge_size=2,size={'shortest_edge':16,'longest_edge':64}),chat_template=template)
        text=GlmOcrTextConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,rope_parameters=rope)
        vision=GlmOcrVisionConfig(depth=1,hidden_size=32,intermediate_size=64,num_heads=4,patch_size=2,spatial_merge_size=2,temporal_patch_size=1,out_hidden_size=32,image_size=8)
        config=GlmOcrConfig(text_config=text,vision_config=vision,image_token_id=2,video_token_id=5,image_start_token_id=3,image_end_token_id=4,eos_token_id=1,pad_token_id=0)
        model_class=GlmOcrForConditionalGeneration
    processor.save_pretrained(path)
    torch.manual_seed(42);model=model_class(config);model.save_pretrained(path)


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='notes 测试 ') as directory:
        for family in ['qwen','glm']:
            path=Path(directory)/family;path.mkdir();fixture(path,family)
            image=path/'image.png';Image.new('RGB',(8,8),'white').save(image)
            backend=TransformersBackend(path,device='cpu')
            result=backend.generate(image,'token7 token8',max_tokens=3)
            assert result.strip(),family+' did not generate content'
            print(f'{family}: CPU image+text generation passed: {result!r}',flush=True)
            del backend


if __name__=='__main__':main()
