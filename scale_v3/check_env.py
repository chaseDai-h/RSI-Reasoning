"""Read-only GPU, tokenizer and data check before the full pilot."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import sys
from core import example,rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path)
    p.add_argument('--data',type=Path)
    c=p.parse_args()
    print('Python:',sys.version.split()[0],'CUDA_VISIBLE_DEVICES:',os.environ.get('CUDA_VISIBLE_DEVICES','unset'))
    for k in ['torch','transformers','tokenizers','numpy','safetensors']:
        try:
            print(k,importlib.metadata.version(k))
        except importlib.metadata.PackageNotFoundError:
            print(k,'missing')
    errors=[]
    if c.data:
        try:
            dataset=[example(x['question'],x['answer']) for x in rows(c.data/'train.jsonl')]
            n=len({x['id'] for x in dataset})
            print('train unique:',n)
            if n<1000:
                errors.append('Default pilot requires 1,000 distinct train questions.')
        except Exception as e:
            errors.append('Data: '+str(e))
    try:
        import torch
        if torch.cuda.is_available():
            print('CUDA build',torch.version.cuda,'device count',torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                print(i,torch.cuda.get_device_name(i),'free/total GiB:',[round(x/2**30,1) for x in torch.cuda.mem_get_info(i)])
            if not torch.cuda.is_bf16_supported():
                errors.append('GPU does not support BF16')
            x=torch.ones(16,16,dtype=torch.bfloat16,device='cuda:0')
            print('BF16 matrix smoke:',(x@x)[0,0].item())
        else:
            errors.append('No CUDA device visible. CPU toy only.')
        from backend import Qwen3ForCausalLM
        if c.model:
            from transformers import AutoConfig,AutoTokenizer
            config=AutoConfig.from_pretrained(c.model,local_files_only=True)
            assert config.model_type in ('qwen3','qwen2'),'expected Qwen3 or Qwen2 dense model'
            tok=AutoTokenizer.from_pretrained(c.model,local_files_only=True)
            text=tok.apply_chat_template([dict(role='user',content='1+2?')],tokenize=False,
                                         add_generation_prompt=True,enable_thinking=False)
            print('Model',config.model_type,'layers',config.num_hidden_layers,'prompt chars',len(text))
            assert tok.eos_token_id is not None
            if not list(c.model.glob('*.safetensors')) and not list(c.model.glob('*.bin')):
                errors.append('No weight files found')
    except Exception as e:
        errors.append(str(e))
    if errors:
        sys.exit('\n'.join(errors))
    print('Environment OK. Only supplied data/model paths were checked.')
if __name__=='__main__':
    main()
