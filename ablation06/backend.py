"""Single-device causal LM with trainable low rank updates to Q and V."""
import hashlib
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

class LoRA(nn.Module):
    def __init__(self,base,r):
        super().__init__()
        self.base=base
        self.lora_a=nn.Parameter(torch.empty(r,base.in_features,device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a,a=math.sqrt(5))
        self.lora_b=nn.Parameter(torch.zeros(base.out_features,r,device=base.weight.device))
        self.scale=2.0  # alpha=2*r

    def forward(self,x):
        y=self.base(x)
        delta=F.linear(F.linear(x.float(),self.lora_a),self.lora_b)
        return y+(delta*self.scale).to(y.dtype)

def state_id(state):
    h=hashlib.sha256()
    for name,x in sorted(state.items()):
        h.update(name.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Engine:
    def __init__(self,c):
        self.c=c
        torch.manual_seed(c.seed)
        self.device='cpu' if c.toy else 'cuda:0'
        if c.toy:
            torch.set_num_threads(1)
            self.model=Qwen3ForCausalLM(Qwen3Config(
                vocab_size=12,hidden_size=48,intermediate_size=96,num_attention_heads=4,
                head_dim=12,num_hidden_layers=2,num_key_value_heads=2,max_position_embeddings=64,
                tie_word_embeddings=False,bos_token_id=8,pad_token_id=9,eos_token_id=10))
            self.pad=9
        else:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError('Need a visible BF16 CUDA GPU. Check CUDA_VISIBLE_DEVICES and PyTorch.')
            self.tok=AutoTokenizer.from_pretrained(c.model,local_files_only=True)
            self.pad=self.tok.pad_token_id
            if self.pad is None:
                self.pad=self.tok.eos_token_id
            self.model=AutoModelForCausalLM.from_pretrained(
                c.model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
            if self.model.config.model_type not in ('qwen3','qwen2'):
                raise ValueError('Expected dense Qwen3 or Qwen2 architecture.')
        self.model.to(self.device).requires_grad_(False)
        for layer in self.model.model.layers:
            for name in ['q_proj','v_proj']:
                setattr(layer.self_attn,name,LoRA(getattr(layer.self_attn,name),c.rank))
        self.params={k:v for k,v in self.model.named_parameters() if v.requires_grad}
        assert self.params and all('lora_' in n for n in self.params)
        print('Parameters:',sum(p.numel() for p in self.model.parameters()),
              'Trainable:',sum(p.numel() for p in self.params.values()),flush=True)

    def state(self):
        return {k:v.detach().cpu().clone() for k,v in self.params.items()}

    @torch.no_grad()
    def load(self,state):
        assert self.params.keys()==state.keys()
        for k,v in self.params.items():
            v.copy_(state[k])
        if state_id(self.state())!=state_id(state):
            raise ValueError('Adapter load mismatch')

    def prompt(self,q):
        if self.c.toy:
            return [8,*map(int,q.split()),11]
        msg=[{'role':'user','content':q+'\nShow a short calculation. On the last line write Final Answer: followed by a single numeric value without units or brackets.'}]
        text=self.tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return self.tok.encode(text,add_special_tokens=False)

    @torch.inference_mode()
    def generate(self,questions,k,seed,sample=True):
        self.model.eval()
        torch.manual_seed(seed)
        prompts=[self.prompt(r['q']) for r in questions for _ in range(k)]
        out=[]
        for i in range(0,len(prompts),self.c.batch):
            chunk=prompts[i:i+self.c.batch]
            width=max(map(len,chunk))
            ids=torch.tensor([[self.pad]*(width-len(z))+z for z in chunk],device=self.device)
            mask=torch.tensor([[0]*(width-len(z))+[1]*len(z) for z in chunk],device=self.device)
            kw=dict(max_new_tokens=1 if self.c.toy else self.c.max_new,
                    do_sample=sample,pad_token_id=self.pad,use_cache=True,num_beams=1,
                    repetition_penalty=1.0)
            if sample:
                kw.update(temperature=1.0 if self.c.toy else .7,top_p=1.0 if self.c.toy else .9,top_k=0)
            if self.c.toy:
                kw['suppress_tokens']=[8,9,10,11]
            y=self.model.generate(input_ids=ids,attention_mask=mask,**kw)
            for seq in y[:,width:].tolist():
                if not self.c.toy:
                    stops=self.model.generation_config.eos_token_id
                    stops=stops if isinstance(stops,list) else [stops]
                    end=next((j for j,v in enumerate(seq) if v in stops),None)
                    if end is not None:
                        seq=seq[:end+1]
                if self.c.toy:
                    text='Final Answer: '+str(seq[0])
                else:
                    text=self.tok.decode(seq,skip_special_tokens=True).strip()
                row=dict(text=text,tokens=len(seq))
                if not self.c.toy:
                    row.update(prompt_tokens=len(prompts[len(out)]),truncated=end is None)
                out.append(row)
            if (i//self.c.batch)%10==0:
                print('generated',len(out),'/',len(prompts),flush=True)
        return out

    def train(self,selected,questions,seed):
        qmap={x['id']:x['q'] for x in questions}
        pairs=[]
        for record in selected:
            prompt=self.prompt(qmap[record['id']])
            if self.c.toy:
                target=[int(record['text'].split()[-1])]
            else:
                target=self.tok.encode(record['text'],add_special_tokens=False)+[self.tok.eos_token_id]
            if len(target)+len(prompt)>self.c.max_seq:
                raise ValueError('Sequence too long. Raise --max-seq. No answer truncation allowed.')
            pairs.append((prompt+target,len(prompt)))
        random.Random(seed).shuffle(pairs)
        torch.manual_seed(seed)
        self.model.train()
        opt=torch.optim.AdamW(self.params.values(),lr=self.c.lr,weight_decay=0.)
        losses=[]
        for i in range(0,len(pairs),self.c.effective):
            group=pairs[i:i+self.c.effective]
            opt.zero_grad(set_to_none=True)
            nt=sum(len(z)-n for z,n in group)
            group_loss=0.
            for j in range(0,len(group),self.c.micro):
                block=group[j:j+self.c.micro]
                w=max(len(z) for z,_ in block)
                ids=torch.tensor([z+[self.pad]*(w-len(z)) for z,n in block],device=self.device)
                mask=torch.tensor([[1]*len(z)+[0]*(w-len(z)) for z,n in block],device=self.device)
                labels=torch.tensor([[-100]*n+z[n:]+[-100]*(w-len(z)) for z,n in block],device=self.device)
                logits=self.model(input_ids=ids,attention_mask=mask,use_cache=False).logits
                active=labels[:,1:]!=-100
                loss=F.cross_entropy(logits[:,:-1][active].float(),labels[:,1:][active],reduction='sum')/nt
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite loss')
                loss.backward()
                group_loss+=loss.item()
                del logits,loss
            nn.utils.clip_grad_norm_(list(self.params.values()),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(group_loss)
        opt.zero_grad(set_to_none=True)
        return dict(steps=len(losses),input_tokens=sum(len(z) for z,n in pairs),loss_by_step=losses,train_tokens=sum(len(z)-n for z,n in pairs))
