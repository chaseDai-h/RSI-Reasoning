from selection import choose
import shutil
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
import torch
import transformers
from backend import Engine,state_id
from core import (digest,example,jsonl,matched,metrics,pool,read,rows,save,score,split)

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--toy',action='store_true',help='Random tiny Qwen3, three-digit maximum, no GSM8K claims')
    p.add_argument('--out',required=True)
    p.add_argument('--model')
    p.add_argument('--data')
    p.add_argument('--transfer',action='store_true',help='Run common-student replay')
    p.add_argument('--final-test',action='store_true',help='Score final checkpoints on test.jsonl only after freezing protocol')
    p.add_argument('--resume',action='store_true')
    for n,v in dict(rounds=3,questions=200,val=200,probes=200,k=4,cap=96,rank=16,
                    batch=8,micro=1,effective=8,max_new=384,max_seq=1024,split_seed=2026,seed=42).items():
        p.add_argument('--'+n.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--arm',required=True,choices=['B','C','D'])
    c=p.parse_args()
    if c.toy:
        if c.final_test or c.model or c.data:
            p.error('Toy uses its own data and model. Do not mix experiments.')
        c.rounds,c.questions,c.val,c.probes,c.cap=3,96,96,96,48
        c.batch,c.micro,c.lr,c.rank=32,8,.01,4
    elif not c.model or not c.data:
        p.error('Set --model and --data to local directories or use --toy.')
    else:
        c.model=str(Path(c.model).resolve())
        c.data=str(Path(c.data).resolve())
    if min(c.rounds,c.questions,c.val,c.probes,c.k,c.cap,c.rank,c.batch,c.micro,c.effective,c.max_new,c.max_seq,c.lr)<=0:
        p.error('All size parameters must be positive')
    return c

def write_table(root):
    data=[read(p) for p in sorted(root.glob('*/summary.json')) if (p.parent/'adapter.pt').is_file()]
    if data:
        with (root/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

def main():
    c=cli()
    root=Path(c.out)
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()) and not (c.resume and (root/'manifest.json').exists()):
        sys.exit('Use a new --out or --resume with the same configuration.')
    dev,trains,probe=split(c)
    args={k:v for k,v in vars(c).items() if k not in ('out','resume','transfer','final_test')}
    meta=dict(config=args,python=platform.python_version(),torch=str(torch.__version__),
              transformers=transformers.__version__,device='CPU' if c.toy else torch.cuda.get_device_name(0),
              code={p:digest(Path(__file__).with_name(p).read_bytes()) for p in ['run.py','core.py','backend.py','selection.py','challenge.py']},
              task='TOY_ONLY_MAX_OF_THREE' if c.toy else 'GSM8K_MAIN',splits={})
    if not c.toy:
        meta['model_files']={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in Path(c.model).iterdir()
                             if p.suffix in ('.safetensors','.json','.bin','.jinja')}
    parts={'dev':dev,'probe':probe,**{f'train{i}':x for i,x in enumerate(trains,1)}}
    for name,items in parts.items():
        meta['splits'][name]=digest(json.dumps(items,sort_keys=True).encode())
    src=Path('../extend06/runs')/f'q3_06_s{c.seed}'
    old=read(src/'manifest.json')
    assert (src/'COMPLETE').exists()
    assert meta['config']==dict(old['config'],arm=c.arm)
    for key in ['splits','model_files','torch','transformers','device','python']:
        assert meta[key]==old[key],key
    for key in ['backend.py','core.py']:
        assert meta['code'][key]==old['code'][key]
    meta['origin']=digest((src/'manifest.json').read_bytes())
    if not (root/'manifest.json').exists():
        for key in ['M0','r05_recursive','samples/r06_recursive']:
            shutil.copytree(src/key,root/key)
    if (root/'manifest.json').exists() and meta!=read(root/'manifest.json'):
        sys.exit('Manifest changed. Use another output folder.')
    save(root/'manifest.json',meta)
    save(root/'ids.json',{n:[x['id'] for x in r] for n,r in parts.items()})
    net=Engine(c)
    states={}
    def load(name):
        if name not in states:
            s=torch.load(root/name/'adapter.pt',map_location='cpu',weights_only=True)
            if state_id(s)!=read(root/name/'summary.json')['adapter_id']:
                raise RuntimeError('Damaged checkpoint: '+name)
            states[name]=s
        net.load(states[name])

    def start_phase():
        if not c.toy:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return time.monotonic()

    def peak():
        return 0 if c.toy else round(torch.cuda.max_memory_allocated()/2**30,3)

    def sample(label,source,qs,seed):
        load(source)
        path=root/'samples'/label
        path.mkdir(parents=True,exist_ok=True)
        fingerprint=dict(source=source,source_id=state_id(net.state()),seed=seed,
                         k=c.k,ids=[q['id'] for q in qs])
        raw=path/'outputs.jsonl'
        if (path/'done.json').exists():
            if read(path/'done.json')!=dict(fingerprint,hash=digest(raw.read_bytes())):
                raise RuntimeError('Sample provenance mismatch: '+label)
            return list(rows(raw))
        print('Sampling:',label,'using',source,flush=True)
        start=start_phase()
        rr=score(net.generate(qs,c.k,seed),qs,c.k)
        jsonl(raw,rr)
        save(path/'metrics.json',dict(metrics(rr),peak_gpu_gib=peak(),seconds=time.monotonic()-start))
        save(path/'done.json',dict(fingerprint,hash=digest(raw.read_bytes())))
        return rr

    def fit(name,parent=None,source=None,sample_key='',chosen=None,qs=None,seed=0):
        path=root/name
        path.mkdir(exist_ok=True)
        if (path/'summary.json').exists():
            load(name)
            return
        t0=time.monotonic()
        train_info=dict(steps=0,train_tokens=0)
        orig=''
        if parent:
            load(parent)
            orig=state_id(net.state())
            jsonl(path/'accepted.jsonl',chosen)
            start=start_phase()
            train_info=net.train(chosen,qs,seed)
            train_info.update(seconds=time.monotonic()-start,peak_gpu_gib=peak())
            save(path/'train.json',dict(train_info,seed=seed))
        states[name]=net.state()
        fingerprint=state_id(states[name])
        if fingerprint==orig:
            raise RuntimeError('Training produced unchanged adapter.')
        torch.save(states[name],path/'adapter.pt')
        # Evaluate a fresh load of the checkpoint saved to disk.
        net.load(torch.load(path/'adapter.pt',map_location='cpu',weights_only=True))
        start=start_phase()
        pred=score(net.generate(dev,1,c.seed+999,sample=False),dev,1)
        jsonl(path/'dev.jsonl',pred)
        m=metrics(pred)
        record=dict(name=name,parent=parent or '',source=source or '',sample_key=sample_key,
                    parent_id=orig,source_id=state_id(states[source]) if source else '',
                    adapter_id=fingerprint,accepted=len(chosen or []),steps=train_info['steps'],
                    train_tokens=train_info['train_tokens'],dev_acc=m['accuracy'],dev_parse=m['parse_rate'],
                    dev_n=m['questions'],fit_eval_s=round(time.monotonic()-t0,2),
                    train_s=train_info.get('seconds',0),train_input_tokens=train_info.get('input_tokens',0),
                    dev_s=time.monotonic()-start,dev_tokens=m['tokens'],dev_prompt_tokens=m.get('prompt_tokens',0),
                    dev_peak_gib=peak(),train_peak_gib=train_info.get('peak_gpu_gib',0),
                    peak_gpu_gib=max(peak(),train_info.get('peak_gpu_gib',0)))
        save(path/'summary.json',record)
        write_table(root)
        print(name,'dev',m['accuracy'],'parse',m['parse_rate'],'accepted',record['accepted'],flush=True)

    parent='r05_recursive'
    load(parent)
    print('Verified M5',state_id(states[parent]),c.arm,c.seed,flush=True)
    for t in range(6,11):
        qs=trains[t-1]
        name=f'r{t:02d}_{c.arm}'
        key='r06_recursive' if t==6 else name
        seed=c.seed+10*t
        raw=sample(key,parent,qs,seed)
        solved=pool(raw)
        missed=[dict(q,q=q['q']+'\nThe known answer is '+q['gold']+'. Derive it independently with explicit arithmetic. Do not mention the hint.') for q in qs if q['id'] not in solved]
        extra=[]
        if c.arm in ('C','D') and missed:
            extra=sample(name+'_guided',parent,missed,seed+10000)
        n=read(src/f'r{t:02d}_recursive'/'summary.json')['accepted']
        chosen=choose(raw,extra,c.arm,seed+1,n)
        assert len({r['id'] for r in chosen})==n and all(r['correct'] for r in chosen)
        counts=dict(missed=len(missed),extra=len(extra),guided=sum(r['guided'] for r in chosen),
                    histogram=[sum(r['hits']==j for r in chosen) for j in range(5)])
        save(root/(name+'_selection.json'),counts)
        print(name,counts,flush=True)
        fit(name,parent,parent,key,chosen,qs,seed+2)
        parent=name
if __name__=='__main__':
    main()
