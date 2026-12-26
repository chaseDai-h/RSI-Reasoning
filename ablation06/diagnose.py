"""Optional Pass@1/Pass@4 on the dev split with a fixed sampling policy."""
import argparse
from pathlib import Path
import torch
import time,json
from backend import Engine,state_id
from core import read,save,split,jsonl,score,metrics,digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    args=p.parse_args()
    root=args.out
    meta=read(root/'manifest.json')
    c=argparse.Namespace(**meta['config'])
    dev,_,_=split(c)
    if read(root/'ids.json')['dev']!=[r['id'] for r in dev]:
        raise RuntimeError('Development IDs differ')
    if digest(json.dumps(dev,sort_keys=True).encode())!=meta['splits']['dev']:
        raise RuntimeError('Development labels differ')
    for f,h in meta['code'].items():
        if digest(Path(__file__).with_name(f).read_bytes())!=h:
            raise RuntimeError('Code mismatch: '+f)
    net=Engine(c)
    dest=root/'sampling_dev'
    dest.mkdir(exist_ok=True)
    result={}
    for name in ['M0']+sorted(d.name for d in root.glob('r[0-9][0-9]_*') if d.is_dir()):
        s=torch.load(root/name/'adapter.pt',map_location='cpu',weights_only=True)
        if state_id(s)!=read(root/name/'summary.json')['adapter_id']:
            raise ValueError('Wrong adapter')
        net.load(s)
        raw=dest/(name+'.jsonl')
        stats=dest/(name+'.json')
        if stats.exists():
            item=read(stats)
            if item['hash']!=digest(raw.read_bytes()) or item['adapter']!=state_id(s):
                raise ValueError('Cached sample mismatch')
        else:
            if not c.toy: torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            rr=score(net.generate(dev,4,c.seed+50000),dev,4)
            jsonl(raw,rr)
            m=metrics(rr)
            item=dict(pass_at_1_est=m['accuracy'],pass_at_4=m['coverage'],parse=m['parse_rate'],
                      seconds=time.monotonic()-start,peak_gpu_gib=0 if c.toy else torch.cuda.max_memory_allocated()/2**30,
                      prompt_tokens=m.get("prompt_tokens",0),tokens=m['tokens'],adapter=state_id(s),hash=digest(raw.read_bytes()))
            save(stats,item)
        result[name]=item
        print(name,item['pass_at_1_est'],item['pass_at_4'])
    save(dest/'summary.json',result)
if __name__=='__main__':
    main()
