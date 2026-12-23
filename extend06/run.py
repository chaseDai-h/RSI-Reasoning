"""Paired fixed vs recursive training with optional common-student replay."""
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
              code={p:digest(Path(__file__).with_name(p).read_bytes()) for p in ['run.py','core.py','backend.py']},
              task='TOY_ONLY_MAX_OF_THREE' if c.toy else 'GSM8K_MAIN',splits={})
    if not c.toy:
        meta['model_files']={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in Path(c.model).iterdir()
                             if p.suffix in ('.safetensors','.json','.bin','.jinja')}
    parts={'dev':dev,'probe':probe,**{f'train{i}':x for i,x in enumerate(trains,1)}}
    for name,items in parts.items():
        meta['splits'][name]=digest(json.dumps(items,sort_keys=True).encode())
    if not (root/'manifest.json').exists() and c.rounds==10:
        import shutil
        src=Path('../scale_v3/runs')/root.name
        old=read(src/'manifest.json')
        assert (src/'COMPLETE').exists()
        assert meta['config']==dict(old['config'],rounds=10)
        for key in ('python','torch','transformers','model_files','device','task'):
            assert meta[key]==old[key],key
        assert all(meta['splits'][k]==v for k,v in old['splits'].items())
        assert meta['code']['backend.py']==old['code']['backend.py']
        assert all(digest((src.parent.parent/k).read_bytes())==v for k,v in old['code'].items())
        for path in [src/'M0',*src.glob('r0[1-5]_*')]:
            shutil.copytree(path,root/path.name)
            if path.name!='M0':
                shutil.copytree(src/'samples'/path.name,root/'samples'/path.name)
        shutil.copytree(src/'sampling_dev',root/'sampling_dev')
        shutil.copy2(src/'manifest.json',root/'parent_manifest.json')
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

    fit('M0')
    if read(root/'M0/summary.json')['dev_parse']<.80:
        sys.exit('Poor baseline format compliance. Inspect dev.jsonl before training. Use a new run after changes.')
    parent={'fixed':'M0','recursive':'M0'}
    for t,qs in enumerate(trains,1):
        arms=['shared'] if t==1 else ['fixed','recursive']
        src={a:('M0' if a!='recursive' else parent[a]) for a in arms}
        names={a:f'r{t:02d}_{a}' for a in arms}
        raw={a:sample(names[a],src[a],qs,c.seed+10*t) for a in arms}
        chosen=matched({a:pool(rr) for a,rr in raw.items()},c.cap,c.seed+10*t+1)
        for a in arms:
            fit(names[a],parent.get(a,'M0'),src[a],names[a],chosen[a],qs,c.seed+10*t+2)
        parent={a:names.get(a,names[arms[0]]) for a in parent}
    if c.transfer:
        sources=['M0','r01_shared']+[f'r{t:02d}_recursive' for t in range(2,c.rounds+1)]
        data={s:pool(sample('probe_'+s,s,probe,c.seed+8000)) for s in sources}
        matched_data=matched(data,c.cap,c.seed+8001,shared=True)
        for s,selected in matched_data.items():
            fit('replay_'+s,'M0',s,'probe_'+s,selected,probe,c.seed+8002)
    write_table(root)
    if c.final_test:
        if (root/'test').exists():
            sys.exit('Final evaluation already started. Preserve existing test results.')
        test=[example(x['question'],x['answer']) for x in rows(Path(c.data)/'test.jsonl')]
        used={q['id'] for ss in parts.values() for q in ss}
        clean=[q for q in test if q['id'] not in used]
        if not clean:
            sys.exit('No untouched test items')
        dest=root/'test'
        dest.mkdir()
        results={'excluded_overlap':len(test)-len(clean),'scores':{}}
        for name in dict.fromkeys(['M0',*parent.values()]+[p.name for p in sorted(root.glob('replay_*'))]):
            load(name)
            rr=score(net.generate(clean,1,c.seed+999,sample=False),clean,1)
            jsonl(dest/(name+'.jsonl'),rr)
            results['scores'][name]=metrics(rr)
            save(dest/'test_scores.json',results)
    print('Complete:',root/'results.csv',flush=True)
if __name__=='__main__':
    main()
