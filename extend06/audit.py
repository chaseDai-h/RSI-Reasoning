"""Offline audit: replay sample selection, verify checkpoint parents and rescore dev data."""
import argparse
import csv
import random
from argparse import Namespace
from pathlib import Path
from core import digest,read,rows,matched,metrics,pool,score,split
import json

def check(x,msg):
    if not x:
        raise ValueError(msg)

def rescore(path,qs,k):
    rs=list(rows(path))
    expected=score([{key:r[key] for key in ('text','tokens','prompt_tokens','truncated') if key in r} for r in rs],qs,k)
    check(rs==expected,str(path)+': candidate or evaluation label mismatch')
    return rs

def paired(a,b):
    check([r['id'] for r in a]==[r['id'] for r in b],'Different dev items')
    delta=[int(y['correct'])-int(x['correct']) for x,y in zip(a,b)]
    rng=random.Random(47)
    n=len(delta)
    sims=sorted(sum(rng.choices(delta,k=n))/n for _ in range(2000))
    return dict(gain_pp=100*sum(delta)/n,lo_pp=100*sims[49],hi_pp=100*sims[1949],
                only_fixed=delta.count(-1),only_recursive=delta.count(1),n=n)

def audit(root,verify_weights=True,override=None):
    meta=read(root/'manifest.json')
    c=Namespace(**meta['config'])
    if override:
        c.data=override
    dev,trains,probe=split(c)
    parts={'dev':dev,'probe':probe,**{f'train{i}':x for i,x in enumerate(trains,1)}}
    check(meta['splits']=={s:digest(json.dumps(q,sort_keys=True).encode()) for s,q in parts.items()},'Split mismatch')
    ids=[q['id'] for qs in parts.values() for q in qs]
    if c.rounds==10:
        from challenge import choose
        hard,_=choose(c.data,c.split_seed)
        keys=lambda qs:{x['id'] for x in qs}
        blocked=keys(dev+probe+hard)
        assert len(blocked)==1260 and not blocked.intersection(keys(sum(trains,[])))
        assert len(keys(sum(trains[:6],[])))==6000
        again=keys(sum(trains[6:],[]))
        assert len(again)==4000 and again<=keys(sum(trains[:5],[]))
    else:
        check(len(ids)==len(set(ids)),'Cross-split overlap')
    info={}
    predictions={}
    def inspect(name,parent='',src='',selected=None):
        p=root/name
        d=read(p/'summary.json')
        check(d['name']==name and d['parent']==parent and d['source']==src,'Wrong parent or generator: '+name)
        if verify_weights:
            import torch
            from backend import state_id
            h=state_id(torch.load(p/'adapter.pt',map_location='cpu',weights_only=True))
            check(h==d['adapter_id'],'Bad weights: '+name)
        if parent:
            check(info[parent]['adapter_id']==d['parent_id']!=d['adapter_id'],'Parent mismatch/no update: '+name)
            check(info[src]['adapter_id']==d['source_id'],'Source mismatch: '+name)
            train=read(p/'train.json')
            expected_seed=c.seed+(8002 if name.startswith('replay_') else 10*int(name[1:3])+2)
            check(train['seed']==expected_seed and train['steps']==d['steps']==(len(selected)+c.effective-1)//c.effective,'Training budget mismatch')
            check(list(rows(p/'accepted.jsonl'))==selected and len(selected)==d['accepted'],'Selection mismatch: '+name)
        rr=rescore(p/'dev.jsonl',dev,1)
        check(metrics(rr)['accuracy']==d['dev_acc'],'Dev score mismatch')
        info[name]=d
        predictions[name]=rr

    def samples(name,source,qs):
        p=root/'samples'/name
        d=read(p/'done.json')
        check(d['source']==source and info[source]['adapter_id']==d['source_id'],'Stale generator: '+name)
        check(d['ids']==[q['id'] for q in qs] and d['k']==c.k,'Sample IDs or k mismatch')
        check(d['seed']==c.seed+(8000 if name.startswith('probe_') else 10*int(name[1:3])),'Sample seed mismatch')
        check(digest((p/'outputs.jsonl').read_bytes())==d['hash'],'Changed outputs: '+name)
        rr=rescore(p/'outputs.jsonl',qs,c.k)
        check(metrics(rr).items()<=read(p/'metrics.json').items(),'Sample metrics mismatch')
        return pool(rr)

    inspect('M0')
    table=[]
    prev={'fixed':'M0','recursive':'M0'}
    for t,qs in enumerate(trains,1):
        arms=['shared'] if t==1 else ['fixed','recursive']
        current={a:f'r{t:02d}_{a}' for a in arms}
        src={a:('M0' if a!='recursive' else prev[a]) for a in arms}
        data={a:samples(current[a],src[a],qs) for a in arms}
        chosen=matched(data,c.cap,c.seed+10*t+1)
        for a,name in current.items():
            inspect(name,prev.get(a,'M0'),src[a],chosen[a])
        prev={a:current.get(a,current[arms[0]]) for a in prev}
        f,r=prev['fixed'],prev['recursive']
        table.append(dict(round=t,fixed=info[f]['dev_acc'],recursive=info[r]['dev_acc'],
                          **paired(predictions[f],predictions[r])))
    if list(root.glob('replay_*')):
        sources=['M0','r01_shared']+[f'r{t:02d}_recursive' for t in range(2,c.rounds+1)]
        pools={s:samples('probe_'+s,s,probe) for s in sources}
        for s,rr in matched(pools,c.cap,c.seed+8001,shared=True).items():
            inspect('replay_'+s,'M0',s,rr)
    with (root/'paired_dev.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(meta['task'],'audited checkpoints:',len(info),'distinct questions:',len(set(ids)))
    print('Final paired dev comparison:',table[-1])
    print('Intervals cover dev item resampling only, not training-seed uncertainty.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--data',help='Relocated data directory')
    p.add_argument('--logs-only',action='store_true',help='Skip adapter hashing (no torch required)')
    args=p.parse_args()
    audit(args.out,not args.logs_only,args.data)
