"""Evaluate frozen pilot checkpoints on all >=5 calculator annotations beyond index 5999."""
import argparse,random,time,csv
from pathlib import Path
from collections import Counter
from core import rows,example,digest,save,read,score,jsonl,metrics
from audit import paired

def choose(data,seed):
    unique={}
    for r in rows(Path(data)/'train.jsonl'):
        q=example(r['question'],r['answer'])
        unique.setdefault(q['id'],(q,r['answer'].count('<<')))
    ordered=list(unique.values())
    random.Random(seed).shuffle(ordered)
    assert len(ordered)==7473
    test=[q for q,n in ordered[6000:] if n>=5]
    return test,dict((q['id'],n) for q,n in ordered)

def compare(dest,questions,counts):
    expected=[x['id'] for x in questions]
    preds={}
    for path in sorted(dest.glob('*.jsonl')):
        if not path.with_suffix('.json').exists():continue
        rr=list(rows(path))
        assert [x['id'] for x in rr]==expected
        assert rr==score([{k:x[k] for k in ('text','tokens','truncated','prompt_tokens')} for x in rr],questions,1)
        assert digest(path.read_bytes())==read(path.with_suffix('.json'))['hash']
        preds[path.stem]=rr
    table=[]
    for name,rr in preds.items():
        ref='M0'
        if name!='r05_recursive' and name.endswith('_recursive') and not name.startswith('replay'): ref=name.replace('recursive','fixed')
        if name.startswith('replay'):ref='replay_M0'
        for group,keep in [('all',lambda n:True),('5',lambda n:n==5),('6+',lambda n:n>=6)]:
            def subset(rs):return [x for x in rs if keep(counts[x['id']])]
            a,b=subset(preds[ref]),subset(rr)
            d=paired(a,b)
            table.append(dict(group=group,model=name,reference=ref,n=len(b),hits=sum(r['correct'] for r in b),
                              accuracy=metrics(b)['accuracy'],parse=metrics(b)['parse_rate'],truncated=metrics(b)['truncated'],
                              gain_pp=d['gain_pp'],lower=d['lo_pp'],upper=d['hi_pp'],wins=d['only_recursive'],losses=d['only_fixed']))
    with (dest/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

def main():
    import torch
    from backend import Engine,state_id
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    meta=read(root/'manifest.json')
    c=argparse.Namespace(**meta['config'])
    for file,h in meta['code'].items():
        assert digest(Path(file).read_bytes())==h
    qs,counts=choose(c.data,c.split_seed)
    used=set().union(*read(root/'ids.json').values())
    assert not used.intersection(x['id'] for x in qs)
    dest=root/'challenge'
    dest.mkdir(exist_ok=True)
    save(dest/'selection.json',dict(ids=[q['id'] for q in qs],steps=[counts[q['id']] for q in qs],
        source=digest((Path(c.data)/'train.jsonl').read_bytes()),seed=c.split_seed,offset=6000,min_marks=5))
    net=Engine(c)
    for path in sorted(root.glob('*/adapter.pt')):
        name=path.parent.name
        s=torch.load(path,map_location='cpu',weights_only=True)
        net.load(s)
        assert state_id(s)==read(path.parent/'summary.json')['adapter_id']
        raw=dest/(name+'.jsonl')
        stats=raw.with_suffix('.json')
        if stats.exists():
            assert read(stats)['adapter']==state_id(s)
            continue
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        rr=score(net.generate(qs,1,c.seed+999,sample=False),qs,1)
        jsonl(raw,rr)
        save(stats,dict(metrics(rr),adapter=state_id(s),hash=digest(raw.read_bytes()),seconds=time.monotonic()-start,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30))
        print(name,metrics(rr),flush=True)
    compare(dest,qs,counts)
if __name__=='__main__': main()
