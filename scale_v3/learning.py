"""Export learning and forgetting rates and the actual sampling funnel for each checkpoint."""
from core import rows,read,pool
from pathlib import Path
import argparse,csv
from audit import paired

def export(root):
    records=[]
    for split in ('dev','challenge'):
        def get(name):
            path=root/name/'dev.jsonl' if split=='dev' else root/'challenge'/(name+'.jsonl')
            return list(rows(path)) if path.exists() else []
        for p in sorted(root.glob('*/adapter.pt')):
            if not (p.parent/'summary.json').exists(): continue
            info=read(p.parent/'summary.json')
            name=info['name']
            if name=='M0':continue
            if split=='challenge' and not (root/'challenge/paired.csv').exists():continue
            key=root/'samples'/info['sample_key']
            m=read(key/'metrics.json')
            data=list(rows(key/'outputs.jsonl'))
            kept=list(rows(p.parent/'accepted.jsonl'))
            assert len(pool(data))==m['solved']
            assert len(kept)==info['accepted']
            refs=['M0',info['parent']]
            if name.startswith('replay_'):refs.append('replay_M0')
            elif name.endswith('_recursive'):refs.append(name.replace('_recursive','_fixed'))
            for ref in dict.fromkeys(refs):
                if ref==name:continue
                a,b=get(ref),get(name)
                if not a or not b:continue
                d=paired(a,b)
                correct=sum(x['correct'] for x in a)
                wrong=len(a)-correct
                gain=d['only_recursive']
                lost=d['only_fixed']
                records.append(dict(split=split,checkpoint=name,reference=ref,generator=info['source'],
                    candidates=len(data),correct_candidates=sum(x['correct'] for x in data),
                    solved=m['solved'],kept=len(kept),steps=info['steps'],target_tokens=info['train_tokens'],
                    start_correct=correct,start_wrong=wrong,corrected=gain,regressed=lost,
                    corrected_rate=gain/wrong if wrong else None,regressed_rate=lost/correct if correct else None,
                    net_pp=d['gain_pp'],lower=d['lo_pp'],upper=d['hi_pp']))
    if records:
        with (root/'learning.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    export(parser.parse_args().root)
