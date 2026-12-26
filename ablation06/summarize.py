"""Report paired replay contrasts and actual costs, including unfinished pilots."""
import argparse,csv
from pathlib import Path
from audit import paired
from core import read,rows

def report(root):
    def dev(name):
        return list(rows(root/name/'dev.jsonl'))
    def texts(name):
        return {r['id']:' '.join(r['text'].split()) for r in rows(root/name/'accepted.jsonl')}
    table=[]
    base=dev('M0')
    for path in sorted(root.glob('*/adapter.pt')):
        p=path.parent
        if not (p/'summary.json').exists(): continue
        d=read(p/'summary.json')
        name=p.name
        a=paired(base,dev(name))
        row=dict(model=name,greedy_pct=100*d['dev_acc'],parse_pct=100*d['dev_parse'],
                 corrected=a['only_recursive'],regressed=a['only_fixed'],vs_base_pp=a['gain_pp'],lower=a['lo_pp'],upper=a['hi_pp'],
                 accepted=d['accepted'],steps=d['steps'],target_tokens=d['train_tokens'],
                 input_tokens=d.get('train_input_tokens'),train_s=d.get('train_s'),dev_s=d.get('dev_s'),
                 peak_gib=d['peak_gpu_gib'])
        if d['sample_key']:
            m=read(root/'samples'/d['sample_key']/'metrics.json')
            row.update(sample_accuracy=m['accuracy'],coverage=m['coverage'],kept_fraction=d['accepted']/m['outputs'],
                       generation_s=m['seconds'],generation_peak_gib=m.get('peak_gpu_gib'),
                       mean_output_tokens=m['tokens']/m['outputs'],distinct_ratio=m.get('distinct_text_ratio'))
        if name.startswith('replay_'):
            t=texts(name)
            ref=texts('replay_M0')
            assert list(t)==list(ref)
            b=paired(dev('replay_M0'),dev(name))
            row.update(vs_base_teacher_pp=b['gain_pp'],teacher_lo=b['lo_pp'],teacher_hi=b['hi_pp'],
                       answer_change=sum(t[k]!=ref[k] for k in t)/len(t))
        diag=root/'sampling_dev'/(name+'.json')
        if diag.exists():
            item=read(diag)
            row.update(pass1=item['pass_at_1_est'],pass4=item['pass_at_4'])
        table.append(row)
    with (root/'overview.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        w.writeheader()
        w.writerows(table)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    report(parser.parse_args().root)
