"""Recompute greedy and challenge accuracy and summarize three seeds."""
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    results=Path(__file__).resolve().parent/'results'
    groups=defaultdict(list)
    for stage,size,n in [('scale_v3','06',5),('scale_v3','17',5),('extend06','06',10)]:
        for seed in [42,43,44]:
            root=results/stage/f'q3_{size}_s{seed}'
            scores={}
            for row in read(root/'scores.csv'):
                bits=row['correct_bits']
                assert len(bits)=={'dev':500,'challenge':260}[row['split']]
                assert set(bits)<={'0','1'}
                scores[row['split'],row['model']]=100*bits.count('1')/len(bits)
            if stage=='scale_v3':
                for row in read(root/'challenge.csv'):
                    if row['group']=='all':
                        assert abs(scores['challenge',row['model']]-100*float(row['accuracy']))<1e-7
            rows=read(root/'overview.csv')
            assert len(rows)==(16 if n==5 else 20)
            for row in rows:
                name=row['model']
                g=scores['dev',name]
                assert abs(g-float(row['greedy_pct']))<1e-7
                if name in ['M0',f'r{n:02d}_fixed',f'r{n:02d}_recursive']:
                    groups[stage,size,name].append([g,100*float(row['pass1']),100*float(row['pass4']),scores['challenge',name]])
    print('stage size checkpoint greedy pass@1 pass@4 challenge (%)')
    for key,values in groups.items():
        assert len(values)==3
        print(*key,*[f'{mean(col):.2f}' for col in zip(*values)])
if __name__=='__main__':
    main()
