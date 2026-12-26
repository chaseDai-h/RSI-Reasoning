from collections import Counter
import random,re
from core import pool

def choose(raw, guided, arm, seed, n):
    hits=Counter(r['id'] for r in raw if r['correct'])
    candidates=pool(raw)
    if arm in ('C','D'):
        for r in guided:
            body=r['text'].lower().split('final answer:')[0]
            if r['correct'] and not hits[r['id']] and re.search(r'\d\s*[-+×*/÷−x]\s*\d',body) and not re.search(r'known answer|given answer|provided answer|answer is given|target answer',body):
                candidates.setdefault(r['id'],r)
    ids=sorted(candidates)
    rng=random.Random(seed)
    rng.shuffle(ids)
    if arm in ('B','D'):
        ids.sort(key=lambda i:max(1,hits[i]))
    if len(ids)<n:
        raise ValueError('Insufficient verified examples')
    selected=ids[:n]
    rng.shuffle(selected)
    return [dict(candidates[i],hits=hits[i],guided=not hits[i]) for i in selected]
