"""Data split, numeric verifier and experiment bookkeeping. Standard library only."""
import hashlib
import json
import random
import re
from pathlib import Path
from decimal import Decimal
from itertools import product

def digest(data):
    return hashlib.sha256(data).hexdigest()

def save(p, data):
    p = Path(p)
    temp = p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')
    temp.replace(p)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def jsonl(p, rows):
    with Path(p).open('w',encoding='utf8') as f:
        for x in rows:
            f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')

def rows(p):
    with Path(p).open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def numeric(s):
    m = re.fullmatch(r'\s*\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\.?\s*',s)
    return Decimal(m[1].replace(',','')) if m else None

def normalize(text):
    # Only the literal placeholder or brackets around one number, after Final Answer.
    return re.sub(r'(\bFinal\s+Answer\s*:\s*)(?:<number>\s*([^<>\n]+)|<([+-]?[0-9,.]+)>)\s*$',
                  lambda m:m[1]+(m[2] or m[3]),text,flags=re.I)

def parse(s):
    s=normalize(s)
    # Require exactly one explicit final answer at the end. Never guess the last number.
    markers = list(re.finditer(r'(?<!\w)(?:final\s+answer\s*:|####)',s,flags=re.I))
    if len(markers)!=1:
        return None
    tail=s[markers[0].end():].strip()
    # Permit paired display markup, never free text, expressions or multiple values.
    if s[:markers[0].start()].rstrip().endswith('**') and tail.startswith('**'):
        tail=tail[2:].strip()
    for left,right in [('**','**'),(r'\(','\\)'),('$','$'),(r'\boxed{','}')]:
        if tail.startswith(left) and tail.endswith(right):
            tail=tail[len(left):-len(right)].strip()
    return numeric(tail)

def example(q,a):
    q=q.strip()
    key=' '.join(q.lower().split())
    val=numeric(str(a).split('####')[-1])
    if not q or val is None:
        raise ValueError('Bad GSM8K row: '+repr(q[:50]))
    return dict(id=digest(key.encode())[:20],q=q,gold=str(val))

def split(c):
    if not c.toy and c.rounds==10:
        from argparse import Namespace
        from challenge import choose
        dev,first,probe=split(Namespace(**dict(vars(c),rounds=5)))
        hard,_=choose(c.data,c.split_seed)
        prior=sum(first,[])
        blocked={x['id'] for x in dev+probe+hard+prior}
        fresh=[q for r in rows(Path(c.data)/'train.jsonl')
               if (q:=example(r['question'],r['answer']))['id'] not in blocked]
        assert len(fresh)==1213 and len(blocked)==6260
        rng=random.Random(20261223)
        rng.shuffle(fresh)
        rng.shuffle(prior)
        return dev,first+[fresh[:1000]]+[prior[i:i+1000] for i in range(0,4000,1000)],probe
    if c.toy:
        data=[example(' '.join(map(str,x)),max(x)) for x in product(range(8),repeat=3)]
    else:
        data=[example(r['question'],r['answer']) for r in rows(Path(c.data)/'train.jsonl')]
    by_id={}
    for r in data:
        old=by_id.setdefault(r['id'],r)
        if old['gold']!=r['gold']:
            raise ValueError('Conflicting labels '+r['id'])
    data=list(by_id.values())
    random.Random(c.split_seed).shuffle(data)
    n=c.val+c.rounds*c.questions+c.probes
    if len(data)<n:
        raise ValueError(f'Need {n} distinct train questions, got {len(data)}')
    # The pilot used positions 200..999 for sampling and student replay.
    # Preserve the first 200 dev items, add 300 unseen items and retain the
    # same first 6000 IDs overall, leaving the challenge tail untouched.
    if not c.toy and c.val==500 and c.split_seed==2026:
        data=data[:200]+data[1000:1300]+data[200:1000]+data[1300:]
    dev=data[:c.val]
    train=[data[c.val+i*c.questions:c.val+(i+1)*c.questions] for i in range(c.rounds)]
    probe=data[n-c.probes:n]
    return dev,train,probe

def score(outputs,questions,k):
    if len(outputs)!=len(questions)*k:
        raise ValueError('generation count mismatch')
    result=[]
    for i,item in enumerate(questions):
        for j in range(k):
            out=outputs[i*k+j]
            x=parse(out['text'])
            result.append(dict(id=item['id'],sample=j,valid=x is not None,
                               correct=x==Decimal(item['gold']) and not out.get('truncated',False),**out))
    return result

def metrics(rr):
    assert rr
    n=len(rr)
    total=len({r['id'] for r in rr})
    hit=len({r['id'] for r in rr if r['correct']})
    return dict(questions=total,outputs=n,solved=hit,coverage=hit/total,
                accuracy=sum(r['correct'] for r in rr)/n,
                parse_rate=sum(r['valid'] for r in rr)/n,
                tokens=sum(r['tokens'] for r in rr),
                **(dict(prompt_tokens=sum(r['prompt_tokens'] for r in rr),
                        truncated=sum(r['truncated'] for r in rr),
                        distinct_text_ratio=len({(r['id'],' '.join(r['text'].split())) for r in rr})/n)
                   if 'prompt_tokens' in rr[0] else {}))

def pool(rr):
    # First correct sample per prompt. No oracle rationale enters training.
    ans={}
    for r in rr:
        if r['correct']:
            ans.setdefault(r['id'],r)
    return ans

def matched(pools,cap,seed,shared=False):
    # Primary contrast: identical question budget, equal accepted counts.
    # Transfer contrast: match question identities too.
    keys=set.intersection(*(set(d) for d in pools.values()))
    n=min(cap,len(keys) if shared else min(map(len,pools.values())))
    if n<1:
        raise RuntimeError('No usable verified samples. Inspect raw outputs, formatting and coverage.')
    out={}
    for label,d in pools.items():
        ids=sorted(keys if shared else d)
        random.Random(seed).shuffle(ids)
        out[label]=[d[k] for k in ids[:n]]
    return out
