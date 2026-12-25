"""Summarize only completed, paired 200-start evaluations. Never infer test SR from validation."""
import json
from pathlib import Path
import numpy as np
from score import read, verify, root, old, steps

def data(c,i):
    name = c+'42'
    if (root/name/f'{name}_{i}_val.jsonl').is_file() and (Path('logs/rgbsel_1225')/f'{name}_{i}_val.done').exists():
        return verify(name,i,'val')
    if c=='A' and (old/f'lap_{i}_val.jsonl').exists():
        return {k:x[2] for k,x in read(old/f'lap_{i}_val.jsonl','val').items()}

def interval(a,b):
    keys = sorted(a)
    delta = np.array([int(a[k])-int(b[k]) for k in keys]).reshape(4,50)
    rng = np.random.default_rng(42)
    boot = np.column_stack([rng.choice(x,size=(5000,50)).mean(1) for x in delta]).mean(1)
    return [round(100*y,2) for y in (delta.mean(),*np.quantile(boot,[.025,.975]))]

for step in steps:
    vals = {c:data(c,step) for c in 'ABCD'}
    if not any(vals[c] for c in 'BCD'):
        continue
    print(step,{k:sum(v.values())/2 if v else None for k,v in vals.items()},
          {a+'-'+b:interval(vals[a],vals[b]) for a,b in ['BA','DC','AC','BD'] if vals[a] and vals[b]})
