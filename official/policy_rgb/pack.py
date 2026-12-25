"""Rebuild just the visual mmap from the original read-only per-episode cache."""
from pathlib import Path
import torch
import data
from features import episodes, cache

data.root = Path('outputs/rgbsel_1225')
out = data.root / 'run'
rows = list(episodes())
for part in ('train', 'val'):
    dest = data.packed(out, part)
    d = data.load(out / (part + '.pt'))
    n = len(d['ids'])
    if dest.exists() and dest.stat().st_size == n*64*768*2:
        print('intact', dest)
        continue
    tmp = dest.with_suffix('.partial')
    x = torch.from_file(str(tmp), shared=True, size=n*64*768, dtype=torch.bfloat16).view(n,64,768)
    lang = list(data.load(cache/'language.pt'))
    off = 0
    for split,name,task,length,_,_ in rows:
        if split != part:
            continue
        sl = slice(off, off+length)
        assert torch.all(d['ids'][sl] == lang.index(task))
        assert torch.equal(d['left'][sl], torch.arange(length,0,-1))
        v = data.load(cache / (name+'x.pt'))
        assert v.shape == x[sl].shape and torch.isfinite(v).all()
        x[sl] = v
        off += length
    assert off == n
    del x
    tmp.replace(dest)
    print('packed', part, n, dest)
