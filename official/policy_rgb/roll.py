"""Resume the stock v2 rollout on the original starts, with an isolated output root."""
from pathlib import Path
import sys
import json
from types import SimpleNamespace
import evaluate

root = evaluate.root = Path('outputs/rgbsel_1225')
ckpt, protocol = sys.argv[1:3]
mode = 'pilot' if protocol=='pilot' else 'run'
folder = root / mode / ckpt.split('_')[0]
dest = folder / f'{ckpt}_{protocol}.jsonl'
# Only an incomplete trailing record can be discarded after an interrupted write.
if dest.exists() and not dest.is_symlink():
    raw = dest.read_bytes()
    if raw and not raw.endswith(b'\n'):
        prefix, _, tail = raw.rpartition(b'\n')
        try:
            json.loads(tail)
        except (json.JSONDecodeError,UnicodeDecodeError):
            dest.with_suffix('.partial').write_bytes(tail)
            with dest.open('rb+') as f:
                f.truncate(len(raw)-len(tail))
        else:
            with dest.open('ab') as f:
                f.write(b'\n')
if ckpt.startswith('A42_') and protocol in ('val','test') and not dest.exists():
    import torch
    old = Path('outputs/policy_v2_s42/run/lap')
    name = ckpt.replace('A42_', 'lap_')
    ref = old / f'{name}_{protocol}.jsonl'
    if ref.exists():
        a,b = [torch.load(p,map_location='cpu',weights_only=True) for p in
               (old/f'{name}.pt',folder/f'{ckpt}.pt')]
        if a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a):
            dest.symlink_to(ref.resolve())
            print('reused identical checkpoint',ref)
evaluate.run(SimpleNamespace(ckpt=ckpt, protocol=protocol, workers=5))
