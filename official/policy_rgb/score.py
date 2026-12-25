"""Lock policy choice on validation alone. Check all episode keys before reporting."""
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path('outputs/rgbsel_1225/run')
old = Path('outputs/policy_v2_s42/run/lap')
steps = range(10000,80001,10000)
suites = ('spatial','object','goal','10')


def read(path, mode):
    n = 5 if mode=='val' else 50
    records = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        k = r['suite'], r['task'], r['start']
        assert k not in records and type(r['success']) is bool
        assert 0 < r['steps'] <= dict(spatial=220, object=280,goal=300,**{'10':520})[k[0]]
        records[k] = (r['init'],r['settled'],r['success'])
    assert set(records)=={(s,i,j) for s in suites for i in range(10) for j in range(n)},path
    return records


def verify(name, step, mode):
    # The release includes state digests, so an earlier policy run is not required.
    with open(f'../results/{mode}.csv') as f:
        ref = {(r['suite'], int(r['task']), int(r['start'])): (r['init'], r['settled'])
               for r in csv.DictReader(f)}
    results = read(root/name/f'{name}_{step}_{mode}.jsonl',mode)
    assert all(v[:2]==ref[k][:2] for k,v in results.items())
    return {k:v[2] for k,v in results.items()}


def commit(path, data):
    if path.exists():
        assert json.loads(path.read_text()) == data, path
    else:
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
        tmp.replace(path)


def select(seed):
    configs = 'ABCD' if seed==42 else json.loads((root/'choice42.json').read_text())['config']
    curves = {}
    candidates = []
    for c in configs:
        name = f'{c}{seed}'
        curves[name] = {}
        for step in steps:
            wins = sum(verify(name,step,'val').values())
            curves[name][str(step)] = wins
            candidates.append((-wins,step,150000 if c in 'AB' else 50000,1e-5 if c in 'AC' else 1e-4,c))
    neg,step,z,lr,c = min(candidates)
    decision = dict(seed=seed,config=c,step=step,z=z,lr=lr,wins=-neg,n=200,curves=curves)
    commit(root/f'choice{seed}.json',decision)
    print(json.dumps(decision))


def report():
    rows = []
    for seed in (42,43,44):
        path = root/f'choice{seed}.json'
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        name = row['config']+str(seed)
        f = root/name/f"{name}_{row['step']}_test.jsonl"
        if not f.exists() or len(f.read_text().splitlines())<2000:
            continue
        results = verify(name,row['step'],'test')
        row['test_wins'] = sum(results.values())
        row['suites'] = {s:sum(v for k,v in results.items() if k[0]==s)/500 for s in suites}
        rows.append(row)
    scores = [r['test_wins']/2000 for r in rows]
    if scores:
        data = dict(results=rows,mean=statistics.mean(scores),
                    sample_sd=statistics.stdev(scores) if len(rows)>1 else None)
        commit(root/f'summary_{len(rows)}.json',data)
        print(json.dumps(data))
    print('verified',len(rows),'seeds')


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='select':
        select(int(sys.argv[2]))
    elif cmd=='read':
        d = json.loads((root/f'choice{sys.argv[2]}.json').read_text())
        print(d['config']+str(sys.argv[2])+'_'+str(d['step']))
    elif cmd=='check':
        name,step = sys.argv[2].split('_')
        print('matched',sys.argv[2],sys.argv[3],sum(verify(name,step,sys.argv[3]).values()))
    else:
        assert cmd=='report'
        report()
