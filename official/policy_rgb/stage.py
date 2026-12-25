"""Run one stage with the original v2 model, updates, schedule and RNG restoration."""
import sys
import time
import math
from pathlib import Path
import torch
import data
import fit
from features import save

root = data.root = Path('outputs/rgbsel_1225')
out = root / 'run'
old = Path('outputs/policy_v2_s42/run/lap')


def train(name, pilot):
    stage, seed = name[0], int(name[1:])
    latent = stage == 'Z'
    total = 150000 if latent else 80000
    limit = 150 if pilot else total
    folder = (root / 'pilot' if pilot else out) / name
    folder.mkdir(exist_ok=True, parents=True)
    state = folder / 'resume.pt'
    torch.manual_seed(seed)
    net = fit.Policy(out).cuda()
    if not latent:
        z = 150000 if stage in 'AB' else 50000
        src = old / f'z_{z}.pt' if seed == 42 else out / f'Z{seed}/Z{seed}_{z}.pt'
        source = data.load(src)
        net.load_state_dict(source, strict=True)
        assert all(torch.equal(v.cpu(), source[k]) for k,v in net.state_dict().items())
        print('transfer', src, fit.digest(net))
    train_data = data.Data(out, 'train')
    val = data.Data(out, 'val')
    rng_seed = seed*10 if latent else seed
    torch.manual_seed(rng_seed)
    gen = torch.Generator().manual_seed(rng_seed)
    # Only the body LR group differs. Both heads keep their original LR.
    opt = fit.optimizer(net, 'z' if latent else 'lap')
    if stage in 'BD':
        opt.param_groups[0]['peak'] = 1e-4
    assert not opt.state
    job = (name, seed, total, limit, opt.param_groups[0]['peak'])
    start = 0
    if state.exists():
        ck = data.load(state)
        assert ck['job'] == job
        fit.restore(ck, net, opt, gen)
        start = ck['step']
        del ck
    print('start', job, start, time.time(), fit.digest(net))
    before = net.img[0].weight.detach().clone()
    last, mark = start, time.monotonic()
    for i in range(start+1, limit+1):
        loss = fit.update(net, opt, train_data, latent, gen, i, total)
        if i in (1,limit) or i%500 == 0 or (pilot and i%50 == 0):
            torch.cuda.synchronize()
            now = time.monotonic()
            print(name,i,'loss',loss.item(),'it/s',round((i-last)/(now-mark),2),
                  'MiB',torch.cuda.max_memory_reserved()//2**20,'lr',*[g['lr'] for g in opt.param_groups])
            if name == 'A42' and i == 1:
                assert abs(loss.item()-0.298453688621521)<1e-5
            last,mark = i,now
        if i == limit or i%2500 == 0 or i == 1000:
            score = fit.validate(net,val,latent)
            assert math.isfinite(score) and not torch.equal(before,net.img[0].weight)
            print(name,i,'val',score)
            ck = dict(job=job, step=i, model=net.state_dict(),opt=opt.state_dict(),
                      gen=gen.get_state(),cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state())
            if i == limit or (latent and i == 50000) or (not latent and i%10000 == 0):
                path = folder / f'{name}_{i}.pt'
                save(ck['model'],path)
                assert all(torch.isfinite(v).all() for v in ck['model'].values())
                if name == 'A42' and (old/f'lap_{i}.pt').exists():
                    ref = data.load(old/f'lap_{i}.pt')
                    exact = all(torch.equal(v.cpu(),ref[k]) for k,v in ck['model'].items())
                    print('A42 replay',i,'exact',exact)
                print('saved',path,fit.digest(net))
            save(ck,state)
            if pilot and i == limit:
                expected = fit.update(net,opt,train_data,latent,gen,i+1,total)
                digest = fit.digest(net)
                fit.restore(data.load(state),net,opt,gen)
                actual = fit.update(net,opt,train_data,latent,gen,i+1,total)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                assert digest == fit.digest(net)
                print('resume verified',name,actual.item(),digest)
    final = data.load(folder / f'{name}_{limit}.pt')
    resumed = data.load(state)
    assert resumed['step'] == limit and all(torch.equal(v,resumed['model'][k]) for k,v in final.items())
    print('complete',name,limit,time.time())


if __name__ == '__main__':
    train(sys.argv[1], '--pilot' in sys.argv)
