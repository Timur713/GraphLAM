"""BAKU v2. One process and one optimizer per stage, atomic branch-local recovery."""

import hashlib
import math
import sys
import time
import torch
import torch.nn.functional as F
from torch import nn
from config import batch, plans, points, root, seed, warmup
from data import Data, load, prepare
from features import save
from gpt import GPT, GPTConfig
from starVLA.model.modules.action_model.MLP_ActionHeader_ActionDecoder import (
    L1RegressionActionHead,
)


class Policy(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.img = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256))
        self.txt = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256))
        self.query = nn.Parameter(torch.randn(1, 1, 256))
        self.gpt = GPT(GPTConfig(block_size=73, n_layer=8, n_head=4, n_embd=256))
        self.head = L1RegressionActionHead(
            vae_stats_file=out / "stats.pt",
            input_dim=256,
            hidden_dim=512,
            action_dim=64,
            z_to_a_dim=7,
        )

    def forward(self, x, t, latent=False):
        count = 1 if latent else 8
        tokens = torch.cat(
            [self.txt(t)[:, None], self.img(x), self.query.expand(len(t), count, -1)], 1
        )
        h = self.gpt(tokens)[:, -count:]
        return self.head.model(h[:, 0]) if latent else self.head.predict_action(h)


def schedule(step, total, peak, floor):
    if step <= warmup:
        return peak * (step / warmup)
    frac = (step - warmup) / (total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * frac))


def optimizer(model, stage):
    body = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    return torch.optim.AdamW(
        [
            dict(params=body, peak=1e-5 if stage == "lap" else 1e-4),
            dict(params=model.head.parameters(), peak=1e-4),
        ],
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        fused=True,
    )


def update(model, opt, data, latent, gen, step, total):
    for group in opt.param_groups:
        group["lr"] = schedule(step, total, group["peak"], 1e-5 if latent else 1e-6)
    idx = torch.randint(len(data.ids), (batch,), generator=gen)
    x, t, y = data.batch(latent, idx)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16):
        pred = model(x, t, latent)
        assert pred.shape == y.shape == ((batch, 64) if latent else (batch, 8, 7))
        loss = F.l1_loss(pred, y)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.detach()


@torch.no_grad()
def validate(model, data, latent):
    model.eval()
    losses = []
    for idx in torch.linspace(0, len(data.ids) - 1, 2048).long().split(batch):
        x, t, y = data.batch(latent, idx)
        with torch.autocast("cuda", torch.bfloat16):
            losses.append(F.l1_loss(model(x, t, latent), y))
    model.train()
    return torch.stack(losses).mean().item()


def restore(ck, model, opt, gen):
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    gen.set_state(ck["gen"])
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["cuda"])


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fit(out, branch, pilot):
    folder = out / branch
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = Policy(out).cuda()
    print(
        branch,
        "parameters",
        sum(p.numel() for p in model.parameters()),
        "init",
        digest(model),
    )
    train = Data(out, "train")
    val = None if pilot else Data(out, "val")
    state = folder / "resume.pt"
    resume = load(state) if state.exists() else None
    if resume:
        assert (resume["stage"], resume["total"]) in plans[branch] and resume[
            "seed"
        ] == seed
    for stage, total in plans[branch]:
        if resume and resume["stage"] != stage:
            continue
        latent = stage == "z"
        limit = 150 if pilot else total
        torch.manual_seed(seed * 10 if latent else seed)
        gen = torch.Generator().manual_seed(seed * 10 if latent else seed)
        opt = optimizer(model, stage)
        assert all(
            schedule(warmup, total, g["peak"], 1e-6) == g["peak"]
            for g in opt.param_groups
        )
        floor = 1e-5 if latent else 1e-6
        assert all(
            schedule(total, total, g["peak"], floor) == floor for g in opt.param_groups
        )
        start = 0
        if resume:
            restore(resume, model, opt, gen)
            start = resume["step"]
            resume = None
        if stage == "lap" and not start:
            zstate = load(folder / f"z_{150 if pilot else 150000}.pt")
            assert all(
                torch.equal(v.cpu(), zstate[k]) for k, v in model.state_dict().items()
            )
            assert not opt.state
            print("verified transfer, new AdamW")
        print(time.time(), stage, "start", start, "limit", limit, "total", total)
        mark = time.monotonic()
        last = start
        before = model.img[0].weight.detach().clone()
        if pilot:
            initial = {k: v.clone() for k, v in model.named_parameters()}
        for step in range(start + 1, limit + 1):
            loss = update(model, opt, train, latent, gen, step, total)
            if (
                step == 1
                or step % 500 == 0
                or step == limit
                or (pilot and step % 50 == 0)
            ):
                torch.cuda.synchronize()
                print(
                    stage,
                    step,
                    "loss",
                    loss.item(),
                    "it/s",
                    round((step - last) / (time.monotonic() - mark), 2),
                    "MiB",
                    torch.cuda.max_memory_reserved() // 2**20,
                    "lr",
                    *[g["lr"] for g in opt.param_groups],
                )
                mark, last = time.monotonic(), step
            if step == limit or step % 2500 == 0 or step == 1000:
                if val:
                    score = validate(model, val, latent)
                    assert math.isfinite(score)
                    print(stage, step, "val", score)
                assert not torch.equal(before, model.img[0].weight)
                ck = dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    gen=gen.get_state(),
                    cuda=torch.cuda.get_rng_state(),
                    cpu=torch.get_rng_state(),
                    step=step,
                    stage=stage,
                    total=total,
                    seed=seed,
                )
                export = (
                    step == limit
                    or (latent and step in (50000, 100000))
                    or (stage in ("bc", "lap") and step in points)
                )
                if export:
                    save(ck["model"], folder / f"{stage}_{step}.pt")
                save(ck, state)
                if pilot and step == limit:
                    for k, v in model.named_parameters():
                        if k.startswith("head.z_to_a_decoder.") and latent:
                            assert torch.equal(initial[k], v)
                        if k in (
                            "query",
                            "txt.0.weight",
                            "gpt.transformer.wpe.weight",
                            "head.model.fc2.weight",
                        ) or (not latent and k == "head.z_to_a_decoder.0.weight"):
                            assert not torch.equal(initial[k], v), k
                    expected = update(model, opt, train, latent, gen, step + 1, total)
                    fingerprint = digest(model)
                    saved = load(state)
                    opt = optimizer(model, stage)
                    restore(saved, model, opt, gen)
                    actual = update(model, opt, train, latent, gen, step + 1, total)
                    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
                    assert digest(model) == fingerprint
                    restore(load(state), model, opt, gen)
                    print("resume verified", stage, actual.item(), fingerprint)
        print(time.time(), "complete", stage, limit)


if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    out = root / ("pilot" if pilot else "run")
    if sys.argv[1] == "pack":
        prepare(out, pilot)
    else:
        fit(out, sys.argv[1], pilot)
