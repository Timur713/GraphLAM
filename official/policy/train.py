"""BAKU backbone, frozen cached features, What Matters LAP vs direct supervision."""

import argparse
import math
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from features import cache, episodes, root, save
from gpt import GPT, GPTConfig
from starVLA.model.modules.action_model.MLP_ActionHeader_ActionDecoder import (
    L1RegressionActionHead,
)
from torch import nn


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def packed(out, part):
    # Rebuildable on JH restart. Both policies mmap the same host-local features.
    if out.name == "pilot":
        return out / (part + ".bin")
    temp = Path("/tmp/lam-policy42")
    temp.mkdir(mode=0o700, exist_ok=True)
    return temp / (part + ".bin")


def prepare(out, pilot=False):
    lang = load(cache / "language.pt")
    rows = list(episodes())
    if pilot:
        rows = rows[:6]
    for part in ("train", "val"):
        subset = [r for r in rows if r[0] == part]
        if not subset:
            continue
        n = sum(r[3] for r in subset)
        path = packed(out, part)
        x = torch.from_file(
            str(path), shared=True, size=n * 64 * 768, dtype=torch.bfloat16
        ).view(n, 64, 768)
        a = torch.empty(n, 7)
        z = torch.zeros(n, 64)
        ids = torch.empty(n, dtype=torch.long)
        left = torch.empty_like(ids)
        off = 0
        for k, (_, name, task, length, d, f) in enumerate(subset):
            end = off + length
            im = load(cache / (name + "x.pt"))
            if im.shape != (length, 64, 768) or not im.isfinite().all():
                raise ValueError(name)
            x[off:end] = im
            ids[off:end] = list(lang).index(task)
            left[off:end] = torch.arange(length, 0, -1)
            raw = pq.read_table(
                d / "data/chunk-000" / (f + ".parquet"),
                columns=["action", "frame_index"],
            )
            assert raw["frame_index"].to_pylist() == list(range(length))
            a[off:end] = torch.tensor(raw["action"].to_pylist())
            zfile = cache / (name + "z.pt")
            while not zfile.is_file():
                if (
                    time.time()
                    - max(
                        Path("logs/cache42_" + i + ".log").stat().st_mtime for i in "01"
                    )
                    > 600
                ):
                    raise RuntimeError(f"stale cache writer, missing {zfile}")
                time.sleep(10)
            z[off : end - 1] = load(zfile).float()
            off = end
            if k % 200 == 0:
                print("pack", part, k, end)
        assert off == n and a.isfinite().all() and z.isfinite().all()
        assert torch.isin(a[:, 6], torch.tensor([0.0, 1.0])).all()
        if part == "train":
            q1, q9 = torch.quantile(z[left >= 2], torch.tensor([0.01, 0.99]), dim=0)
            lo, hi = torch.quantile(a, torch.tensor([0.01, 0.99]), dim=0)
            assert (hi > lo).all() and (q9 > q1).all()
            save(dict(q01=q1, q99=q9, lo=lo, hi=hi), out / "stats.pt")
        print("packed", part, n, int((left >= 2).sum()), int((left >= 8).sum()), lo, hi)
        save(
            dict(a=a, z=z, left=left, ids=ids, lang=torch.stack(list(lang.values()))),
            out / (part + ".pt"),
        )
        del x


class Data:
    def __init__(self, out, part):
        d = load(out / (part + ".pt"))
        self.ids = d["ids"]
        self.lang = d["lang"]
        self.x = torch.from_file(
            str(packed(out, part)), size=len(self.ids) * 64 * 768, dtype=torch.bfloat16
        ).view(-1, 64, 768)
        self.valid = [torch.where(d["left"] >= k)[0] for k in (8, 2)]
        stat = load(out / "stats.pt")
        self.z = ((d["z"] - stat["q01"]) / (stat["q99"] - stat["q01"]) * 2 - 1).clamp(
            -1, 1
        )
        self.a = (
            ((d["a"] - stat["lo"]) / (stat["hi"] - stat["lo"]) * 2 - 1)
            .clamp(-1, 1)
            .unfold(0, 8, 1)
            .transpose(1, 2)
        )

    def batch(self, latent, idx):
        i = self.valid[latent][idx]
        return tuple(
            v.cuda(non_blocking=True)
            for v in (
                self.x.index_select(0, i),
                self.lang[self.ids[i]],
                (self.z if latent else self.a)[i],
            )
        )


class Policy(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.img = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256))
        self.txt = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256))
        self.query = nn.Parameter(torch.randn(1, 1, 256))
        self.gpt = GPT(GPTConfig(block_size=66, n_layer=8, n_head=4, n_embd=256))
        self.offset = nn.Parameter(torch.randn(7, 256) * 0.02)
        self.head = L1RegressionActionHead(
            vae_stats_file=out / "stats.pt",
            input_dim=256,
            hidden_dim=512,
            action_dim=64,
            z_to_a_dim=7,
        )

    def forward(self, x, t, latent=False):
        tokens = torch.cat(
            [self.txt(t)[:, None], self.img(x), self.query.expand(len(t), -1, -1)], 1
        )
        h = self.gpt(tokens)[:, -1]
        if latent:
            return self.head.model(h)
        # Position zero is exactly the representation used in Stage II.
        return self.head.predict_action(h[:, None] + F.pad(self.offset, (0, 0, 1, 0)))


def update(model, opt, data, latent, gen, step, total):
    lr = 1e-4 * min(1.0, step / 500) * (0.55 + 0.45 * math.cos(math.pi * step / total))
    for group in opt.param_groups:
        group["lr"] = lr
    idx = torch.randint(len(data.valid[latent]), (64,), generator=gen)
    x, t, y = data.batch(latent, idx)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16):
        loss = F.l1_loss(model(x, t, latent), y)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.detach()


@torch.no_grad()
def validate(model, data, latent):
    model.eval()
    losses = []
    for idx in torch.linspace(0, len(data.valid[latent]) - 1, 2048).long().split(64):
        x, t, y = data.batch(latent, idx)
        with torch.autocast("cuda", torch.bfloat16):
            losses.append(F.l1_loss(model(x, t, latent), y))
    model.train()
    return torch.stack(losses).mean().item()


def fit(out, branch, steps, pilot):
    torch.manual_seed(42)
    model = Policy(out).cuda()
    print(branch, "parameters", sum(p.numel() for p in model.parameters()))
    train = Data(out, "train")
    val = None if pilot else Data(out, "val")
    state = out / (branch + "_resume.pt")
    resume = load(state) if state.exists() else None
    if resume:
        assert resume["steps"] == steps
        model.load_state_dict(resume["model"])
    stages = [("z", steps), ("lap", steps)] if branch == "rgb" else [("bc", 2 * steps)]
    for stage, total in stages:
        if resume and resume["stage"] != stage:
            continue
        latent = stage == "z"
        gen = torch.Generator().manual_seed(420 if latent else 42)
        torch.manual_seed(420 if latent else 42)
        opt = torch.optim.AdamW(
            model.parameters(), lr=1e-4, weight_decay=0.01, fused=True
        )
        start = 0
        if resume:
            opt.load_state_dict(resume["opt"])
            gen.set_state(resume["gen"])
            torch.cuda.set_rng_state(resume["cuda"])
            start = resume["step"]
            resume = None
        mark = time.monotonic()
        last = start
        before = model.img[0].weight.detach().clone()
        for step in range(start + 1, total + 1):
            loss = update(model, opt, train, latent, gen, (step - 1) % steps + 1, steps)
            if (
                step == 1
                or step % 500 == 0
                or step == total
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
                    flush=True,
                )
                mark = time.monotonic()
                last = step
            if step == total or step % 2500 == 0 or step in (1000, steps):
                if val:
                    print(stage, step, "val", validate(model, val, latent))
                assert not torch.equal(before, model.img[0].weight)
                ck = dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    gen=gen.get_state(),
                    cuda=torch.cuda.get_rng_state(),
                    step=step,
                    stage=stage,
                    steps=steps,
                )
                save(ck, state)
                if (
                    not latent and step in {1000, 5000, 10000, 20000, steps}
                ) or step == total:
                    save(model.state_dict(), out / f"{stage}_{step}.pt")
                if pilot and step == total:
                    expected = update(model, opt, train, latent, gen, step + 1, total)
                    saved = load(state)
                    model.load_state_dict(saved["model"])
                    opt.load_state_dict(saved["opt"])
                    gen.set_state(saved["gen"])
                    torch.cuda.set_rng_state(saved["cuda"])
                    actual = update(model, opt, train, latent, gen, step + 1, total)
                    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
                    print("resume verified", stage, actual.item())
        print("complete", stage, total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("branch", choices=["pack", "rgb", "bc"])
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = root / ("pilot" if args.pilot else "run")
    out.mkdir(parents=True, exist_ok=True)
    if args.branch == "pack":
        prepare(out, args.pilot)
    else:
        fit(out, args.branch, args.steps, args.pilot)
