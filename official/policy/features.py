"""Run from official/ after source policy/runtime.sh. Atomic per-episode caches."""

import json
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

root = Path("outputs/policy42")
cache = root / "features"
weights = Path("outputs/rgb42_r2/checkpoints/steps_40000_pytorch_model.pt")


def save(obj, p):
    tmp = p.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(p)


def episodes():
    split = json.load(open("split/rgb/episodes.json"))
    for part in ("train", "val"):
        for suite in ("spatial", "goal", "object", "10"):
            d = next(Path("data").glob("libero_" + suite + "_no*"))
            ids = set(split[part + "/" + suite])
            for row in map(json.loads, open(d / "meta/episodes.jsonl")):
                i = row["episode_index"]
                if i in ids:
                    yield (
                        part,
                        suite + "_" + str(i),
                        row["tasks"][0],
                        row["length"],
                        d,
                        f"episode_{i:06}",
                    )


def decode(d, f):
    with av.open(
        str(d / "videos/chunk-000/observation.images.image" / (f + ".mp4"))
    ) as v:
        v.streams.video[0].thread_count = 2
        return torch.from_numpy(
            np.stack([x.to_ndarray(format="rgb24") for x in v.decode(video=0)])
        )


def resize(rgb):
    return F.interpolate(
        rgb.permute(0, 3, 1, 2).float() / 255,
        224,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp_(0, 1)


def vision(model, x):
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    h = model(x).last_hidden_state[:, 1:]
    return (
        F.avg_pool2d(h.transpose(1, 2).reshape(-1, 768, 16, 16), 2)
        .flatten(2)
        .transpose(1, 2)
        .contiguous()
        .bfloat16()
    )


def encoder():
    import yaml
    from starVLA.model.modules.lam_pkg.modules.lam import LatentActionModel_Ae

    c = yaml.safe_load(Path("../manifests/architecture.yaml").read_text())["framework"]["lam"]
    m = LatentActionModel_Ae(
        in_dim=3,
        **{
            k: c[k]
            for k in (
                "model_dim",
                "latent_dim",
                "patch_size",
                "enc_blocks",
                "dec_blocks",
                "num_heads",
                "dropout",
                "lambda_l1",
            )
        },
    )
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    m.load_state_dict(
        {k.removeprefix("lam."): v for k, v in state.items()}, assign=True
    )
    return m.to(device="cuda", dtype=torch.bfloat16).eval()


@torch.inference_mode()
def language():
    path = "data/all-MiniLM-L6-v2"
    texts = sorted(set(e[2] for e in episodes()))
    assert len(texts) == 40
    inp = AutoTokenizer.from_pretrained(path)(texts, padding=True, return_tensors="pt")
    h = AutoModel.from_pretrained(path).eval()(**inp).last_hidden_state
    mask = inp.attention_mask.unsqueeze(-1)
    emb = F.normalize((h * mask).sum(1) / mask.sum(1))
    assert emb.shape == (40, 384) and emb.isfinite().all()
    save(dict(zip(texts, emb.unbind())), cache / "language.pt")


class Videos(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, name, _, n, d, f = self.items[i]
        x = decode(d, f)
        assert len(x) == n
        return name, x


@torch.inference_mode()
def extract(mode, limit):
    cache.mkdir(parents=True, exist_ok=True)
    if mode == "x":
        language()
        m = (
            AutoModel.from_pretrained("data/dinov2-base")
            .eval()
            .to("cuda", torch.bfloat16)
        )
    else:
        assert mode == "z"
        m = encoder()
    pending = [
        e
        for i, e in enumerate(episodes())
        if (mode == "x" or i % 5 in map(int, os.getenv("SHARD", "01234")))
        and not (cache / (e[1] + mode + ".pt")).exists()
    ]
    loader = torch.utils.data.DataLoader(
        Videos(pending[:limit]), batch_size=None, num_workers=3, pin_memory=True
    )
    start = time.monotonic()
    count = 0
    for i, (name, rgb) in enumerate(loader, 1):
        out = []
        for j in range(0, len(rgb) - (mode == "z"), 32):
            x = resize(rgb[j : j + 32 + (mode == "z")].cuda(non_blocking=True))
            with torch.autocast("cuda", torch.bfloat16):
                if mode == "x":
                    y = vision(m, x)
                else:
                    pair = (
                        torch.stack([x[:-1], x[1:]], 1)
                        .permute(0, 1, 3, 4, 2)
                        .contiguous()
                    )
                    y = m.encode_latent_action({"videos": pair}).reshape(len(pair), 64)
            out.append(y.cpu())
        val = torch.cat(out)
        assert (
            val.shape == ((len(rgb), 64, 768) if mode == "x" else (len(rgb) - 1, 64))
            and val.isfinite().all()
        )
        save(val, cache / (name + mode + ".pt"))
        count += len(val)
        if i <= 3 or i % 25 == 0 or i == len(loader):
            dt = time.monotonic() - start
            print(
                mode,
                i,
                len(loader),
                name,
                count,
                round(dt, 2),
                "fps",
                round(count / dt, 1),
                "peakMiB",
                torch.cuda.max_memory_reserved() // 2**20,
            )
    print("complete", mode, count)


if __name__ == "__main__":
    extract(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
