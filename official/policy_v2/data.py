"""Episode-safe action chunks. Statistics are always fitted on train only."""

import json
from pathlib import Path
import pyarrow.parquet as pq
import torch
from features import cache, episodes, save
from config import root


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def packed(out, part):
    temp = Path("/tmp") / ("lam-" + root.name) / out.name
    temp.mkdir(parents=True, mode=0o700, exist_ok=True)
    return temp / (part + ".bin")


def commands(a, left, lo, hi):
    u = a.clone()
    u[:, :6] = ((a[:, :6] - lo) * 2 / (hi - lo) - 1).clamp(-1, 1)
    # LIBERO modality.json omits absolute, default True for every channel.
    idx = torch.arange(len(a))[:, None] + torch.minimum(
        torch.arange(8), left[:, None] - 1
    )
    return u[idx]


def invert(u, lo, hi):
    a = u.float().clamp(-1, 1)
    a[..., :6] = (a[..., :6] + 1) * 0.5 * (hi - lo) + lo
    a[..., 6] = (a[..., 6] >= 0.5).float()
    return a


def prepare(out, pilot=False):
    lang = load(cache / "language.pt")
    rows = list(episodes())
    assert len(rows) == 1354 and len(lang) == 40
    if pilot:
        rows = rows[:6]
    for part in ("train", "val"):
        subset = [r for r in rows if r[0] == part]
        if not subset:
            continue
        n = sum(r[3] for r in subset)
        if not pilot:
            assert (len(subset), n) == {"train": (1214, 196120), "val": (140, 22274)}[
                part
            ]
        path = packed(out, part)
        x = torch.from_file(
            str(path), shared=True, size=n * 64 * 768, dtype=torch.bfloat16
        ).view(n, 64, 768)
        a, z = torch.empty(n, 7), torch.empty(n, 64)
        ids, left = torch.empty(n, dtype=torch.long), torch.empty(n, dtype=torch.long)
        off = 0
        for k, (_, name, task, length, d, f) in enumerate(subset):
            if k == 0 or subset[k - 1][4] != d:
                meta = json.loads((d / "meta/modality.json").read_text())["action"]
                assert all(
                    meta[key].get("absolute", True) and meta[key]["start"] == j
                    for j, key in enumerate(
                        ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
                    )
                )
            end = off + length
            im = load(cache / (name + "x.pt"))
            assert im.shape == (length, 64, 768) and im.isfinite().all()
            x[off:end] = im
            ids[off:end] = list(lang).index(task)
            left[off:end] = torch.arange(length, 0, -1)
            raw = pq.read_table(
                d / "data/chunk-000" / (f + ".parquet"),
                columns=["action", "frame_index"],
            )
            assert raw["frame_index"].to_pylist() == list(range(length))
            a[off:end] = torch.tensor(raw["action"].to_pylist())
            labels = load(root / "features" / (name + ".pt"))
            assert labels.shape == (length, 64)
            z[off:end] = labels
            off = end
            if k % 200 == 0:
                print("pack", part, k, end)
        del x
        assert off == n and a.isfinite().all() and z.isfinite().all()
        assert a[:, 6].unique().tolist() == [0.0, 1.0]
        if part == "train":
            q1, q9 = torch.quantile(z, torch.tensor([0.01, 0.99]), dim=0)
            lo, hi = a[:, :6].amin(0), a[:, :6].amax(0)
            assert (hi > lo).all() and (q9 > q1).all()
            save(dict(q01=q1, q99=q9, lo=lo, hi=hi), out / "stats.pt")
        print(
            "packed",
            part,
            n,
            "clipped future",
            int((left <= 3).sum()),
            "padded chunks",
            int((left < 8).sum()),
            "min/max",
            lo,
            hi,
        )
        save(
            dict(a=a, z=z, left=left, ids=ids, lang=torch.stack(list(lang.values()))),
            out / (part + ".pt"),
        )


class Data:
    def __init__(self, out, part):
        d = load(out / (part + ".pt"))
        self.ids, self.lang = d["ids"], d["lang"]
        self.x = torch.from_file(
            str(packed(out, part)), size=len(self.ids) * 64 * 768, dtype=torch.bfloat16
        ).view(-1, 64, 768)
        stat = load(out / "stats.pt")
        self.z = ((d["z"] - stat["q01"]) / (stat["q99"] - stat["q01"]) * 2 - 1).clamp(
            -1, 1
        )
        self.a = commands(d["a"], d["left"], stat["lo"], stat["hi"])

    def batch(self, latent, idx):
        return tuple(
            v.cuda(non_blocking=True)
            for v in (
                self.x.index_select(0, idx),
                self.lang[self.ids[idx]],
                (self.z if latent else self.a)[idx],
            )
        )
