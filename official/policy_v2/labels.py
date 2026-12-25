"""Frozen IDM labels. The v1 RGB/text cache remains read-only."""

import sys
import time
import torch
from config import root
from features import Videos, encoder, episodes, resize, save

dest = root / "features"


@torch.inference_mode()
def extract(shard, pilot):
    rows = list(episodes())
    if pilot:
        rows = rows[:6]
    rows = [r for r in rows[shard::2] if not (dest / (r[1] + ".pt")).exists()]
    if not rows:
        print("labels already present", shard)
        return
    model = encoder()
    loader = torch.utils.data.DataLoader(
        Videos(rows), batch_size=None, num_workers=3, pin_memory=True
    )
    t0 = time.monotonic()
    count = 0
    for i, (name, rgb) in enumerate(loader, 1):
        n = len(rgb)
        outputs = []
        with torch.autocast("cuda", torch.bfloat16):
            for j in range(0, n, 32):
                stop = min(n, j + 32)
                x = resize(rgb[j : stop + 3].cuda(non_blocking=True))
                idx = torch.arange(stop - j, device="cuda")
                pair = torch.stack([x[idx], x[(idx + 3).clamp_max(len(x) - 1)]], 1)
                pair = pair.permute(0, 1, 3, 4, 2).contiguous()
                outputs.append(
                    model.encode_latent_action({"videos": pair}).reshape(-1, 64).cpu()
                )
            val = torch.cat(outputs)
            assert val.shape == (n, 64) and val.isfinite().all()
            if pilot:
                # Independent full-episode indexing with a different batch shape.
                idx = torch.tensor([0, 29, 30, 31, 32, n - 4, n - 3, n - 2, n - 1])
                img = resize(
                    rgb[torch.stack([idx, (idx + 3).clamp_max(n - 1)], 1)]
                    .flatten(0, 1)
                    .cuda()
                )
                pair = img.view(-1, 2, 3, 224, 224).permute(0, 1, 3, 4, 2).contiguous()
                online = (
                    model.encode_latent_action({"videos": pair}).reshape(-1, 64).cpu()
                )
                torch.testing.assert_close(val[idx], online, rtol=0.01, atol=0.01)
                print("online max diff", name, (val[idx] - online).abs().max().item())
        path = dest / (name + ".pt")
        save(val, path)
        if pilot:
            assert torch.equal(torch.load(path, weights_only=True), val)
        count += n
        if i <= 3 or i % 25 == 0 or i == len(rows):
            print(
                "labels",
                shard,
                i,
                len(rows),
                name,
                count,
                "fps",
                round(count / (time.monotonic() - t0), 2),
                "MiB",
                torch.cuda.max_memory_reserved() // 2**20,
            )
    print("complete labels", shard, count)


if __name__ == "__main__":
    extract(int(sys.argv[1]), "--pilot" in sys.argv)
