"""Time the published AE on resident LIBERO tensors. Run after sourcing runtime.sh."""

import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from starVLA.model.modules.lam_pkg.modules.lam import LatentActionModel_Ae

WARMUP, REPEATS = 15, 100


def measure(fn, data):
    for _ in range(WARMUP):
        fn(data)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(REPEATS + 1)]
    events[0].record()
    for stop in events[1:]:
        fn(data)
        stop.record()
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in itertools.pairwise(events)]
    return {
        "batch_ms_p50": np.median(times),
        "batch_ms_p95": np.percentile(times, 95),
        "pairs_per_second": 1000 * len(data["videos"]) / np.mean(times),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "batch_ms": times,
    }


@torch.inference_mode()
def main():
    cfg = yaml.safe_load(Path("../manifests/architecture.yaml").read_text())
    torch.manual_seed(cfg["seed"])
    c = cfg["framework"]["lam"]
    model = LatentActionModel_Ae(
        in_dim=c["image_channels"],
        model_dim=c["model_dim"],
        latent_dim=c["latent_dim"],
        patch_size=c["patch_size"],
        enc_blocks=c["enc_blocks"],
        dec_blocks=c["dec_blocks"],
        num_heads=c["num_heads"],
        dropout=c["dropout"],
        lambda_l1=c["lambda_l1"],
    )
    weights = torch.load(
        os.environ["WEIGHTS"], map_location="cpu", mmap=True, weights_only=True
    )
    model.load_state_dict(
        {k.removeprefix("lam."): v for k, v in weights.items()}, assign=True
    )
    # Include the non-persistent rotary caches, absent from the checkpoint.
    model.eval().to(device="cuda", dtype=torch.bfloat16)
    # The first two panels of each triplet are the two observed frames.
    paths = sorted(Path("outputs/before/visualization").glob("step_00000050_*.png"))
    pairs = []
    for path in paths:
        with Image.open(path) as image:
            pairs.append(np.split(np.asarray(image.convert("RGB")), 3, axis=1)[:2])
    videos = torch.from_numpy(np.asarray(pairs)).float().div_(255)
    assert videos.shape == (32, 2, 224, 224, 3)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": str(next(model.parameters()).dtype),
        "warmup": WARMUP,
        "repeats": REPEATS,
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for size in (1, 32):
            data = {"videos": videos[:size].cuda()}
            out = model(data, is_training=False)
            assert (
                torch.isfinite(out["recon"]).all()
                and torch.isfinite(out["z_rep"]).all()
            )
            torch.testing.assert_close(
                out["z_rep"], model.encode_latent_action(data), rtol=0, atol=0
            )
            del out
            report[size] = {
                "idm": measure(model.encode_latent_action, data),
                "idm_fdm": measure(lambda batch: model(batch, is_training=False), data),
            }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
