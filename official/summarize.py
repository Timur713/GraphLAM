"""Recompute the four Stage I metrics from an official 1000-step eval."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import mean_squared_error, structural_similarity


def read_eval(tag):
    log = Path("logs", tag + ".log").read_text(errors="replace")
    _, marker, last = log.rpartition("Step 1000, Loss:")
    if not marker or "Training complete." not in last:
        raise ValueError("Missing final evaluation or completed run")
    values = dict(re.findall(r"'(\w+)':([0-9.eE+-]+)", re.sub(r"\s", "", last)))
    scores = {
        "linear": float(values["eval_linear_latent_action_mean_mse"]),
        "mlp": float(values["eval_mlp_latent_action_mean_mse"]),
        "ssim": float(values["ssim"]),
        "mse_loss": float(values["mse_loss"]),
    }
    folder = Path("outputs", tag, "visualization")
    images = sorted(folder.glob("step_*.png"))
    if len(images) != 640:
        raise ValueError(f"Expected 640 triplets, found {len(images)}")
    pairs = []
    for path in images:
        with Image.open(path) as image:
            current, target, recon = np.split(np.asarray(image.convert("RGB")), 3, axis=1)
        for source in (current, recon):
            pairs.append(
                (
                    mean_squared_error(source, target),
                    structural_similarity(source, target, channel_axis=-1, data_range=255),
                )
            )
    (m0, s0), (m1, s1) = np.asarray(pairs).reshape(-1, 2, 2).mean(axis=0)
    scores.update(
        triplets=len(images),
        mse_copy=m0,
        mse_recon=m1,
        ssim_copy=s0,
        ssim_recon=s1,
        mse_gain=1 - m1 / m0,
        ssim_gain=(s1 - s0) / (1 - s0),
    )
    return scores


if __name__ == "__main__":
    print(json.dumps(read_eval(sys.argv[1]), indent=2, allow_nan=False))
