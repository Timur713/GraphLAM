"""Freeze five validation starts per task and verify exact replay in fresh environments."""

import hashlib
import os
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
import json
import random
from multiprocessing import get_context
import numpy as np
from config import root
from eval_libero_oneview import create, horizon, render, reset


def audit(job):
    suite, idx = job
    env, lang, states = create(suite, idx)
    path = root / "starts" / f"{suite}_{idx}.npy"
    try:
        assert len(states) >= 50
        if not path.exists():
            starts = []
            for k in range(5):
                seed = 42000 + 100 * idx + k
                random.seed(seed)
                env.seed(seed)
                env.reset()
                starts.append(env.get_sim_state().copy())
            with path.with_suffix(".part").open("wb") as stream:
                np.save(stream, starts)
            path.with_suffix(".part").replace(path)
        starts = np.load(path)
        assert len(starts) == 5
        for k, x in enumerate(starts):
            assert all(not np.allclose(x, y) for y in [*starts[:k], *states]), (
                suite,
                idx,
                k,
            )
    finally:
        env.close()
    hashes = []
    for k, state in enumerate(starts):
        seed = 42000 + 100 * idx + k
        for trial in range(2):
            env, _, _ = create(suite, idx, seed)
            try:
                random.seed(seed)
                reset(env, state, seed)
                settled = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
                if not trial:
                    hashes.append(settled)
                    im = render(env)
                    assert im.shape == (256, 256, 3) and np.std(im) > 5
                else:
                    assert settled == hashes[-1], (suite, idx, k)
            finally:
                env.close()
    print("verified", suite, idx, lang)
    return f"{suite}_{idx}", hashes


if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool:
        result = dict(pool.imap(audit, [(s, i) for s in horizon for i in range(10)]))
    assert len(result) == 40
    (root / "starts" / "settled.json").write_text(json.dumps(result, sort_keys=True))
    print("verified 200 validation starts")
