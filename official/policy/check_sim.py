"""Generate separate validation starts once, check replay against every task."""

import random
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from eval_libero_oneview import create, horizon, render, reset


def audit(job):
    suite, idx = job
    env, lang, states = create(suite, idx)
    try:
        assert len(states) >= 50
        p = Path("outputs/policy42") / f"init_{suite}_{idx}.npy"
        if not p.exists():
            starts = []
            for k in range(2):
                seed = 42000 + 100 * idx + k
                random.seed(seed)
                env.seed(seed)
                env.reset()
                starts.append(env.get_sim_state().copy())
            assert not np.allclose(*starts)
            assert all(not np.allclose(x, y) for x in starts for y in states)
            np.save(p, starts)
        starts = np.load(p)
        observed = []
        for state in [starts[0], starts[0], starts[1], states[0]]:
            seed = 42000 + 100 * idx
            env.close()
            env, _, _ = create(suite, idx, seed)
            random.seed(seed)
            reset(env, state, seed)
            observed.append(env.get_sim_state().copy())
            im = render(env)
            assert im.shape == (256, 256, 3) and np.std(im) > 5
        return (
            suite,
            idx,
            lang,
            np.max(np.abs(observed[0] - observed[1])).item(),
            not np.allclose(observed[2], observed[3]),
        )
    finally:
        env.close()


if __name__ == "__main__":
    with get_context("fork").Pool(4) as pool:
        result = list(pool.imap(audit, [(s, i) for s in horizon for i in range(10)]))
    for row in result:
        print(row)
    assert all(r[-1] and r[-2] == 0 for r in result)
