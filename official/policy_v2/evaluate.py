"""One inference process per MIG, CPU simulation over a bounded pool of workers."""

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import time
import traceback
from multiprocessing.connection import wait

import numpy as np
from config import root
from eval_libero_oneview import advance, create, horizon, render, reset


def simulator(pipe):
    # Mesa EGL uses CPU. Robosuite parses MIG UUIDs as integer EGL device IDs.
    import os

    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    try:
        while True:
            job = pipe.recv()
            if job is None:
                break
            suite, idx, starts, protocol = job
            limit = horizon[suite]
            for k in starts:
                seed = 42000 + 100 * idx + k
                env, lang, states = create(suite, idx, seed)
                try:
                    if protocol == "val":
                        states = np.load(root / "starts" / f"{suite}_{idx}.npy")
                    random.seed(seed)
                    reset(env, None if protocol == "pilot" else states[k], seed)
                    initial = env.get_sim_state()
                    specified = (
                        initial if protocol == "pilot" else np.asarray(states[k])
                    )
                    init = hashlib.sha256(specified.tobytes()).hexdigest()
                    settled = hashlib.sha256(initial.tobytes()).hexdigest()
                    n = 0
                    while n < limit:
                        pipe.send(("query", lang, render(env)))
                        steps, done = advance(env, pipe.recv()[: limit - n])
                        n += steps
                        if done:
                            break
                    pipe.send(
                        (
                            "episode",
                            dict(
                                suite=suite,
                                task=idx,
                                start=k,
                                init=init,
                                settled=settled,
                                steps=n,
                                success=done,
                            ),
                        )
                    )
                finally:
                    env.close()
            pipe.send(("ready",))
    except EOFError:
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))


def run(args):
    from features import AutoModel, resize, vision
    from fit import Policy, torch
    from data import load, invert, cache

    out = root / ("pilot" if args.protocol == "pilot" else "run")
    folder = out / args.ckpt.split("_")[0]
    dest = folder / (args.ckpt + "_" + args.protocol + ".jsonl")
    completed = {}
    if dest.exists():
        for line in dest.read_text().splitlines():
            item = json.loads(line)
            key = item["suite"], item["task"], item["start"]
            assert key not in completed
            completed[key] = item
    count = {"pilot": 1, "val": 5, "test": 50}[args.protocol]
    if len(completed) == count * (4 if args.protocol == "pilot" else 40):
        print("already complete", dest)
        return
    jobs = []
    for i in range(1 if args.protocol == "pilot" else 10):
        for suite in ("10", "spatial", "object", "goal"):
            todo = [k for k in range(count) if (suite, i, k) not in completed]
            if todo:
                jobs.append((suite, i, todo, args.protocol))
    jobs = iter(jobs)
    ctx = mp.get_context("fork")
    workers = {}
    for _ in range(args.workers):
        a, b = ctx.Pipe()
        p = ctx.Process(target=simulator, args=(b,), daemon=True)
        p.start()
        b.close()
        workers[a] = p

    def new_job(pipe):
        job = next(jobs, None)
        pipe.send(job)
        if job is None:
            active.remove(pipe)

    active = set(workers)
    start = time.monotonic()
    nsteps = 0
    try:
        for pipe in workers:
            new_job(pipe)
        lang = {k: v.cuda() for k, v in load(cache / "language.pt").items()}
        stats = load(out / "stats.pt")
        lo, hi = stats["lo"].cuda(), stats["hi"].cuda()
        model = Policy(out)
        model.load_state_dict(load(folder / (args.ckpt + ".pt")))
        model.cuda().eval()
        dino = (
            AutoModel.from_pretrained("data/dinov2-base")
            .eval()
            .to("cuda", torch.bfloat16)
        )
        reference = {}
        if args.protocol == "val":
            reference = json.loads((root / "starts" / "settled.json").read_text())
        if args.protocol == "test":
            # Compare only simulator state hashes, never read outcomes for model selection.
            import csv
            with open("../results/test.csv") as f:
                for r in csv.DictReader(f):
                    key = r["suite"], int(r["task"]), int(r["start"])
                    reference[key] = r["init"], r["settled"]
            assert len(reference) == 2000
        with dest.open("a", buffering=1) as log, torch.inference_mode():
            while active:
                ready = wait(active, timeout=150)
                if not ready:
                    raise TimeoutError("no response from simulator")
                batch = []
                for pipe in ready:
                    msg = pipe.recv()
                    if msg[0] == "error":
                        raise RuntimeError(msg[1])
                    if msg[0] == "ready":
                        new_job(pipe)
                    if msg[0] == "episode":
                        r = msg[1]
                        key = r["suite"], r["task"], r["start"]
                        assert key not in completed
                        if args.protocol == "val":
                            assert (
                                r["settled"] == reference[f"{key[0]}_{key[1]}"][key[2]]
                            ), key
                        if args.protocol == "test":
                            assert (r["init"], r["settled"]) == reference[key], key
                        completed[key] = r
                        log.write(json.dumps(r) + "\n")
                        nsteps += r["steps"]
                        if len(completed) % 20 == 0 or args.protocol == "pilot":
                            print(
                                args.ckpt,
                                len(completed),
                                sum(x["success"] for x in completed.values()),
                                "fps",
                                round(nsteps / (time.monotonic() - start), 1),
                            )
                    if msg[0] == "query":
                        batch.append((pipe, msg[1], msg[2]))
                if batch:
                    rgb = torch.from_numpy(np.stack([v for _, _, v in batch])).cuda()
                    with torch.autocast("cuda", torch.bfloat16):
                        pred = model(
                            vision(dino, resize(rgb)),
                            torch.stack([lang[t] for _, t, _ in batch]),
                        )
                    actions = invert(pred, lo, hi).cpu().numpy()
                    assert np.isfinite(actions).all()
                    for (pipe, _, _), chunk in zip(batch, actions):
                        pipe.send(chunk)
    finally:
        for p in workers.values():
            p.join(1)
            if p.is_alive():
                p.terminate()
    assert len(completed) == count * (4 if args.protocol == "pilot" else 40)
    print(
        "complete",
        args.ckpt,
        args.protocol,
        len(completed),
        {
            s: np.mean(
                [r["success"] for r in completed.values() if r["suite"] == s]
            ).item()
            for s in horizon
        },
        "MiB",
        torch.cuda.max_memory_reserved() // 2**20,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("protocol", choices=["pilot", "val", "test"])
    p.add_argument("--workers", type=int, default=5)
    run(p.parse_args())
