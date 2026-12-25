"""Validate all rollout keys and paired starts before publishing success rates."""

import csv
import json
from itertools import product
import numpy as np
from config import points, root

out = root / "run"
suites = ("spatial", "object", "goal", "10")
limits = dict(spatial=220, object=280, goal=300, **{"10": 520})


def read(branch, step, protocol):
    f = out / branch / f"{branch}_{step}_{protocol}.jsonl"
    rows = {}
    for line in f.read_text().splitlines():
        r = json.loads(line)
        key = r["suite"], r["task"], r["start"]
        assert key not in rows and type(r["success"]) is bool
        assert 0 < r["steps"] <= limits[key[0]] and (
            r["success"] or r["steps"] == limits[key[0]]
        )
        rows[key] = r
    n = 5 if protocol == "val" else 50
    keys = list(product(suites, range(10), range(n)))
    assert rows.keys() == set(keys)
    starts = [(rows[k]["init"], rows[k]["settled"]) for k in keys]
    assert all(len(set(starts[j : j + n])) == n for j in range(0, len(keys), n))
    return starts, np.array([int(rows[k]["success"]) for k in keys]).reshape(4, 10, n)


def paired(a, b):
    delta = (a - b).reshape(4, -1)
    rng = np.random.default_rng(42)
    boot = [np.mean([rng.choice(row, len(row)) for row in delta]) for _ in range(2000)]
    tasks = (a - b).sum(-1)
    return dict(
        delta=delta.mean().item(),
        paired_start_ci=np.quantile(boot, [0.025, 0.975]).tolist(),
        task_wins_ties_losses=[
            int(k.sum()) for k in (tasks > 0, tasks == 0, tasks < 0)
        ],
        lap_only=int((delta > 0).sum()),
        bc_only=int((delta < 0).sum()),
    )


summary = {}
tests = []
initials = {}
for protocol in ("val", "test"):
    for branch in ("lap", "bc", "extended"):
        for step in (
            (230000,)
            if branch == "extended"
            else points
            if protocol == "val"
            else (80000,)
        ):
            starts, a = read(branch, step, protocol)
            assert initials.setdefault(protocol, starts) == starts
            key = f"{branch}_{step}_{protocol}"
            summary[key] = dict(
                zip(suites, a.mean((1, 2)).tolist()),
                mean=a.mean().item(),
                successes=int(a.sum()),
            )
            print(key, summary[key])
            if protocol == "test":
                tests.append(a)
assert not set(x[0] for x in initials["val"]) & set(x[0] for x in initials["test"])
for name, a in zip(("bc", "extended"), tests[1:]):
    summary["lap minus " + name] = paired(tests[0], a)
    print("lap minus", name, summary["lap minus " + name])
with (out / "test_by_task.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(["suite", "task_id", "lap_80000", "bc_80000", "extended_230000"])
    for i, s in enumerate(suites):
        for j in range(10):
            writer.writerow([s, j, *(a[i, j].sum() for a in tests)])
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
