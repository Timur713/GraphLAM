"""Summarize paired rollouts; reject unmatched starts or incomplete comparisons."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

out = Path("outputs/policy42") / sys.argv[1]


def read(path):
    d = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["suite"], r["task"], r["start"])
        assert key not in d
        d[key] = r
    return d


data = {p.stem: read(p) for p in sorted(out.glob("*.jsonl"))}
report = {}
# On a resumed queue a later evaluation may still be incomplete.
for key in list(data):
    target = {"test": 2000, "val": 80, "pilot": 4}[key.split("_")[-1]]
    if len(data[key]) < target:
        print("partial", key, len(data[key]), target)
        del data[key]
for key, d in data.items():
    expected = {"test": 2000, "val": 80, "pilot": 4}[key.split("_")[-1]]
    assert len(d) == expected
    counts = Counter(r["suite"] for r in d.values())
    assert len(counts) == 4 and set(counts.values()) == {expected // 4}
    report[key] = {
        s: np.mean([r["success"] for r in d.values() if r["suite"] == s]).item()
        for s in counts
    }
    report[key]["mean"] = float(np.mean(list(report[key].values())))
    print(key, report[key])
for key, d in data.items():
    if not key.startswith("lap_"):
        continue
    control = "bc_300_pilot" if key == "lap_150_pilot" else key.replace("lap_", "bc_")
    for other in [control] + (["bc_100000_test"] if key == "lap_50000_test" else []):
        if other not in data:
            continue
        ref = data[other]
        assert d.keys() == ref.keys() and all(
            ref[k]["init"] == v["init"] for k, v in d.items()
        )
        changes = sum(ref[k].get("settled") != v.get("settled") for k, v in d.items())
        if changes:
            print("post-warmup hash differences", key, other, changes)
        delta = np.array(
            [v["success"] * 1 - ref[k]["success"] for k, v in sorted(d.items())]
        ).reshape(4, -1)
        rng = np.random.default_rng(42)
        samples = np.array(
            [np.mean([rng.choice(row, len(row)) for row in delta]) for _ in range(2000)]
        )
        report[key + " minus " + other] = {
            "delta": delta.mean().item(),
            "post_warmup_differences": changes,
            "paired_start_ci": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
        print(key, other, report[key + " minus " + other])
(out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
