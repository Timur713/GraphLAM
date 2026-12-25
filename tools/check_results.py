"""Recompute the reported metrics with Python's standard library. Run without -O."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

if not __debug__:
    raise RuntimeError("Run without -O to keep integrity checks enabled")

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("spatial", "object", "goal", "10")


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read(split, count):
    with (ROOT / "results" / f"{split}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["suite"], int(r["task"]), int(r["start"])) for r in rows}
    assert len(rows) == len(keys) == 40 * count
    assert keys == {(s, t, i) for s in SUITES for t in range(10) for i in range(count)}
    for r in rows:
        for field in ("init", "settled"):
            assert len(bytes.fromhex(r[field])) == 32
        assert set(list(r.values())[5:]) <= {"0", "1"}
    return rows


def wins(rows, key, suite=None):
    return sum(int(r[key]) for r in rows if suite is None or r["suite"] == suite)


def main():
    episodes = load("manifests/episodes.json")
    for s in SUITES:
        ids = [i for part in ("train", "val", "test") for i in episodes[f"{part}/{s}"]]
        assert sorted(ids) == list(range(len(ids)))
    sizes = [sum(len(episodes[f"{p}/{s}"]) for s in SUITES) for p in ("train", "val", "test")]
    assert sizes == [1214, 140, 339]
    print("Train / validation / test demonstrations:", *sizes)
    report = load("results/lap.json")
    bc = load("results/bc.json")
    val = read("val", 5)
    assert [r["seed"] for r in report["results"]] == [42, 43, 44]
    choices = []
    for r in report["results"]:
        seed = r["seed"]
        configs = "ABCD" if seed == 42 else choices[0][0]
        assert set(r["curves"]) == {c + str(seed) for c in configs}
        candidates = []
        for c in configs:
            name = c + str(seed)
            for step in range(10000, 80001, 10000):
                score = wins(val, f"{name}_{step}")
                assert r["curves"][name][str(step)] == score
                candidates.append((-score, step, 150000 if c in "AB" else 50000,
                                   1e-5 if c in "AC" else 1e-4, name))
        neg, step, z, lr, name = min(candidates)
        assert [r[k] for k in ("config", "step", "z", "lr", "wins", "n")] == [
            name[0], step, z, lr, -neg, len(val)]
        choices.append(name)
        print(f"Validation {name} @ {step}: {-neg}/200")
    for step in (1000, 5000, 10000, 20000, 40000, 60000, 80000):
        assert wins(val, f"BC42_{step}") == bc[f"bc_{step}_val"]["successes"]

    test = read("test", 50)
    for field in ("init", "settled"):
        assert not {r[field] for r in val} & {r[field] for r in test}
    scores, suites = [], []
    for name, row in zip(choices, report["results"]):
        n = wins(test, name)
        by_suite = [wins(test, name, s) / 500 for s in SUITES]
        assert n == row["test_wins"]
        assert by_suite == [row["suites"][s] for s in SUITES]
        scores.append(n / len(test))
        suites.append(by_suite)
        print(f"Test {name}: {n}/2000 ({scores[-1]:.2%})")
    assert mean(scores) == report["mean"] and stdev(scores) == report["sample_sd"]
    ctrl = bc["bc_80000_test"]
    direct = wins(test, "BC42") / len(test)
    assert wins(test, "BC42") == ctrl["successes"] and direct == ctrl["mean"]
    assert all(wins(test, "BC42", s) / 500 == ctrl[s] for s in SUITES)
    print("Suite       LAP       BC")
    for s, col in zip(SUITES, zip(*suites)):
        print(f"{s:9s} {mean(col):7.2%}  {ctrl[s]:7.2%}")
    print(f"LAP {mean(scores):.2%}, sample SD {100*stdev(scores):.2f} pp")
    print(f"Direct BC {direct:.2%}, gap {100*(direct-mean(scores)):+.2f} pp")


if __name__ == "__main__":
    main()
