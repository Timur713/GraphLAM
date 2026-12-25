from pathlib import Path

root = Path("outputs/policy_v2_s42")
points = (1000, 5000, 10000, 20000, 40000, 60000, 80000)
plans = {
    "lap": (("z", 150000), ("lap", 80000)),
    "bc": (("bc", 80000),),
    "extended": (("extended", 230000),),
}
warmup = 5000
seed = 42
batch = 64
