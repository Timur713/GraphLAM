import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

meta = json.loads(Path("../manifests/sim_assets.json").read_text())
assert meta["sha"] == "8074e7a6375d438ce2191264222ae6635a49e80c"
base = (
    "https://huggingface.co/datasets/lerobot/libero-assets/resolve/"
    + meta["sha"]
    + "/"
)


def fetch(item):
    f = item["rfilename"]
    if f.startswith("."):
        return
    assert not Path(f).is_absolute() and ".." not in Path(f).parts
    p = Path("data/sim/libero/libero/assets") / f
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "120",
            base + quote(f),
            "-o",
            str(tmp),
        ],
        check=True,
    )
    assert tmp.stat().st_size > 0
    tmp.replace(p)


with ThreadPoolExecutor(8) as pool:
    for i, _ in enumerate(pool.map(fetch, meta["siblings"])):
        if i % 50 == 0:
            print(i)
print("complete")
