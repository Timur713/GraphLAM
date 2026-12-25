"""Restore missing LIBERO files on JH from the pinned IPEC manifests."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

mirror = "https://huggingface.co/datasets"
jobs = []
for suite in ("10", "goal", "object", "spatial"):
    meta = json.loads(Path(f"../manifests/{suite}.json").read_text())
    root = Path("data") / Path(meta["id"]).name
    url = f"{mirror}/{meta['id']}/resolve/{meta['sha']}"
    for name in [*meta["files"], *meta["videos"]]:
        jobs.append((root / name, f"{url}/{name}", meta["videos"].get(name)))


def fetch(job):
    path, url, sha = job
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    urls = [url]
    if sha and "libero_spatial" in url and path.stem in ("episode_000187", "episode_000194"):
        # Two broken mirror entries. Accept a copy only if its IPEC LFS hash matches.
        urls.append(f"{mirror}/ML-GOD/{path.parts[1]}/resolve/main/{'/'.join(path.parts[2:])}")
    for source in urls:
        r = subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "90", source],
            stdout=subprocess.PIPE,
            check=False,
        )
        if (
            r.returncode == 0
            and r.stdout
            and (not sha or hashlib.sha256(r.stdout).hexdigest() == sha)
        ):
            part = path.with_suffix(path.suffix + ".part")
            part.write_bytes(r.stdout)
            part.replace(path)
            return
    raise RuntimeError(f"Could not restore {path}")


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, jobs))
    print(len(jobs), "files present")
