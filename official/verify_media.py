"""Verify the primary camera against IPEC LFS and episode lengths."""

import hashlib
import json

import av

from fetch_ipec import jobs

lengths = {}
for path, _, sha in jobs:
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
    if not sha:
        continue
    root = path.parents[3]
    if root not in lengths:
        lines = (root / "meta/episodes.jsonl").read_text().splitlines()
        lengths[root] = {e["episode_index"]: e["length"] for e in map(json.loads, lines)}
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(path)
    with av.open(str(path)) as video:
        if video.streams.video[0].frames != lengths[root].pop(int(path.stem.split("_")[1])):
            raise ValueError(path)
if any(lengths.values()):
    raise ValueError("Missing episode videos")
print(sum(bool(sha) for _, _, sha in jobs), "videos OK")
