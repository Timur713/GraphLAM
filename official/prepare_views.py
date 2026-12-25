"""Organize unchanged IPEC files for the official loader, preserving episode IDs."""

import json
import shutil
import sys
from pathlib import Path

split = json.loads(Path("../manifests/split.json").read_text())["tasks"]
train = {episode for task in split.values() for episode in task["train"]}
test = {episode for task in split.values() for episode in task["test"]}
assert not train & test and train | test == set(range(1693))
base = Path("split")
parts = {"train": train, "test": test}
if sys.argv[1:] == ["--rgb"]:
    # The original seed-42 manifest already permutes episodes within each task.
    base /= "rgb"
    val = {i for task in split.values() for i in task["train"][:round(len(task["train"]) / 10)]}
    parts = {"train": train - val, "val": val, "test": test}
    for task in split.values():
        assert all(ids.intersection(task["train"] + task["test"]) for ids in parts.values())
offset = 0
manifest = {}
for name in ["10", "goal", "object", "spatial"]:
    root = Path("data") / f"libero_{name}_no_noops_1.0.0_lerobot"
    meta = root / "meta"
    if not (meta / "modality.json").exists():
        shutil.copyfile("LAM/examples/LIBERO/train_files/modality.json", meta / "modality.json")
    eps = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    info = json.loads((meta / "info.json").read_text())
    assert len(eps) == info["total_episodes"]
    for sub, ids in parts.items():
        view = base / sub / root.name
        out = view / "meta"
        out.mkdir(parents=True, exist_ok=True)
        keep = {i for i in range(len(eps)) if i + offset in ids}
        manifest[sub + "/" + name] = sorted(keep)
        for key in ["modality.json", "tasks.jsonl"]:
            shutil.copyfile(meta / key, out / key)
        for key in ["episodes.jsonl", "episodes_stats.jsonl"]:
            lines = (meta / key).read_text().splitlines()
            (out / key).write_text(
                "".join(l + "\n" for l in lines if json.loads(l)["episode_index"] in keep)
            )
        count = sum(eps[i]["length"] for i in keep)
        (out / "info.json").write_text(
            json.dumps(
                {
                    **info,
                    "total_episodes": len(keep),
                    "total_frames": count,
                    "total_videos": len(keep),
                    "splits": {sub: sorted(keep)},
                },
                indent=2,
            )
        )
        for i in keep:
            for pat in ("video_path", "data_path"):
                path = info[pat].format(
                    episode_chunk=i // 1000, episode_index=i, video_key="observation.images.image"
                )
                f = view / path
                assert (root / path).is_file()
                f.parent.mkdir(exist_ok=True, parents=True)
                if not f.exists():
                    f.symlink_to((root / path).resolve())
        print(sub, name, len(keep), count, flush=True)
    offset += len(eps)
assert offset == 1693
(base / "episodes.json").write_text(json.dumps(manifest, indent=2))
