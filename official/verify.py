"""Verify the exact upstream subset and the three released AE files offline."""

import hashlib
import json
from pathlib import Path

manifests = Path("../manifests")
tree = json.loads((manifests / "tree.json").read_text())
for name, expected in tree.items():
    data = (Path("LAM") / name).read_bytes()
    actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if actual != expected:
        raise ValueError(name)
print(len(tree), "Git blobs OK")

model = json.loads((manifests / "model.json").read_text())
for name, expected in model["files"].items():
    with (Path("../model") / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(name)
print(model["id"], model["sha"], "OK")
