"""Export only the two verified Exp292 prediction heads, without optimizer data."""
from pathlib import Path
from hashlib import sha256
import sys

import torch
from safetensors.torch import save

HASHES = {
    292: "5883d40375992ef995e3f36481e5fc5bcb271e4478b92dd013e306fe90d2783d",
    293: "10862f007c48af41c202bbfca5a2cd03147fbd2943d1cafe45775bd29f8e534a",
}


def export(source, target):
    tensors = {}
    for seed, digest in HASHES.items():
        path = source / f"M{seed}.pt"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong checkpoint: {path.name}")
        model = torch.load(path, map_location="cpu", weights_only=True)
        if (model["arm"], model["seed"], len(model["history"])) != ("M", seed, 14):
            raise ValueError("Incompatible checkpoint")
        for key, value in model["state"].items():
            tensors[f"{seed}.{key}"] = value.contiguous()
    payload = save(tensors)
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("xb") as f:
        f.write(payload)
    print(sha256(payload).hexdigest(), target.name)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "weights" / "review.safetensors")
