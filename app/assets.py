"""Check the complete runtime without importing PyTorch or loading model code."""

import os, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent / "weights"
EXTERNAL = Path(
    os.environ.get("TRACEVIEW_EXTERNAL", HERE.parent / "external")
).resolve()
MANIFEST = json.loads((HERE / "manifest.json").read_text("utf8"))


NEW = {
    "regions.npz",
    "visual.safetensors",
    "dinov2_vits14_pretrain.pth",
    "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
}
LEGACY = os.getenv("TRACEVIEW_LEGACY") == "1"
REVIEW = WEIGHTS / "review.safetensors"
REVIEW_HASH = "0ed00ee4d538276c9cbb5c6b0ea5798fc4e0ab82f6bdf1538d6288e37e693e7d"


def check(legacy=LEGACY):
    errors = []
    if not legacy and REVIEW.exists():
        if hashlib.sha256(REVIEW.read_bytes()).hexdigest() != REVIEW_HASH:
            errors.append("Checksum mismatch for optional weights/review.safetensors")
    for folder, group in [(WEIGHTS, "weights"), (EXTERNAL, "external")]:
        for name, expected in MANIFEST[group].items():
            if legacy and name in NEW:
                continue
            path = folder / name
            if not path.is_file():
                errors.append(f"Missing {group}/{name}")
                continue
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(4194304), b""):
                    h.update(chunk)
            if h.hexdigest() != expected:
                errors.append(f"Checksum mismatch for {group}/{name}")
    if errors:
        raise SystemExit(chr(10).join(errors) + chr(10) + "See docs/models.md")


if __name__ == "__main__":
    check()
    print("Required assets verified. Exp292 review:", "enabled" if REVIEW.is_file() and not LEGACY else "off")
