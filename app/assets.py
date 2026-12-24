"""Check the complete runtime without importing PyTorch or loading model code."""

import os, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent / "weights"
EXTERNAL = Path(
    os.environ.get("TRACEVIEW_EXTERNAL", HERE.parent / "external")
).resolve()
MANIFEST = json.loads((HERE / "manifest.json").read_text("utf8"))


def check():
    errors = []
    for folder, group in [(WEIGHTS, "weights"), (EXTERNAL, "external")]:
        for name, expected in MANIFEST[group].items():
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
    print("Verified all model assets")
