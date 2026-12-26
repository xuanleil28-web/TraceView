"""CPU-only contract checks for clean source distributions."""

import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import assets
import server


class ReleaseTests(unittest.TestCase):
    def test_python_sources(self):
        for path in (ROOT / "app").glob("*.py"):
            ast.parse(path.read_text("utf8"))

    def test_inventory(self):
        self.assertEqual(len(assets.MANIFEST["weights"]), 17)
        self.assertEqual(
            set(assets.MANIFEST["external"]),
            {
                "src.zip",
                "model.safetensors",
                "fused_opensdi.pth",
                "dinov2_vits14_pretrain.pth",
                "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
            },
        )
        for group in ("weights", "external"):
            for name, digest in assets.MANIFEST[group].items():
                self.assertEqual(name, Path(name).name)
                self.assertRegex(digest, "^[a-f0-9]{64}$")

    def test_legacy_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            index = dict(weights={name: "" for name in assets.NEW}, external={})
            with patch.multiple(assets, WEIGHTS=Path(folder), MANIFEST=index):
                assets.check(legacy=True)
                with self.assertRaisesRegex(SystemExit, "Missing"):
                    assets.check(legacy=False)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            index = dict(
                weights={"test.bin": hashlib.sha256(b"abc").hexdigest()}, external={}
            )
            with patch.multiple(assets, WEIGHTS=folder, MANIFEST=index):
                with self.assertRaisesRegex(SystemExit, "Missing"):
                    assets.check()
                (folder / "test.bin").write_bytes(b"bad")
                with self.assertRaisesRegex(SystemExit, "Checksum mismatch"):
                    assets.check()
                (folder / "test.bin").write_bytes(b"abc")
                assets.check()

    def test_no_dataset_required(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
            server, "DATA", Path(temp)
        ):
            server.DATA = Path(temp) / "missing"
            prediction = {"meta": {}}
            server.diagnosis(b"input", prediction)
            self.assertEqual(prediction, {"meta": {}})
            self.assertEqual(server.status, "loading")
            self.assertIsNone(server.worker)

    def test_config(self):
        config = json.loads((ROOT / "app" / "config.json").read_text())
        self.assertEqual(len(config["stats"]), 3)
        self.assertTrue(all(scale > 0 for _, scale in config["stats"]))
