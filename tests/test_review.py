"""CPU-only contract tests. No research images or GPU models required."""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import assets
from review_geometry import describe_peak, THRESHOLD
import server


class ReviewTests(unittest.TestCase):
    def test_strict_cut(self):
        res = describe_peak(THRESHOLD, 0, 640, 480)
        self.assertFalse(res["alert"])
        self.assertIsNone(res["window_xywh"])
        self.assertTrue(describe_peak(THRESHOLD + 1e-6, 0, 64, 64)["alert"])

    def test_window_in_source_coordinates(self):
        for index, xy in ((0, [0, 0]), (783, [576, 416]), (14 * 28 + 7, [139, 216])):
            self.assertEqual(describe_peak(3, index, 640, 480)["window_xywh"], xy + [64, 64])
        with self.assertRaises(ValueError):
            describe_peak(3, 0, 63, 500)
        with self.assertRaises(ValueError):
            describe_peak(3, 784, 500, 500)

    def test_optional_weights_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.safetensors"
            with patch.multiple(assets, REVIEW=path, MANIFEST={"weights": {}, "external": {}}):
                assets.check(False)
                path.write_bytes(b"corrupt")
                with self.assertRaisesRegex(SystemExit, "Checksum mismatch"):
                    assets.check(False)
                assets.check(True)

    def test_review_is_not_a_vote(self):
        for mirror in (False, True):
            h = server.Handler.__new__(server.Handler)
            h.path = "/detect"
            h.connection = Mock()
            h.send = Mock()
            h.headers = {"Host": "localhost", "Origin": "http://localhost",
                         "Content-Length": "3", "X-TraceView": "1",
                         "X-TraceView-Mirror": str(int(mirror))}
            h.rfile = io.BytesIO(b"raw")
            worker = Mock()
            meta = dict(alert=False, confirm=False, threshold=0, screen=-1,
                        review=describe_peak(3, 0, 256, 256))
            with patch.multiple(server, create=True, host="localhost", url="http://localhost",
                                status="ready", worker=worker,
                                read=Mock(return_value=json.dumps({"meta": meta}))), \
                 patch.dict(server.os.environ, {"TRACEVIEW_AUDIT": "0"}):
                h.do_POST()
            worker.stdin.write.assert_called_once_with(
                (b"!" if mirror else b"") + base64.b64encode(b"raw") + b"\n")
            got = h.send.call_args.args[0]["meta"]
            self.assertTrue(got["review"]["alert"])
            self.assertFalse(got["alert"] or got["confirm"])
            self.assertNotIn("audit", got)
            self.assertEqual(got["interface"], "1.5.0")
            self.assertLess(got["editProbability"], got["alertProbabilityThreshold"])
            self.assertAlmostEqual(got["alertProbabilityThreshold"], 0.2438, places=4)
