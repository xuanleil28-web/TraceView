import unittest
import sys
from pathlib import Path
from importlib.util import find_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))


@unittest.skipUnless(
    all(
        find_spec(k)
        for k in ("torch", "torchvision", "numpy", "scipy", "safetensors", "PIL")
    ),
    "Requires inference dependencies, no GPU or weights needed",
)
class RegionTests(unittest.TestCase):
    def test_decision(self):
        from regions import select
        import numpy as np

        masks = np.zeros((2, 6, 6), bool)
        masks[0, :2, :] = True
        masks[1, 4:, :] = True
        base = masks.any(0)
        core = base.copy()
        core[5] = False
        for scores, route in [
            ([0.6, 0.2], "contour"),
            ([0.6, 0.55], "union"),
            ([0.25, 0.1], "overlap"),
        ]:
            precise, wide, rule = select(masks, np.array(scores), base, core)
            self.assertEqual(rule, route)
            np.testing.assert_array_equal(wide, core)
            np.testing.assert_array_equal(
                precise, masks[0] if rule == "contour" else core
            )
        self.assertEqual(
            select(masks, np.array([0.6, 0.2]), base, masks[1])[2], "union"
        )

    def test_forest_threshold(self):
        from regions import predict_forest
        import numpy as np

        nodes = np.array([[0, 0.5, 1, 2, 0], [-2, 0, 0, 0, 0.1], [-2, 0, 0, 0, 0.9]])
        actual = predict_forest([[0.5], [0.51]], nodes, np.array([0]))
        np.testing.assert_allclose(actual, [0.1, 0.9])
