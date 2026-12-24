"""The NumPy crack classifier must agree with PyTorch. Needs the trained weights; skipped without them."""

import io
import json
import pickle
import unittest
import zipfile

import numpy as np
from PIL import Image, ImageFilter

from perception.visual import portable

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(portable.WEIGHTS_PATH.exists(), "no trained weights")
class PortableTest(unittest.TestCase):
    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_same_result_as_torch(self):
        from perception.evidence.sensors import TorchCrackNet
        a, b = TorchCrackNet(), portable.CrackNet()
        rng = np.random.default_rng(0)
        for i in range(6):
            noise = Image.fromarray(rng.integers(0, 256, (256, 256 + 40 * i, 3), dtype=np.uint8))
            image = noise.filter(ImageFilter.GaussianBlur(i))
            (p, cam), (q, other) = a.predict(image), b.predict(image)
            self.assertAlmostEqual(p, q, places=4)
            np.testing.assert_allclose(cam, other, atol=1e-3 * max(cam.max(), 1e-3))

    def test_other_content_is_refused(self):
        file = io.BytesIO()
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("x/data.pkl", pickle.dumps({"a": json.JSONDecodeError}))
        with self.assertRaises(pickle.UnpicklingError):
            portable.load_state(file)


if __name__ == "__main__":
    unittest.main()
