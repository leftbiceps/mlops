"""Compare standalone predictions with the unmodified ONNX evaluator inside the image."""
import gzip
import unittest
from pathlib import Path

import numpy as np
from onnx.reference import ReferenceEvaluator

from app import IMAGE, MODEL_PATH, predict
from standalone import app


class ResNetEquivalence(unittest.TestCase):
    def test_probabilities(self):
        baseline = ReferenceEvaluator(str(MODEL_PATH))
        optimized = ReferenceEvaluator(str(MODEL_PATH), new_ops=app.state.onnx_ops)
        shape = IMAGE["shape"]
        photo = Path(__file__).parent / "fixtures" / "chelsea.rgb.gz"
        cases = {
            "black": np.zeros(shape, dtype=np.uint8),
            "white": np.full(shape, 255, dtype=np.uint8),
            "random": np.random.default_rng(18).integers(256, size=shape, dtype=np.uint8),
            "photo": np.frombuffer(gzip.decompress(photo.read_bytes()), dtype=np.uint8).reshape(shape),
        }
        for name, pixels in cases.items():
            with self.subTest(name=name):
                expected = predict(baseline, pixels)
                actual = predict(optimized, pixels)
                self.assertEqual(actual.shape, (1, 1000))
                self.assertEqual(actual.argmax(), expected.argmax())
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
                print(name, "max absolute error", float(np.max(np.abs(actual - expected))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
