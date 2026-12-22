"""CPU regression tests for Q4_0 projection and GGUF writes."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from gguf import GGMLQuantizationType
from gguf.quants import dequantize, quantize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qat_transfer as transfer


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        weights = rng.normal(size=(257, 32)).astype(np.float32)
        weights[0] = 0
        kind = GGMLQuantizationType.Q4_0
        raw = quantize(weights, kind)
        self.qt = SimpleNamespace(name="test", tensor_type=kind, data=raw, data_offset=64, n_bytes=raw.nbytes)
        self.q = torch.from_numpy(dequantize(raw, kind))
        self.blocks = torch.from_numpy(raw)
        self.target = self.q + torch.from_numpy(rng.normal(0, 0.2, weights.shape).astype(np.float32))

    def save(self, method, **overrides):
        with patch.object(sys, "argv", ["transfer", "base", "qat", "tuned", "--method", method, "--output", "out"]):
            args = transfer.parse_args()
        args.chunk_blocks = 31
        vars(args).update(overrides)
        with tempfile.TemporaryFile() as f:
            f.write(b"x" * 64 + self.qt.data.tobytes() + b"end")
            f.flush()
            transfer.write_tensor(f.fileno(), self.qt, self.target, self.q, self.blocks, args)
            f.seek(0)
            self.assertEqual(f.read(64), b"x" * 64)
            data = np.frombuffer(f.read(self.qt.n_bytes), dtype=np.uint8).reshape(-1, 18)
            self.assertEqual(f.read(), b"end")
        return data, args

    def test_fixed_components(self):
        coded, _ = self.save("code-only")
        scaled, _ = self.save("scale-only")
        np.testing.assert_array_equal(coded, self.save("fixed")[0])
        np.testing.assert_array_equal(scaled, self.save("code")[0])
        np.testing.assert_array_equal(coded[:, :2], self.qt.data[:, :2])
        np.testing.assert_array_equal(scaled[:, 2:], self.qt.data[:, 2:])
        self.assertTrue(np.any(coded[:, 2:] != self.qt.data[:, 2:]))
        self.assertTrue(np.any(scaled[:, :2] != self.qt.data[:, :2]))
        for packed, expected in (
            (coded, transfer.requant_fixed_q4(self.target, self.qt, "cpu")),
            (scaled, transfer.requant_fixed_code(self.target, self.qt, self.q, "cpu")),
        ):
            np.testing.assert_array_equal(dequantize(packed, self.qt.tensor_type), expected.numpy())

    def test_projection_round_trip(self):
        for method in ("adaptive", "constrained"):
            packed, args = self.save(method)
            projected, _ = transfer.requant_adaptive(self.target, self.qt, self.q, args)
            np.testing.assert_array_equal(dequantize(packed, self.qt.tensor_type), projected.numpy())

    def test_constrained_bounds(self):
        for limit in (0, 0.02, 0.03, 0.05):
            packed, _ = self.save("constrained", scale_limit=limit)
            original, result = (np.ascontiguousarray(a[:, :2]).view("<f2").astype("f") for a in (self.qt.data, packed))
            self.assertTrue(np.all(np.abs(result - original) <= limit * np.abs(original)))
        locked, _ = self.save("constrained", code_penalty=1e6)
        np.testing.assert_array_equal(locked[:, 2:], self.qt.data[:, 2:])


if __name__ == "__main__":
    unittest.main()
