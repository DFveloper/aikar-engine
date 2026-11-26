#!/usr/bin/env python3
"""Verify the actual GGML nibble/scale convention independently of the inverse."""
from pathlib import Path
import tempfile
import unittest

import raon_nvfp4_bits as r
import numpy as np


class RepackTest(unittest.TestCase):
    def test_all_codes_scales_and_gguf_roundtrip(self):
        # Every packed byte (including both signed zeros) and every finite,
        # nonnegative E4M3 scale code, at every position of a super-block.
        weights = np.tile(np.arange(256, dtype=np.uint8), (127, 1))
        scales = np.repeat(np.arange(127, dtype=np.uint8)[:, None], 32, axis=1)
        packed = r.pack_nvfp4(weights, scales)
        values = np.empty((127, 512), dtype=np.uint8)
        values[:, ::2] = weights & 15
        values[:, 1::2] = weights >> 4
        lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
        codes = scales.astype(np.int32)
        exponent, mantissa = codes >> 3, codes & 7
        factors = np.where(exponent == 0, mantissa * 2. ** -9,
                           (1 + mantissa / 8) * 2. ** (exponent - 7)).astype(np.float32)
        expected = lut[values] * np.repeat(factors, 16, axis=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.gguf'
            writer = r.gguf.GGUFWriter(path, 'raon1_mini')
            writer.add_tensor('test.weight', packed, raw_dtype=r.Q.NVFP4)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            tensor = r.gguf.GGUFReader(path).tensors[0]
            np.testing.assert_array_equal(tensor.shape, [512, 127])
            decoded = r.gguf.dequantize(tensor.data, r.Q.NVFP4)
            np.testing.assert_array_equal(decoded, expected)
            inverse_weight, inverse_scale = r.unpack_nvfp4(tensor.data)
            np.testing.assert_array_equal(inverse_weight, weights)
            np.testing.assert_array_equal(inverse_scale, scales)

    def test_reject_lossy_scale_handling(self):
        w = np.zeros((1, 32), dtype=np.uint8)
        for code in (0x80, 0x7f, 0xff):
            with self.assertRaises(ValueError):
                r.pack_nvfp4(w, np.full((1, 4), code, dtype=np.uint8))


if __name__ == '__main__':
    unittest.main()
