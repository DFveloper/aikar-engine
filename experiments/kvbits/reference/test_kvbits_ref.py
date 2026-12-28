"""Unit tests for the KVBits math and sidecar reference."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from kvbits_ref import (
    Codec,
    SourceSpec,
    dequantize_latent_odd,
    dequantize_q8_kv,
    direct_attention_source,
    latent_row_bytes,
    pack_latent_rows,
    pack_q8_kv_row,
    quantize_latent_odd,
    quantize_q8_kv,
    reconstructed_attention_source,
    rope_neox,
    round_away_from_zero,
    round_even,
    unpack_latent_odd,
    unpack_q8_kv_row,
)
from sidecar import read_sidecar, write_sidecar


def make_source(rng: np.random.Generator, r: int = 24) -> SourceSpec:
    h_kv, d_k, d_v = 2, 8, 8
    r_a = 16
    n_rot = 8
    mu = rng.normal(0.0, 0.2, (h_kv, d_k))
    lk = np.stack([np.eye(d_k) + 0.05 * (a + a.T) for a in rng.normal(0.0, 0.2, (h_kv, d_k, d_k))])
    lv = np.stack([np.eye(d_v) + 0.05 * (a + a.T) for a in rng.normal(0.0, 0.2, (h_kv, d_v, d_v))])
    f_width = h_kv * (d_k + d_v)
    e = rng.normal(0.0, 0.1, (f_width, r_a))
    d = rng.normal(0.0, 0.1, (r_a, f_width))
    c = rng.normal(0.0, 0.1, (f_width,))
    indices = np.sort(rng.choice(r, r_a, replace=False)).astype(np.int32)
    factors = np.array([1.0, 2.0, 10.0, 100.0], dtype=np.float64)
    return SourceSpec(
        name="full-0",
        h_kv=h_kv,
        d_k=d_k,
        d_v=d_v,
        n_rot=n_rot,
        freq_base=10000.0,
        mu=mu,
        LK=lk,
        LV=lv,
        w_k=1.3,
        w_v=0.8,
        E=e,
        D=d,
        c=c,
        indices=indices,
        freq_factors=factors,
    )


class KVBitsReferenceTest(unittest.TestCase):
    def test_rounding_modes(self) -> None:
        values = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
        np.testing.assert_array_equal(round_even(values), [-2.0, -2.0, 0.0, 0.0, 2.0, 2.0, 4.0])
        np.testing.assert_array_equal(round_away_from_zero(values), [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])

    def test_latent_odd_grid_and_pack(self) -> None:
        h = np.array([[-16.0, -15.0, -14.0, -13.0, -1.0, 0.0, 1.0, 13.0, 14.0, 15.0, 16.0, 4.9, 5.1, 2.5]])
        z, u = quantize_latent_odd(h)
        expected = np.array([[-15, -15, -15, -13, -1, 1, 1, 13, 13, 15, 15, 5, 5, 3]], dtype=np.int8)
        np.testing.assert_array_equal(z, expected)
        np.testing.assert_array_equal(u, ((expected.astype(np.int16) + 15) // 2).astype(np.uint8))
        np.testing.assert_array_equal(dequantize_latent_odd(z), expected.astype(np.float64))

        packed = pack_latent_rows(z, 14)
        self.assertEqual(packed.shape, (1, latent_row_bytes(14)))
        self.assertTrue(np.all(packed[..., 7:] == 0))
        np.testing.assert_array_equal(unpack_latent_odd(packed, 14), z)
        # even index low nibble, odd index high nibble
        self.assertEqual(int(packed[0, 0] & 0x0F), 0)
        self.assertEqual(int((packed[0, 0] >> 4) & 0x0F), 0)
        self.assertEqual(int(packed[0, 1] & 0x0F), 0)
        self.assertEqual(int((packed[0, 1] >> 4) & 0x0F), 1)
        self.assertEqual(int(packed[0, 2] & 0x0F), 7)
        self.assertEqual(int((packed[0, 2] >> 4) & 0x0F), 8)

    def test_q8_kv_blocks(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 2.0, (3, 128)).astype(np.float32)
        scale, qs = quantize_q8_kv(x)
        self.assertEqual(scale.dtype, np.float16)
        self.assertEqual(qs.dtype, np.int8)
        self.assertTrue(np.all(qs >= -127) and np.all(qs <= 127))
        y = dequantize_q8_kv(scale, qs)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.isfinite(y).all())
        block_scale = scale.astype(np.float32).repeat(64, axis=1)
        error = np.abs(x - y)
        self.assertTrue(np.all(error <= np.maximum(block_scale + 1e-6, 1e-6)))

        packed = pack_q8_kv_row(scale[0], qs[0])
        self.assertEqual(len(packed), 66 * 2)
        scale2, qs2 = unpack_q8_kv_row(packed, 128)
        np.testing.assert_array_equal(scale2, scale[0])
        np.testing.assert_array_equal(qs2, qs[0])

        # Exact tie behavior on a known block.
        tie = np.zeros((1, 64), dtype=np.float32)
        tie[0, 0] = 127.0
        tie[0, 1] = 0.5
        tie[0, 2] = -0.5
        tie[0, 3] = 1.5
        s, q = quantize_q8_kv(tie)
        self.assertEqual(float(s[0, 0]), 1.0)
        self.assertEqual(q[0, 0, 1], 1)
        self.assertEqual(q[0, 0, 2], -1)
        self.assertEqual(q[0, 0, 3], 2)

    def test_codec_and_direct_attention_equivalence(self) -> None:
        rng = np.random.default_rng(11)
        source = make_source(rng)
        codec = Codec(r=24, sources=[source], e_bias=rng.normal(0.0, 0.01, 24))

        n_coded = 6
        k = rng.normal(0.0, 1.0, (n_coded, source.h_kv, source.d_k))
        v = rng.normal(0.0, 1.0, (n_coded, source.h_kv, source.d_v))
        positions = rng.integers(0, 128, size=n_coded)

        h, z, packed = codec.encode([(source, k, v, positions)])
        h_uncentered = codec.encode_uncentered([(source, k, v, positions)])
        np.testing.assert_allclose(h, h_uncentered, rtol=0.0, atol=1e-12)
        z2, _ = quantize_latent_odd(h)
        np.testing.assert_array_equal(z, z2)
        np.testing.assert_array_equal(unpack_latent_odd(packed, codec.r), z)

        # Reconstruct through the explicit D/c path and compare with A_K/A_V folding.
        y_hat = z[:, source.indices] @ source.D + source.c
        k_hat_d, v_hat_d = source.decode_explicit(z, positions)
        offset = 0
        for head in range(source.h_kv):
            yk = y_hat[:, offset:offset + source.d_k] / source.w_k
            offset += source.d_k
            kh = yk @ np.linalg.inv(source.LK[head]) + rope_neox(
                source.mu[head], positions, source.n_rot, source.freq_base, source.freq_factors
            )
            np.testing.assert_allclose(k_hat_d[:, head, :], kh, rtol=0.0, atol=1e-12)
            yv = y_hat[:, offset:offset + source.d_v] / source.w_v
            offset += source.d_v
            vh = yv @ np.linalg.inv(source.LV[head])
            np.testing.assert_allclose(v_hat_d[:, head, :], vh, rtol=0.0, atol=1e-12)

        t_q, h_q = 4, 4
        q = rng.normal(0.0, 1.0, (t_q, h_q, source.d_k))
        mask = rng.random((t_q, n_coded)) > 0.2
        mask[:, 0] = True

        n_exact = 3
        k_exact = rng.normal(0.0, 1.0, (n_exact, source.h_kv, source.d_k))
        v_exact = rng.normal(0.0, 1.0, (n_exact, source.h_kv, source.d_v))
        exact_mask = rng.random((t_q, n_exact)) > 0.2
        exact_mask[:, 0] = True

        direct = direct_attention_source(
            source, z, q, mask, positions, alpha=1.0,
            k_exact=k_exact, v_exact=v_exact, exact_mask=exact_mask,
        )
        explicit = reconstructed_attention_source(
            source, z, q, mask, positions, alpha=1.0,
            k_exact=k_exact, v_exact=v_exact, exact_mask=exact_mask,
        )
        np.testing.assert_allclose(direct, explicit, rtol=0.0, atol=1e-11)

        # All-masked rows must produce zeros, not NaNs.
        mask[0, :] = False
        exact_mask[0, :] = False
        direct = direct_attention_source(
            source, z, q, mask, positions, alpha=1.0,
            k_exact=k_exact, v_exact=v_exact, exact_mask=exact_mask,
        )
        explicit = reconstructed_attention_source(
            source, z, q, mask, positions, alpha=1.0,
            k_exact=k_exact, v_exact=v_exact, exact_mask=exact_mask,
        )
        self.assertTrue(np.isfinite(direct).all())
        self.assertTrue(np.all(direct[0] == 0.0))
        np.testing.assert_allclose(direct, explicit, rtol=0.0, atol=1e-11)

    def test_sidecar_roundtrip(self) -> None:
        rng = np.random.default_rng(19)
        source = make_source(rng)
        codec = Codec(
            r=24,
            sources=[source],
            e_bias=rng.normal(0.0, 0.01, 24),
            model_identity="fixture-m2",
            input_pipeline="f16",
            precision_plan="reference-v1",
            horizon=4096,
        )
        with tempfile.TemporaryDirectory(prefix="kvbits-sidecar-") as directory:
            path = Path(directory) / "codec.gguf"
            write_sidecar(path, codec)
            loaded = read_sidecar(path)
        self.assertEqual(loaded.r, codec.r)
        self.assertEqual(loaded.model_identity, codec.model_identity)
        self.assertEqual(loaded.input_pipeline, codec.input_pipeline)
        self.assertEqual(loaded.precision_plan, codec.precision_plan)
        self.assertEqual(loaded.horizon, codec.horizon)
        np.testing.assert_allclose(loaded.e_bias, codec.e_bias, rtol=0.0, atol=1e-7)
        self.assertEqual(len(loaded.sources), 1)
        a, b = loaded.sources[0], codec.sources[0]
        for name in ("mu", "LK", "LV", "E", "D", "c", "indices", "freq_factors"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=0.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
