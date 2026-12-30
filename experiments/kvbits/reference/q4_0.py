"""Canonical GGML Q4_0 latent bytes and a dynamic-scale PyTorch STE."""

from __future__ import annotations

import numpy as np


def quantize(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    if x.ndim == 0 or x.shape[-1] == 0 or x.shape[-1] % 32:
        raise ValueError("Q4_0 requires rows aligned to 32")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite Q4_0 input")
    blocks = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.take_along_axis(blocks, np.abs(blocks).argmax(-1)[..., None], -1)[..., 0]
    peak = np.where(np.max(np.abs(blocks), axis=-1) == 0, np.float32(0), peak)
    scale = peak / np.float32(-8)
    inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    if not np.isfinite(inverse).all():
        raise ValueError("Q4_0 inverse scale overflow")
    q = np.minimum(15, np.trunc(blocks * inverse[..., None] + np.float32(8.5))).astype(np.uint8)
    out = np.empty((*blocks.shape[:-1], 18), dtype=np.uint8)
    out[..., :2] = np.ascontiguousarray(scale.astype('<f2')).view(np.uint8).reshape(*scale.shape, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.reshape(*x.shape[:-1], -1)


def dequantize(packed: np.ndarray) -> np.ndarray:
    data = np.asarray(packed, dtype=np.uint8)
    if data.ndim == 0 or data.shape[-1] == 0 or data.shape[-1] % 18:
        raise ValueError("invalid Q4_0 row bytes")
    blocks = data.reshape(*data.shape[:-1], -1, 18)
    scale = np.ascontiguousarray(blocks[..., :2]).view('<f2').reshape(blocks.shape[:-1]).astype(np.float32)
    q = np.concatenate([blocks[..., 2:] & 15, blocks[..., 2:] >> 4], axis=-1).astype(np.int16) - 8
    return (q.astype(np.float32) * scale[..., None]).reshape(*data.shape[:-1], -1)


def torch_quantize(values):
    import torch

    if values.ndim == 0 or values.shape[-1] == 0 or values.shape[-1] % 32:
        raise ValueError("Q4_0 requires rows aligned to 32")
    x = values.float().reshape(*values.shape[:-1], -1, 32)
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite Q4_0 input")
    peak = x.gather(-1, x.abs().argmax(-1, keepdim=True)).squeeze(-1)
    peak = torch.where(x.abs().amax(-1) == 0, torch.zeros_like(peak), peak)
    scale = peak / -8.0
    inverse = torch.where(scale != 0, scale.reciprocal(), torch.zeros_like(scale))
    if not torch.isfinite(inverse).all():
        raise ValueError("Q4_0 inverse scale overflow")
    q = (x * inverse.unsqueeze(-1) + 8.5).trunc().clamp(max=15).to(torch.uint8)
    scale_f16 = scale.half()
    packed = torch.cat([scale_f16.contiguous().view(torch.uint8).reshape(*scale.shape, 2),
                        q[..., :16] | (q[..., 16:] << 4)], dim=-1)
    decoded = (q.float() - 8) * scale_f16.float().unsqueeze(-1)
    return packed.reshape(*values.shape[:-1], -1), decoded.reshape(values.shape)


def torch_fake_quantize(values):
    import torch

    class QuantizeSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            _, decoded = torch_quantize(x)
            return decoded.to(x.dtype)

        @staticmethod
        def backward(ctx, grad):
            return grad

    return QuantizeSTE.apply(values)
