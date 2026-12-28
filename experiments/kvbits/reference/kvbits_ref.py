"""Reference math and sidecar format for the KVBits codec.

All matrix equations use row-vector notation unless noted otherwise.
The reference uses float64 for arithmetic checks so that mathematical
equivalence is not confused with a particular GPU floating-point order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Iterable, Sequence

import numpy as np

QK8_KV = 64
ODD_LEVELS = 16
ODD_MIN = -15
ODD_MAX = 15
KVBITS_VERSION = 1


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return (value + alignment - 1) // alignment * alignment


def round_even(values: np.ndarray) -> np.ndarray:
    """Round to nearest integer with ties to even."""
    return np.rint(values)


def round_away_from_zero(values: np.ndarray) -> np.ndarray:
    """Match C roundf(): ties are rounded away from zero."""
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def q8_kv_row_bytes(dim: int) -> int:
    if dim <= 0 or dim % QK8_KV != 0:
        raise ValueError("Q8_KV dimension must be a positive multiple of 64")
    return (dim // QK8_KV) * (2 + QK8_KV)


def quantize_q8_kv(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize rows to Q8_KV blocks.

    Returns (scale_f16, qs_i8). The scale is computed in FP32 as amax / 127
    and stored as FP16. Quantized values use roundf (away from zero) and
    the signed range [-127, 127].
    """
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] % QK8_KV != 0:
        raise ValueError("Q8_KV dimension must be a multiple of 64")
    blocks = values.reshape(*values.shape[:-1], values.shape[-1] // QK8_KV, QK8_KV)
    amax = np.max(np.abs(blocks).astype(np.float32), axis=-1)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    inverse = np.where(scale != 0.0, np.float32(1.0) / scale, np.float32(0.0)).astype(np.float32)
    qs = round_away_from_zero(blocks * inverse[..., None])
    qs = np.clip(qs, -127.0, 127.0).astype(np.int8)
    return scale.astype(np.float16), qs


def dequantize_q8_kv(scale_f16: np.ndarray, qs: np.ndarray) -> np.ndarray:
    scale = np.asarray(scale_f16, dtype=np.float16).astype(np.float32)
    qs = np.asarray(qs, dtype=np.int8).astype(np.float32)
    return (qs * np.expand_dims(scale, axis=-1)).reshape(*qs.shape[:-2], qs.shape[-2] * QK8_KV)


def pack_q8_kv_row(scale_f32: np.ndarray, qs: np.ndarray) -> bytes:
    """Pack one Q8_KV row as little-endian 66-byte blocks."""
    scale = np.asarray(scale_f32, dtype=np.float16).ravel()
    qs = np.asarray(qs, dtype=np.int8)
    if qs.ndim == 2 and qs.shape[1] == QK8_KV:
        qs = qs.reshape(-1)
    if qs.ndim != 1 or qs.size % QK8_KV != 0 or scale.size != qs.size // QK8_KV:
        raise ValueError("invalid Q8_KV row shapes")
    out = bytearray()
    for block, d in zip(qs.reshape(-1, QK8_KV), scale):
        out += np.float16(d).tobytes()
        out += block.tobytes()
    return bytes(out)


def unpack_q8_kv_row(data: bytes, dim: int) -> tuple[np.ndarray, np.ndarray]:
    if len(data) != q8_kv_row_bytes(dim):
        raise ValueError("invalid Q8_KV row byte length")
    blocks = dim // QK8_KV
    scale = np.empty(blocks, dtype=np.float16)
    qs = np.empty((blocks, QK8_KV), dtype=np.int8)
    for block in range(blocks):
        offset = block * (2 + QK8_KV)
        scale[block] = np.frombuffer(data[offset:offset + 2], dtype=np.float16)[0]
        qs[block] = np.frombuffer(data[offset + 2:offset + 2 + QK8_KV], dtype=np.int8)
    return scale, qs


def quantize_latent_odd(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize to the odd INT4 grid {-15, -13, ..., 15}.

    Returns (z_i8, unsigned_nibble_u8). Quantization uses round-to-nearest-even.
    """
    values = np.asarray(values, dtype=np.float64)
    u = np.clip(round_even((values + 15.0) / 2.0), 0.0, 15.0).astype(np.uint8)
    z = (u.astype(np.int16) * 2 - 15).astype(np.int8)
    return z, u


def dequantize_latent_odd(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.int16)
    if np.any((z < ODD_MIN) | (z > ODD_MAX)) or np.any((z & 1) == 0):
        raise ValueError("latent code must be an odd integer in [-15, 15]")
    return z.astype(np.float64)


def latent_row_bytes(r: int) -> int:
    if r <= 0 or r % 2 != 0:
        raise ValueError("latent width r must be a positive even integer")
    return align_up(r // 2, 32)


def pack_latent_odd(z: np.ndarray) -> np.ndarray:
    """Pack odd codes as unsigned nibbles, even index in low nibble."""
    z = np.asarray(z, dtype=np.int16)
    if z.shape[-1] % 2 != 0:
        raise ValueError("latent width must be even")
    if np.any((z < ODD_MIN) | (z > ODD_MAX)) or np.any((z & 1) == 0):
        raise ValueError("latent code must be an odd integer in [-15, 15]")
    u = ((z + 15) // 2).astype(np.uint8)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).astype(np.uint8)


def pack_latent_rows(z: np.ndarray, r: int) -> np.ndarray:
    packed = pack_latent_odd(z)
    row_bytes = latent_row_bytes(r)
    if packed.shape[-1] != r // 2:
        raise ValueError("latent width mismatch")
    if row_bytes == r // 2:
        return packed
    padding = np.zeros((*packed.shape[:-1], row_bytes - r // 2), dtype=np.uint8)
    return np.concatenate([packed, padding], axis=-1)


def unpack_latent_odd(packed: np.ndarray, r: int) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-1] < r // 2:
        raise ValueError("packed latent is too short")
    packed = packed[..., : r // 2]
    low = (packed & 0x0F).astype(np.int16)
    high = ((packed >> 4) & 0x0F).astype(np.int16)
    u = np.empty((*packed.shape[:-1], r), dtype=np.int16)
    u[..., 0::2] = low
    u[..., 1::2] = high
    return (u * 2 - 15).astype(np.int8)


def rope_neox(
    values: np.ndarray,
    positions: np.ndarray | int,
    n_rot: int,
    freq_base: float,
    factors: np.ndarray | None = None,
    inverse: bool = False,
) -> np.ndarray:
    """Reference NEOX RoPE matching ggml_rope_ext without YaRN scaling.

    The first n_rot coordinates are rotated in pairs (i, i + n_rot / 2).
    ``factors`` has n_rot / 2 entries and divides the angle for each pair.
    """
    x = np.asarray(values, dtype=np.float64)
    if n_rot <= 0 or n_rot % 2 != 0 or n_rot > x.shape[-1]:
        raise ValueError("invalid rotary dimension")
    if factors is None:
        factors = np.ones(n_rot // 2, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)
    if factors.shape != (n_rot // 2,):
        raise ValueError("invalid RoPE factor count")
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim == 0:
        x = x.copy()
        pos_b = pos
    elif pos.ndim == 1 and x.ndim >= 1 and x.shape[0] == pos.shape[0]:
        x = x.copy()
        pos_b = pos.reshape((pos.size,) + (1,) * max(x.ndim - 2, 0))
    elif pos.ndim == 1:
        x = np.broadcast_to(x, (pos.size,) + x.shape).copy()
        pos_b = pos.reshape((pos.size,) + (1,) * max(x.ndim - 2, 0))
    else:
        x = x.copy()
        pos_b = np.broadcast_to(pos, x.shape[:-1])
    theta_scale = float(freq_base) ** (-2.0 / float(n_rot))
    pair_index = np.arange(n_rot // 2, dtype=np.float64)
    theta = (theta_scale ** pair_index) / factors
    angles = pos_b[..., None] * theta
    if inverse:
        angles = -angles
    cos = np.cos(angles)
    sin = np.sin(angles)
    a = x[..., : n_rot // 2]
    b = x[..., n_rot // 2 : n_rot]
    x[..., : n_rot // 2] = a * cos - b * sin
    x[..., n_rot // 2 : n_rot] = a * sin + b * cos
    return x


def metric_sqrt(metric: np.ndarray, floor_ratio: float = 1e-4) -> np.ndarray:
    """Symmetric PSD metric square root with an eigenvalue floor."""
    metric = np.asarray(metric, dtype=np.float64)
    if metric.ndim != 2 or metric.shape[0] != metric.shape[1]:
        raise ValueError("metric must be square")
    metric = 0.5 * (metric + metric.T)
    eigenvalues, eigenvectors = np.linalg.eigh(metric)
    positive = eigenvalues[eigenvalues > 0.0]
    floor = (positive.mean() if positive.size else 1.0) * floor_ratio
    eigenvalues = np.maximum(eigenvalues, floor)
    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T


@dataclass
class SourceSpec:
    name: str
    h_kv: int
    d_k: int
    d_v: int
    n_rot: int
    freq_base: float
    mu: np.ndarray                # [H, dK]
    LK: np.ndarray                # [H, dK, dK]
    LV: np.ndarray                # [H, dV, dV]
    w_k: float
    w_v: float
    E: np.ndarray                 # [F, r_a]
    D: np.ndarray                 # [r_a, F]
    c: np.ndarray                 # [F]
    indices: np.ndarray           # [r_a] int32, group coordinates
    freq_factors: np.ndarray | None = None

    @property
    def f_width(self) -> int:
        return self.h_kv * (self.d_k + self.d_v)

    @property
    def r_a(self) -> int:
        return int(self.indices.size)

    def validate(self) -> None:
        if self.h_kv <= 0 or self.d_k <= 0 or self.d_v <= 0:
            raise ValueError("invalid source geometry")
        if self.E.shape != (self.f_width, self.r_a):
            raise ValueError("E shape mismatch")
        if self.D.shape != (self.r_a, self.f_width):
            raise ValueError("D shape mismatch")
        if self.c.shape != (self.f_width,):
            raise ValueError("c shape mismatch")
        if self.mu.shape != (self.h_kv, self.d_k):
            raise ValueError("mu shape mismatch")
        if self.LK.shape != (self.h_kv, self.d_k, self.d_k):
            raise ValueError("LK shape mismatch")
        if self.LV.shape != (self.h_kv, self.d_v, self.d_v):
            raise ValueError("LV shape mismatch")
        if self.indices.dtype != np.int32 or np.any(self.indices < 0):
            raise ValueError("indices must be non-negative int32")
        if len(set(self.indices.tolist())) != self.indices.size:
            raise ValueError("duplicate source indices")
        if self.n_rot > self.d_k or self.n_rot % 2 != 0:
            raise ValueError("invalid n_rot")
        if self.freq_factors is not None and self.freq_factors.shape != (self.n_rot // 2,):
            raise ValueError("freq_factors shape mismatch")

    def raw_y(self, k: np.ndarray, v: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Return [T, F] metric-scaled K/V before mean centering."""
        k = np.asarray(k, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if k.shape[-2:] != (self.h_kv, self.d_k) or v.shape[-2:] != (self.h_kv, self.d_v):
            raise ValueError("K/V shape mismatch")
        mu_rope = rope_neox(self.mu, positions, self.n_rot, self.freq_base, self.freq_factors)
        k_centered = k - mu_rope
        k_scaled = np.einsum("thd,hde->the", k_centered, self.LK) * self.w_k
        v_scaled = np.einsum("thd,hde->the", v, self.LV) * self.w_v
        return np.concatenate([k_scaled.reshape(k.shape[0], -1), v_scaled.reshape(v.shape[0], -1)], axis=-1)

    def encode_part(self, k: np.ndarray, v: np.ndarray, positions: np.ndarray) -> np.ndarray:
        y = self.raw_y(k, v, positions)
        return (y - self.c) @ self.E

    def encode_part_uncentered(self, k: np.ndarray, v: np.ndarray, positions: np.ndarray) -> np.ndarray:
        y = self.raw_y(k, v, positions)
        return y @ self.E

    def folded_attention_operands(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (A_K, A_V, bK, bV) in mathematical orientation.

        A_K is [H, dK, r_a], A_V is [H, r_a, dV], bK is [H, dK],
        and bV is [H, dV].
        """
        a_k = np.empty((self.h_kv, self.d_k, self.r_a), dtype=np.float64)
        a_v = np.empty((self.h_kv, self.r_a, self.d_v), dtype=np.float64)
        b_k = np.empty((self.h_kv, self.d_k), dtype=np.float64)
        b_v = np.empty((self.h_kv, self.d_v), dtype=np.float64)
        offset = 0
        for head in range(self.h_kv):
            d_k_block = self.D[:, offset:offset + self.d_k] / self.w_k
            c_k_block = self.c[offset:offset + self.d_k] / self.w_k
            a_k_row = d_k_block @ np.linalg.inv(self.LK[head])
            a_k[head] = a_k_row.T
            b_k[head] = c_k_block @ np.linalg.inv(self.LK[head])
            offset += self.d_k
            d_v_block = self.D[:, offset:offset + self.d_v] / self.w_v
            c_v_block = self.c[offset:offset + self.d_v] / self.w_v
            a_v[head] = d_v_block @ np.linalg.inv(self.LV[head])
            b_v[head] = c_v_block @ np.linalg.inv(self.LV[head])
            offset += self.d_v
        return a_k, a_v, b_k, b_v

    def decode_explicit(self, z: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a_k, a_v, b_k, b_v = self.folded_attention_operands()
        z_local = np.asarray(z, dtype=np.float64)[:, self.indices]
        mu_rope = rope_neox(self.mu, positions, self.n_rot, self.freq_base, self.freq_factors)
        k_hat = np.einsum("tr,hdr->thd", z_local, a_k) + b_k[None] + mu_rope
        v_hat = np.einsum("tr,hrd->thd", z_local, a_v) + b_v[None]
        return k_hat, v_hat


@dataclass
class GroupSpec:
    """Latent group metadata.

    r is the full code width, [0, g) is shared by all group writers and
    [g, g + b) is the per-reader active band.
    """

    name: str
    r: int
    g: int
    b: int
    sources: list[int]


@dataclass
class Codec:
    r: int
    sources: list[SourceSpec]
    e_bias: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    model_identity: str = ""
    input_pipeline: str = "f16"
    precision_plan: str = "default"
    horizon: int = 0
    groups: list["GroupSpec"] = field(default_factory=list)

    def validate(self) -> None:
        if self.r <= 0 or self.r % 2 != 0:
            raise ValueError("r must be positive and even")
        if self.e_bias.size == 0:
            self.e_bias = np.zeros(self.r, dtype=np.float64)
        if self.e_bias.shape != (self.r,):
            raise ValueError("e_bias shape mismatch")
        seen: set[str] = set()
        for source in self.sources:
            source.validate()
            if source.name in seen:
                raise ValueError("duplicate source name")
            seen.add(source.name)
            if np.any(source.indices >= self.r):
                raise ValueError("source index out of range")
        if not self.groups:
            self.groups = [GroupSpec(name="default", r=self.r, g=0, b=self.r, sources=list(range(len(self.sources))))]
        seen_groups: set[str] = set()
        for group in self.groups:
            if not group.name or group.name in seen_groups:
                raise ValueError("duplicate or empty group name")
            seen_groups.add(group.name)
            if group.r != self.r or group.r % 2 != 0 or group.r <= 0:
                raise ValueError("group r must match codec r")
            if group.g < 0 or group.b <= 0 or group.g + group.b > group.r:
                raise ValueError("invalid group band")
            if not group.sources:
                raise ValueError("group must contain at least one source")
            if len(set(group.sources)) != len(group.sources):
                raise ValueError("duplicate group source")
            for source_index in group.sources:
                if source_index < 0 or source_index >= len(self.sources):
                    raise ValueError("group source out of range")


    def encode(self, data: Iterable[tuple[SourceSpec, np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode all sources in the given fixed order.

        Each item is (source, K, V, positions). K is post-RoPE and V is post-norm.
        Returns h [T, r], z [T, r], packed [T, align_up(r/2, 32)].
        """
        self.validate()
        h: np.ndarray | None = None
        for source, k, v, positions in data:
            part = source.encode_part(k, v, positions)
            if h is None:
                h = np.zeros((k.shape[0], self.r), dtype=np.float64)
            if h.shape[0] != part.shape[0]:
                raise ValueError("source token count mismatch")
            np.add.at(h, (slice(None), source.indices), part)
        if h is None:
            raise ValueError("no sources supplied")
        h += self.e_bias[None]
        z, _ = quantize_latent_odd(h)
        packed = pack_latent_rows(z, self.r)
        return h, z, packed

    def encode_uncentered(self, data: Iterable[tuple[SourceSpec, np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
        """Equivalent uncentered form with the mean folded into the bias."""
        self.validate()
        bias = self.e_bias.copy()
        h: np.ndarray | None = None
        for source, k, v, positions in data:
            part = source.encode_part_uncentered(k, v, positions)
            scatter = np.zeros(self.r, dtype=np.float64)
            np.add.at(scatter, source.indices, source.c @ source.E)
            bias -= scatter
            if h is None:
                h = np.zeros((k.shape[0], self.r), dtype=np.float64)
            np.add.at(h, (slice(None), source.indices), part)
        assert h is not None
        h += bias[None]
        return h


def direct_attention_source(
    source: SourceSpec,
    z: np.ndarray,
    q: np.ndarray,
    mask: np.ndarray,
    pos_enc: np.ndarray,
    alpha: float = 1.0,
    k_exact: np.ndarray | None = None,
    v_exact: np.ndarray | None = None,
    exact_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Direct latent attention over one source, optionally mixed with exact K/V.

    q is [Tq, Hq, dK], mask is [Tq, Nc] boolean, z is [Nc, r].
    pos_enc is [Nc] encode position. Context-shift query correction is not
    part of this unshifted reference path.
    """
    a_k, a_v, b_k, b_v = source.folded_attention_operands()
    if q.shape[-1] != source.d_k:
        raise ValueError("query head dimension mismatch")
    h_q = q.shape[1]
    if h_q % source.h_kv != 0:
        raise ValueError("query/KV head mismatch")
    gqa = h_q // source.h_kv
    t_q = q.shape[0]
    n_c = z.shape[0]
    if mask.shape != (t_q, n_c):
        raise ValueError("mask shape mismatch")
    z_local = np.asarray(z, dtype=np.float64)[:, source.indices]
    mu_rope = rope_neox(source.mu, pos_enc, source.n_rot, source.freq_base, source.freq_factors)

    k_exact_arr = None if k_exact is None else np.asarray(k_exact, dtype=np.float64)
    v_exact_arr = None if v_exact is None else np.asarray(v_exact, dtype=np.float64)
    if (k_exact_arr is None) != (v_exact_arr is None):
        raise ValueError("k_exact and v_exact must be supplied together")
    n_e = 0 if k_exact_arr is None else k_exact_arr.shape[0]
    if n_e:
        if k_exact_arr.shape[1:] != (source.h_kv, source.d_k) or v_exact_arr.shape[1:] != (source.h_kv, source.d_v):
            raise ValueError("exact K/V shape mismatch")
        if exact_mask is None:
            exact_mask = np.ones((t_q, n_e), dtype=bool)
        if exact_mask.shape != (t_q, n_e):
            raise ValueError("exact_mask shape mismatch")

    out = np.zeros((t_q, h_q, source.d_v), dtype=np.float64)
    for hq in range(h_q):
        h = hq // gqa
        q_h = q[:, hq, :]
        q_lat = alpha * (q_h @ a_k[h])
        s_c = q_lat @ z_local.T
        s_c += alpha * (q_h @ b_k[h])[:, None]
        s_c += alpha * np.einsum("td,nd->tn", q_h, mu_rope[:, h, :])
        if n_e:
            s_e = alpha * np.einsum("td,nd->tn", q_h, k_exact_arr[:, h, :])
        else:
            s_e = np.zeros((t_q, 0), dtype=np.float64)
        scores = np.concatenate([s_c, s_e], axis=1)
        valid = np.concatenate([mask, exact_mask], axis=1)
        scores = np.where(valid, scores, -np.inf)
        row_max = np.max(scores, axis=1, keepdims=True)
        row_max = np.where(np.isfinite(row_max), row_max, 0.0)
        exp_scores = np.where(valid, np.exp(scores - row_max), 0.0)
        denom = np.sum(exp_scores, axis=1, keepdims=True)
        probs = np.divide(exp_scores, denom, out=np.zeros_like(exp_scores), where=denom != 0.0)
        p_c = probs[:, :n_c]
        p_e = probs[:, n_c:]
        u_acc = p_c @ z_local
        mass = np.sum(p_c, axis=1, keepdims=True)
        o_code = u_acc @ a_v[h] + mass * b_v[h][None]
        o_exact = p_e @ v_exact_arr[:, h, :] if n_e else 0.0
        out[:, hq, :] = o_code + o_exact
    return out


def reconstructed_attention_source(
    source: SourceSpec,
    z: np.ndarray,
    q: np.ndarray,
    mask: np.ndarray,
    pos_enc: np.ndarray,
    alpha: float = 1.0,
    k_exact: np.ndarray | None = None,
    v_exact: np.ndarray | None = None,
    exact_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Explicit K/V reconstruction followed by standard attention."""
    k_hat, v_hat = source.decode_explicit(z, pos_enc)
    if k_exact is not None:
        k_all = np.concatenate([k_hat, k_exact], axis=0)
        v_all = np.concatenate([v_hat, v_exact], axis=0)
        if exact_mask is None:
            exact_mask = np.ones((q.shape[0], k_exact.shape[0]), dtype=bool)
        valid = np.concatenate([mask, exact_mask], axis=1)
    else:
        k_all, v_all, valid = k_hat, v_hat, mask
    h_q = q.shape[1]
    gqa = h_q // source.h_kv
    out = np.zeros((q.shape[0], h_q, source.d_v), dtype=np.float64)
    for hq in range(h_q):
        h = hq // gqa
        scores = alpha * np.einsum("td,nd->tn", q[:, hq, :], k_all[:, h, :])
        scores = np.where(valid, scores, -np.inf)
        row_max = np.max(scores, axis=1, keepdims=True)
        row_max = np.where(np.isfinite(row_max), row_max, 0.0)
        exp_scores = np.where(valid, np.exp(scores - row_max), 0.0)
        denom = np.sum(exp_scores, axis=1, keepdims=True)
        probs = np.divide(exp_scores, denom, out=np.zeros_like(exp_scores), where=denom != 0.0)
        out[:, hq, :] = probs @ v_all[:, h, :]
    return out
