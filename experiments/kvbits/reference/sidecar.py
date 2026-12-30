"""GGUF sidecar exporter/loader for KVBits codec version 2 (Q4_0)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from kvbits_ref import Codec, GroupSpec, KVBITS_VERSION, SourceSpec


def _gguf():
    try:
        import gguf
    except ImportError:
        root = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(root / "gguf-py"))
        import gguf
    return gguf


def _check_finite(name: str, value: np.ndarray) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"non-finite values in {name}")


def _folded_frame(codec: Codec, source: SourceSpec) -> tuple[np.ndarray, np.ndarray]:
    f_width = source.f_width
    transform = np.zeros((f_width, f_width), dtype=np.float64)
    k_width = source.h_kv * source.d_k
    for head in range(source.h_kv):
        k0 = head * source.d_k
        transform[k0:k0 + source.d_k, k0:k0 + source.d_k] = source.w_k * source.LK[head]
        v0 = k_width + head * source.d_v
        transform[v0:v0 + source.d_v, v0:v0 + source.d_v] = source.w_v * source.LV[head]
    e_f = transform @ source.E
    bias = np.asarray(codec.e_bias, dtype=np.float64).copy()
    for item in codec.sources:
        c_e = item.c @ item.E
        np.add.at(bias, item.indices, -c_e)
    return e_f, bias


def _require_meta(reader, key: str, expected_type=None):
    field = reader.get_field(key)
    if field is None:
        raise ValueError(f"missing metadata key: {key}")
    if field.types and expected_type is not None and field.types[0] != expected_type:
        raise ValueError(f"wrong metadata type for {key}")
    return field.contents()


def write_sidecar(path: str | Path, codec: Codec, overwrite: bool = False) -> None:
    codec.validate()
    gguf = _gguf()
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(path), "kvbits")
    writer.add_uint32("kvbits.version", KVBITS_VERSION)
    writer.add_string("kvbits.quantization", "q4_0")
    writer.add_uint32("kvbits.quantization.block_size", 32)
    writer.add_uint32("kvbits.quantization.block_bytes", 18)
    writer.add_string("kvbits.quantization.scale_type", "f16")
    writer.add_string("kvbits.model_identity", codec.model_identity)
    writer.add_string("kvbits.input_pipeline", codec.input_pipeline)
    writer.add_string("kvbits.precision_plan", codec.precision_plan)
    writer.add_uint32("kvbits.horizon", int(codec.horizon))
    writer.add_uint32("kvbits.r", int(codec.r))
    writer.add_uint32("kvbits.n_sources", len(codec.sources))
    writer.add_uint32("kvbits.n_groups", len(codec.groups))
    for group_index, group in enumerate(codec.groups):
        prefix = f"kvbits.group.{group_index}."
        writer.add_string(prefix + "name", group.name)
        writer.add_uint32(prefix + "r", int(group.r))
        writer.add_uint32(prefix + "g", int(group.g))
        writer.add_uint32(prefix + "b", int(group.b))
        writer.add_uint32(prefix + "n_sources", len(group.sources))
        writer.add_array(prefix + "sources", [int(value) for value in group.sources])
    writer.add_tensor("kvbits.e_bias", np.asarray(codec.e_bias, dtype=np.float32))
    _, e_bias_eff = _folded_frame(codec, codec.sources[0])
    writer.add_tensor("kvbits.e_bias_eff", e_bias_eff.astype(np.float32))

    for index, source in enumerate(codec.sources):
        e_f, _ = _folded_frame(codec, source)
        prefix = f"kvbits.source.{index}."
        writer.add_string(prefix + "name", source.name)
        writer.add_uint32(prefix + "h_kv", source.h_kv)
        writer.add_uint32(prefix + "d_k", source.d_k)
        writer.add_uint32(prefix + "d_v", source.d_v)
        writer.add_uint32(prefix + "n_rot", source.n_rot)
        writer.add_float32(prefix + "freq_base", float(source.freq_base))
        writer.add_float32(prefix + "w_k", float(source.w_k))
        writer.add_float32(prefix + "w_v", float(source.w_v))
        writer.add_uint32(prefix + "r_a", source.r_a)

        arrays = {
            "indices": np.asarray(source.indices, dtype=np.int32),
            "mu": np.asarray(source.mu, dtype=np.float32),
            "LK": np.asarray(source.LK, dtype=np.float32),
            "LV": np.asarray(source.LV, dtype=np.float32),
            "E": np.asarray(source.E, dtype=np.float32).T,
            "D": np.asarray(source.D, dtype=np.float32).T,
            "c": np.asarray(source.c, dtype=np.float32),
            "E_f": np.asarray(e_f, dtype=np.float32).T,
        }
        for name, value in arrays.items():
            if name not in ("indices",):
                _check_finite(f"{prefix}{name}", value)
            writer.add_tensor(prefix + name, value)

        a_k, a_v, b_k, b_v = source.folded_attention_operands()
        folded = {
            "A_K": np.stack([a_k[h].T for h in range(source.h_kv)]),
            "A_V": np.stack([a_v[h].T for h in range(source.h_kv)]),
            "bK": b_k,
            "bV": b_v,
        }
        for name, value in folded.items():
            value = np.asarray(value, dtype=np.float32)
            _check_finite(prefix + name, value)
            writer.add_tensor(prefix + name, value)

        if source.freq_factors is not None:
            factors = np.asarray(source.freq_factors, dtype=np.float32)
            _check_finite(prefix + "rope_factors", factors)
            writer.add_tensor(prefix + "rope_factors", factors)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def read_sidecar(path: str | Path) -> Codec:
    gguf = _gguf()
    reader = gguf.GGUFReader(str(path))
    version = _require_meta(reader, "kvbits.version")
    if version != KVBITS_VERSION:
        raise ValueError(f"unsupported kvbits.version: {version}")
    if (_require_meta(reader, "kvbits.quantization") != "q4_0"
            or _require_meta(reader, "kvbits.quantization.block_size") != 32
            or _require_meta(reader, "kvbits.quantization.block_bytes") != 18
            or _require_meta(reader, "kvbits.quantization.scale_type") != "f16"):
        raise ValueError("unsupported Q4_0 format")
    model_identity = _require_meta(reader, "kvbits.model_identity")
    input_pipeline = _require_meta(reader, "kvbits.input_pipeline")
    precision_plan = _require_meta(reader, "kvbits.precision_plan")
    horizon = int(_require_meta(reader, "kvbits.horizon"))
    r = int(_require_meta(reader, "kvbits.r"))
    n_sources = int(_require_meta(reader, "kvbits.n_sources"))
    if r <= 0 or r % 32 != 0:
        raise ValueError("invalid kvbits.r")
    if n_sources <= 0:
        raise ValueError("sidecar must define at least one source")

    tensors = {tensor.name: tensor for tensor in reader.tensors}
    required_metadata = {
        "kvbits.version", "kvbits.model_identity", "kvbits.input_pipeline",
        "kvbits.precision_plan", "kvbits.horizon", "kvbits.r", "kvbits.n_sources",
    }
    for key in required_metadata:
        if reader.get_field(key) is None:
            raise ValueError(f"missing metadata key: {key}")

    def get_tensor(name: str, shape: tuple[int, ...], dtype) -> np.ndarray:
        tensor = tensors.get(name)
        if tensor is None:
            raise ValueError(f"missing tensor: {name}")
        if tuple(tensor.data.shape) != shape:
            raise ValueError(f"tensor shape mismatch for {name}: {tensor.data.shape} != {shape}")
        if np.dtype(tensor.data.dtype) != np.dtype(dtype):
            raise ValueError(f"tensor dtype mismatch for {name}: {tensor.data.dtype}")
        data = np.array(tensor.data, copy=True)
        if dtype == np.float32:
            _check_finite(name, data)
        return data

    e_bias = get_tensor("kvbits.e_bias", (r,), np.float32).astype(np.float64)
    e_bias_eff = get_tensor("kvbits.e_bias_eff", (r,), np.float32).astype(np.float64)
    if e_bias.shape != (r,):
        raise ValueError("e_bias shape mismatch")

    sources: list[SourceSpec] = []
    for index in range(n_sources):
        prefix = f"kvbits.source.{index}."
        name = _require_meta(reader, prefix + "name")
        h_kv = int(_require_meta(reader, prefix + "h_kv"))
        d_k = int(_require_meta(reader, prefix + "d_k"))
        d_v = int(_require_meta(reader, prefix + "d_v"))
        n_rot = int(_require_meta(reader, prefix + "n_rot"))
        freq_base = float(_require_meta(reader, prefix + "freq_base"))
        w_k = float(_require_meta(reader, prefix + "w_k"))
        w_v = float(_require_meta(reader, prefix + "w_v"))
        r_a = int(_require_meta(reader, prefix + "r_a"))
        if r_a <= 0 or h_kv <= 0 or d_k <= 0 or d_v <= 0:
            raise ValueError(f"invalid geometry for source {index}")
        f_width = h_kv * (d_k + d_v)
        if f_width <= 0 or f_width > 1 << 24:
            raise ValueError(f"invalid input width for source {index}")

        indices = get_tensor(prefix + "indices", (r_a,), np.int32)
        mu = get_tensor(prefix + "mu", (h_kv, d_k), np.float32).astype(np.float64)
        lk = get_tensor(prefix + "LK", (h_kv, d_k, d_k), np.float32).astype(np.float64)
        lv = get_tensor(prefix + "LV", (h_kv, d_v, d_v), np.float32).astype(np.float64)
        e_operand = get_tensor(prefix + "E", (r_a, f_width), np.float32).astype(np.float64)
        d_operand = get_tensor(prefix + "D", (f_width, r_a), np.float32).astype(np.float64)
        e_f_operand = get_tensor(prefix + "E_f", (r_a, f_width), np.float32).astype(np.float64)
        c = get_tensor(prefix + "c", (f_width,), np.float32).astype(np.float64)
        e_math = e_operand.T
        d_math = d_operand.T
        factors = None
        factors_name = prefix + "rope_factors"
        if factors_name in tensors:
            factors = get_tensor(factors_name, (n_rot // 2,), np.float32).astype(np.float64)

        source = SourceSpec(
            name=name, h_kv=h_kv, d_k=d_k, d_v=d_v, n_rot=n_rot,
            freq_base=freq_base, mu=mu, LK=lk, LV=lv, w_k=w_k, w_v=w_v,
            E=e_math, D=d_math, c=c, indices=indices, freq_factors=factors,
        )
        source.validate()

        expected_e_f, _ = _folded_frame(
            Codec(r=r, sources=[source], e_bias=np.zeros(r, dtype=np.float64)), source
        )
        if not np.allclose(e_f_operand.T, expected_e_f, rtol=1e-5, atol=1e-6):
            raise ValueError(f"folded E_f mismatch for source {index}")

        a_k, a_v, b_k, b_v = source.folded_attention_operands()
        a_k_operand = get_tensor(prefix + "A_K", (h_kv, r_a, d_k), np.float32).astype(np.float64)
        a_v_operand = get_tensor(prefix + "A_V", (h_kv, d_v, r_a), np.float32).astype(np.float64)
        b_k_sidecar = get_tensor(prefix + "bK", (h_kv, d_k), np.float32).astype(np.float64)
        b_v_sidecar = get_tensor(prefix + "bV", (h_kv, d_v), np.float32).astype(np.float64)
        a_k_math = np.stack([a_k_operand[h].T for h in range(h_kv)])
        a_v_math = np.stack([a_v_operand[h].T for h in range(h_kv)])
        if not np.allclose(a_k_math, a_k, rtol=1e-5, atol=1e-6):
            raise ValueError(f"folded A_K mismatch for source {index}")
        if not np.allclose(a_v_math, a_v, rtol=1e-5, atol=1e-6):
            raise ValueError(f"folded A_V mismatch for source {index}")
        if not np.allclose(b_k_sidecar, b_k, rtol=1e-5, atol=1e-6):
            raise ValueError(f"folded bK mismatch for source {index}")
        if not np.allclose(b_v_sidecar, b_v, rtol=1e-5, atol=1e-6):
            raise ValueError(f"folded bV mismatch for source {index}")
        sources.append(source)

    groups: list[GroupSpec] = []
    n_groups_field = reader.get_field("kvbits.n_groups")
    if n_groups_field is None:
        groups = [GroupSpec(name="default", r=r, g=0, b=r, sources=list(range(n_sources)))]
    else:
        n_groups = int(_require_meta(reader, "kvbits.n_groups"))
        if n_groups <= 0 or n_groups > 64:
            raise ValueError("invalid group count")
        for group_index in range(n_groups):
            prefix = f"kvbits.group.{group_index}."
            name = _require_meta(reader, prefix + "name")
            group_r = int(_require_meta(reader, prefix + "r"))
            group_g = int(_require_meta(reader, prefix + "g"))
            group_b = int(_require_meta(reader, prefix + "b"))
            n_group_sources = int(_require_meta(reader, prefix + "n_sources"))
            group_sources = _require_meta(reader, prefix + "sources")
            if len(group_sources) != n_group_sources:
                raise ValueError(f"group source count mismatch for {prefix}sources")
            groups.append(GroupSpec(
                name=str(name),
                r=group_r,
                g=group_g,
                b=group_b,
                sources=[int(value) for value in group_sources],
            ))

    expected_bias = e_bias.copy()
    for item in sources:
        np.add.at(expected_bias, item.indices, -(item.c @ item.E))
    if not np.allclose(e_bias_eff, expected_bias, rtol=1e-5, atol=1e-6):
        raise ValueError("folded e_bias_eff mismatch")

    codec = Codec(
        r=r, sources=sources, e_bias=e_bias, model_identity=model_identity,
        input_pipeline=input_pipeline, precision_plan=precision_plan, horizon=horizon,
        groups=groups,
    )
    codec.validate()
    return codec
