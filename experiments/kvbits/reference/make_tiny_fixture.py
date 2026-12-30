"""Create the tiny Q4_0 sidecar fixture used by the C++ loader test."""

from pathlib import Path
import numpy as np

from kvbits_ref import Codec, GroupSpec, SourceSpec
from sidecar import write_sidecar


def main() -> None:
    r = 32
    h_kv, d_k, d_v = 2, 4, 4
    r_a = 8
    f_width = h_kv * (d_k + d_v)
    d_math = np.array([[0.02 * (i + 1) + 0.0005 * j for j in range(f_width)] for i in range(r_a)], dtype=np.float64)
    e_math = np.array([[0.01 * (i + 1) + 0.001 * j for j in range(r_a)] for i in range(f_width)], dtype=np.float64)
    source = SourceSpec(
        name="full-fixture",
        h_kv=h_kv,
        d_k=d_k,
        d_v=d_v,
        n_rot=4,
        freq_base=10000.0,
        mu=np.zeros((h_kv, d_k), dtype=np.float64),
        LK=np.stack([np.eye(d_k), np.eye(d_k)]),
        LV=np.stack([np.eye(d_v), np.eye(d_v)]),
        w_k=1.0,
        w_v=1.0,
        E=e_math,
        D=d_math,
        c=np.zeros(f_width, dtype=np.float64),
        indices=np.arange(r_a, dtype=np.int32),
        freq_factors=np.array([1.0, 2.0], dtype=np.float64),
    )
    codec = Codec(
        r=r,
        sources=[source],
        e_bias=np.arange(r, dtype=np.float64) * 0.1,
        model_identity="tiny-fixture-v1",
        input_pipeline="f16",
        precision_plan="reference-v1",
        horizon=4096,
    )
    path = Path(__file__).resolve().parent / "fixtures" / "tiny-codec-v2.gguf"
    write_sidecar(path, codec, overwrite=True)
    print(path)

    adapter_r = 32
    adapter_r_a = 2
    adapter_sources = []
    for index in range(5):
        adapter_sources.append(SourceSpec(
            name=f"full-{index}",
            h_kv=2,
            d_k=4,
            d_v=4,
            n_rot=4,
            freq_base=10000.0,
            mu=np.full((2, 4), 0.01 * index, dtype=np.float64),
            LK=np.stack([np.eye(4), np.eye(4)]),
            LV=np.stack([np.eye(4), np.eye(4)]),
            w_k=1.0,
            w_v=1.0,
            E=np.full((16, adapter_r_a), 0.01 * (index + 1), dtype=np.float64),
            D=np.full((adapter_r_a, 16), 0.01 * (index + 1), dtype=np.float64),
            c=np.zeros(16, dtype=np.float64),
            indices=np.array([2 * index, 2 * index + 1], dtype=np.int32),
            freq_factors=None,
        ))
    adapter_codec = Codec(
        r=adapter_r,
        sources=adapter_sources,
        e_bias=np.arange(adapter_r, dtype=np.float64) * 0.01,
        model_identity="tiny-adapter-v1",
        input_pipeline="f16",
        precision_plan="reference-v1",
        horizon=4096,
        groups=[GroupSpec(name="full", r=adapter_r, g=2, b=30, sources=[0, 1, 2, 3, 4])],
    )
    adapter_path = Path(__file__).resolve().parent / "fixtures" / "tiny-adapter-v2.gguf"
    write_sidecar(adapter_path, adapter_codec, overwrite=True)
    print(adapter_path)


if __name__ == "__main__":
    main()
