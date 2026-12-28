"""Build a synthetic Full-group sidecar for runtime wiring and Paged parity tests.

This is a test-only fixture, not a trained quality codec.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kvbits_ref import Codec, GroupSpec, SourceSpec
from sidecar import write_sidecar

R = 128
R_A = 8
H_KV = 2
D_K = 512
D_V = 512
N_ROT = 512
FREQ_BASE = 1_000_000.0
FREQ_FACTORS = np.array([1.0] * 64 + [1.0e30] * 192, dtype=np.float64)


def build_codec(pipeline: str) -> Codec:
    rng = np.random.default_rng(20261228)
    sources = []
    for index in range(5):
        indices = np.array([(index * 23 + j * 13) % R for j in range(R_A)], dtype=np.int32)
        e = rng.normal(0.0, 0.01, (H_KV * (D_K + D_V), R_A))
        d = rng.normal(0.0, 0.01, (R_A, H_KV * (D_K + D_V)))
        sources.append(SourceSpec(
            name=f"full-test-{index}",
            h_kv=H_KV,
            d_k=D_K,
            d_v=D_V,
            n_rot=N_ROT,
            freq_base=FREQ_BASE,
            mu=rng.normal(0.0, 0.001, (H_KV, D_K)),
            LK=np.stack([np.eye(D_K), np.eye(D_K)]),
            LV=np.stack([np.eye(D_V), np.eye(D_V)]),
            w_k=1.0,
            w_v=1.0,
            E=e,
            D=d,
            c=np.zeros(H_KV * (D_K + D_V)),
            indices=indices,
            freq_factors=FREQ_FACTORS,
        ))
    return Codec(
        r=R,
        sources=sources,
        e_bias=rng.normal(0.0, 0.001, R),
        model_identity=f"lumen4-test-only-full-v1-{pipeline}",
        input_pipeline=pipeline,
        precision_plan="reference-v1",
        horizon=4096,
        groups=[GroupSpec(name="full", r=R, g=16, b=112, sources=[0, 1, 2, 3, 4])],
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    for pipeline in ("f16", "q8_kv"):
        path = root / f"test-only-lumen4-{pipeline}.gguf"
        write_sidecar(path, build_codec(pipeline), overwrite=True)
        print(path)


if __name__ == "__main__":
    main()
