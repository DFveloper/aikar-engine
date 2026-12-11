"""Validate malformed Loop GGUF headers without allocating model weights.

PYTHONPATH=gguf-py python3 tests/test-gemma4-loop-validation.py RUNNER MODEL
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from gguf import GGUFReader, GGUFWriter


def main():
    runner, model = map(Path, sys.argv[1:3])
    reader = GGUFReader(model)
    with model.open("rb") as source:
        header = source.read(reader.data_offset)
    size = model.stat().st_size
    base_address = reader.data.ctypes.data

    def offset(part):
        return part.ctypes.data - base_address

    def value(key):
        return reader.fields[key].parts[-1]

    read_logits = next(t for t in reader.tensors if t.name == "recurrent_adapter.read_logits")
    cases = [
        ("version", value("gemma4.recurrent.adapter.version"), 99, "version, core, or KV policy"),
        ("adaptive", value("gemma4.recurrent.adapter.adaptive_kv"), 1, "version, core, or KV policy"),
        ("streams", value("gemma4.recurrent.adapter.workspace_streams"), 3, "invalid recurrent adapter sizes"),
        ("core", value("gemma4.recurrent.core_end"), 6, "invalid Gemma 4 Loop recurrence"),
        ("shape", read_logits.field.parts[3], 3, "invalid recurrent tensor: read_logits"),
        ("type", read_logits.field.parts[4], 26, "invalid recurrent tensor: read_logits"),
        ("missing", read_logits.field.parts[1], ord("x"), "invalid recurrent tensor: read_logits"),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("AIKAR_GEMMA4_LOOP_ADAPTER", None)
    with tempfile.TemporaryDirectory(prefix="gemma4-loop-validation-") as directory:
        fixture = Path(directory) / "malformed.gguf"

        def check_fixture(name, expected):
            result = subprocess.run(
                [str(runner), str(fixture), os.devnull, "0", "8", "4", "0", "layer", "0", "1"],
                env=env, capture_output=True, text=True, check=False,
            )
            if result.returncode != 1 or expected not in result.stderr:
                raise RuntimeError(f"{name}: unexpected result {result.returncode}:\n{result.stderr}")
            print(f"PASS {name}: {expected}")

        for name, part, bad_value, expected in cases:
            with fixture.open("wb") as output:
                output.write(header)
                output.truncate(size)
                output.seek(offset(part))
                output.write(bad_value.to_bytes(part.dtype.itemsize, "little"))
            check_fixture(name, expected)

        writer = GGUFWriter(fixture, "looped_gemma4")
        for key, field in reader.fields.items():
            if not field.types or key.startswith("GGUF.") or key == "general.architecture":
                continue
            writer.add_key_value(key, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
        for tensor in reader.tensors:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.n_bytes, tensor.tensor_type)
        writer.add_tensor("recurrent_adapter.unexpected", np.zeros(1, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        writer.close()
        with fixture.open("r+b") as output:
            output.truncate(size + 4096)
        check_fixture("extra", "unexpected tensors in recurrent adapter")


if __name__ == "__main__":
    main()
