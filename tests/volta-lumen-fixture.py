"""Prepare a mixed NVFP4 test copy of Lumen 2.6 Flare MXFP4 using the local GGML build."""

import ctypes
from pathlib import Path
import sys

import gguf
import numpy as np


def convert(tensor):
    return (tensor.tensor_type == gguf.GGMLQuantizationType.MXFP4 and tensor.name.startswith("blk.")
            and len(tensor.shape) == 2 and tensor.shape[0] % 64 == 0)


def main(source, target, library):
    if target.exists():
        raise FileExistsError(target)
    reader = gguf.GGUFReader(source)
    scales = [t.name.removesuffix(".weight") + ".scale" for t in reader.tensors if convert(t)]
    if not scales or set(scales).intersection(t.name for t in reader.tensors):
        raise ValueError("Expected MXFP4 block matrices without external scales")
    quantize = ctypes.CDLL(str(library.resolve())).quantize_row_nvfp4_ref
    quantize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    quantize.restype = None
    writer = gguf.GGUFWriter(target, reader.get_field("general.architecture").contents())
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        writer.add_key_value(field.name, field.contents(), field.types[0],
                             sub_type=field.types[-1] if len(field.types) > 1 else None)

    for t in reader.tensors:
        if convert(t):
            shape = (int(t.shape[1]), int(t.shape[0]) // 64 * 36)
            writer.add_tensor_info(t.name, shape, np.dtype("uint8"), shape[0] * shape[1], gguf.GGMLQuantizationType.NVFP4)
        else:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name in scales:
        writer.add_tensor_info(name, (1,), np.dtype("float32"), 4, gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        if convert(t):
            x = np.ascontiguousarray(gguf.dequantize(t.data, t.tensor_type), dtype=np.float32)
            y = np.empty(x.size // 64 * 36, dtype=np.uint8)
            quantize(x.ctypes.data, y.ctypes.data, x.size)
            writer.write_tensor_data(y)
        else:
            writer.write_tensor_data(t.data)
    for _ in scales:
        writer.write_tensor_data(np.ones(1, dtype=np.float32))
    writer.close()


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
