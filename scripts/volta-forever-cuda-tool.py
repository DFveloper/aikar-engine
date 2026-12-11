#!/usr/bin/env python3

import os
import struct
import sys


def set_virtual_arch(path):
    with open(path, "r+b") as cubin:
        header = cubin.read(64)
        if (
            len(header) != 64
            or not header.startswith(b"\x7fELF\x02\x01\x01\x33\x07")
            or header[18:20] != b"\xbe\x00"
        ):
            sys.exit(f"{path}: expected a CUDA 12.9 cubin")
        flags, = struct.unpack_from("<I", header, 48)
        if (flags & 0x00ff00ff) != ((70 << 16) | 70):
            sys.exit(f"{path}: expected sm_70 machine code assembled from sm_70 PTX")

        # CUB dispatches by virtual architecture, which was sm_75 before VF lowered the PTX.
        cubin.seek(48)
        cubin.write(struct.pack("<I", (flags & ~0x00ff0000) | (75 << 16)))


def main():
    tool = os.path.basename(sys.argv[0])
    args = sys.argv[1:]
    if tool == "ptxas":
        os.execv(os.environ["AIKAR_VF_PTXAS"], [tool, *args])
    if tool == "fatbinary":
        prefix = "--image3=kind=elf,sm=75,file="
        for i, arg in enumerate(args):
            if arg.startswith(prefix):
                path = arg.removeprefix(prefix)
                set_virtual_arch(path)
                args[i] = f"--image3=kind=elf,sm=70,file={path}"
        os.execv(os.environ["AIKAR_VF_FATBINARY"], [tool, *args])

    cuda_build, vf_ptxas, ptxas, nvcc, *args = args
    os.environ["AIKAR_VF_PTXAS"] = vf_ptxas
    os.environ["AIKAR_VF_FATBINARY"] = os.path.join(os.path.dirname(nvcc), "fatbinary")
    os.environ["VF_PTXAS_REAL"] = ptxas
    nvcc = os.path.join(cuda_build, "bin", "nvcc")
    os.execv(nvcc, [nvcc, *args])


if __name__ == "__main__":
    main()
