#!/usr/bin/env python3
"""Build the frozen-expert research patch without changing the normal CUDA library."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="An existing configured SM70 Ninja build")
    parser.add_argument("output", type=Path, help="Directory for the patched source, object and library")
    parser.add_argument("--cuda-compiler", type=Path, help="Override nvcc with an SM70-capable toolkit")
    parser.add_argument("--host-compiler", help="Override the CUDA host compiler")
    parser.add_argument("--patch", type=Path, help="Use an alternative research patch")
    args = parser.parse_args()
    build = args.build.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bench = Path(__file__).resolve().parent
    repo = bench.parent.parent
    source = repo / "ggml/src/ggml-cuda/out-prod.cu"
    patched = output / "out-prod-direct.cu"
    obj = output / "out-prod-direct.o"
    library = output / "libggml-cuda-direct.so.1.3.0"
    subprocess.run([
        "patch", "--batch", "--forward", "--output", str(patched),
        str(source), str(args.patch.resolve() if args.patch else bench / "direct-cache.patch"),
    ], check=True)
    commands = subprocess.check_output([
        "ninja", "-C", str(build), "-t", "commands",
        "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/out-prod.cu.o",
    ], text=True).splitlines()
    command = next(x for x in reversed(commands) if "nvcc" in x and "out-prod.cu" in x)
    compile_args = shlex.split(command)
    compile_args = [str(patched) if x.endswith("/ggml/src/ggml-cuda/out-prod.cu") else x for x in compile_args]
    for flag, value in [("-o", obj), ("-MF", obj.with_suffix(".d")), ("-MT", obj)]:
        if flag in compile_args:
            compile_args[compile_args.index(flag) + 1] = str(value)
    compiler = next(i for i, value in enumerate(compile_args) if Path(value).name == "nvcc")
    env = os.environ.copy()
    if args.cuda_compiler:
        nvcc = args.cuda_compiler.resolve()
        compile_args[compiler] = str(nvcc)
        env["PATH"] = str(nvcc.parent) + os.pathsep + env["PATH"]
    if args.host_compiler:
        compile_args[compiler + 1:compiler + 1] = ["-ccbin", args.host_compiler]
    compile_args.insert(compiler + 1, "-I" + str(source.parent))
    with (output / "compile.log").open("w") as log:
        subprocess.run(compile_args, cwd=build, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    commands = subprocess.check_output([
        "ninja", "-C", str(build), "-t", "commands", "ggml-cuda",
    ], text=True).splitlines()
    command = next(x for x in commands if "-shared" in x and "-Wl,-soname,libggml-cuda.so.1" in x)
    link_args = shlex.split(command)
    while link_args and link_args[0] in (":", "&&"):
        link_args.pop(0)
    if "&&" in link_args:
        link_args = link_args[:link_args.index("&&")]
    for i, value in enumerate(link_args):
        if value.endswith("/out-prod.cu.o"):
            link_args[i] = str(obj)
        elif value.startswith("-Wl,--dependency-file="):
            link_args[i] = "-Wl,--dependency-file=" + str(output / "link.d")
    link_args[link_args.index("-o") + 1] = str(library)
    with (output / "link.log").open("w") as log:
        subprocess.run(link_args, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(library)


if __name__ == "__main__":
    main()
