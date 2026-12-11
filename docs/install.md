# Build this fork locally

Run `./install.sh` to build the CUDA binaries and install launchers in `~/.local/bin`. Set `AIKAR_INSTALL_DEST` to use another installation directory.

The installer detects NVLink connections with `nvidia-smi topo -m`. On a detected NVLink system, executable launchers enable CUDA P2P, internal peer AllReduce, and direct small-tensor peer reductions. CUDA checks peer accessibility at runtime and falls back when the selected devices cannot use it. Libraries remain symbolic links, and GPU selection and command arguments are preserved.

Existing `GGML_CUDA_ALLREDUCE`, `GGML_CUDA_AR_PEER`, and `GGML_CUDA_AR_P2P_DIRECT` settings take precedence. `AIKAR_NVLINK=0` disables the launchers' automatic settings; `AIKAR_NVLINK=0 ./install.sh` installs ordinary symbolic links. `AIKAR_NVLINK=1 ./install.sh` forces installation of the peer-enabled launchers when automatic topology discovery is unavailable.

# Install pre-built version of llama.cpp

| Install via | Windows | Mac  | Linux |
|-------------|---------|------|-------|
| conda-forge | ✅      | ✅   | ✅   |
| Winget      | ✅      |      |      |
| Homebrew    |         | ✅   | ✅   |
| MacPorts    |         | ✅   |      |
| Nix         |         | ✅   | ✅   |

## conda-forge (Windows, Mac and Linux)

conda-forge provides builds for:
 - CUDA (Windows and Linux)
 - Vulkan (Windows and Linux)
 - Apple Metal (macOS)

```sh
conda install -c conda-forge llama.cpp
```

```sh
mamba install -c conda-forge llama.cpp
```

```sh
# Project-local installation
pixi add llama.cpp

# Global installation
pixi global install llama.cpp
```

This distribution is managed on [`conda-forge/llama.cpp-feedstock`](https://github.com/conda-forge/llama.cpp-feedstock/).

Shall you have any problems, please open an issue on [its issue tracker](https://github.com/conda-forge/llama.cpp-feedstock/issues).

## Winget (Windows)

```sh
winget install llama.cpp
```

The package is automatically updated with new `llama.cpp` releases. More info: https://github.com/ggml-org/llama.cpp/issues/8188

## Homebrew (Mac and Linux)

```sh
brew install llama.cpp
```

The formula is automatically updated with new `llama.cpp` releases. More info: https://github.com/ggml-org/llama.cpp/discussions/7668

## MacPorts (Mac)

```sh
sudo port install llama.cpp
```

See also: https://ports.macports.org/port/llama.cpp/details/

## Nix (Mac and Linux)

```sh
nix profile install nixpkgs#llama-cpp
```

For flake enabled installs.

Or

```sh
nix-env --file '<nixpkgs>' --install --attr llama-cpp
```

For non-flake enabled installs.

This expression is automatically updated within the [nixpkgs repo](https://github.com/NixOS/nixpkgs/blob/nixos-24.05/pkgs/by-name/ll/llama-cpp/package.nix#L164).
