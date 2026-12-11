#!/usr/bin/env bash

set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
dest="${AIKAR_INSTALL_DEST:-${HOME}/.local/bin}"
nvlink=0

case "${AIKAR_NVLINK:-auto}" in
    auto)
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi topo -m 2>/dev/null | awk '
            $1 ~ /^GPU[0-9]+$/ { for (i = 2; i <= NF; i++) if ($i ~ /^NV[0-9]+$/) found = 1 }
            END { exit !found }
        '; then
            nvlink=1
        fi
        ;;
    0|1) nvlink="${AIKAR_NVLINK}" ;;
    *) echo "AIKAR_NVLINK must be auto, 0, or 1" >&2; exit 2 ;;
esac

"${root}/CUDA-build.sh"
mkdir -p "${dest}"

for file in "${root}/build/bin/"*; do
    [ -e "${file}" ] || continue
    name=$(basename "${file}")
    case "${name}" in
        *.so|*.so.*|*.dll|*.dylib) ln -sfn "${file}" "${dest}/${name}"; continue ;;
    esac
    if [[ "${nvlink}" == 1 && -f "${file}" && -x "${file}" ]]; then
        launcher=$(mktemp "${dest}/.aikar-launcher.XXXXXX")
        cat > "${launcher}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${AIKAR_NVLINK:-auto}" != 0 ]]; then
    export GGML_CUDA_P2P="${GGML_CUDA_P2P-1}"
    export GGML_CUDA_ALLREDUCE="${GGML_CUDA_ALLREDUCE-internal}"
    export GGML_CUDA_AR_PEER="${GGML_CUDA_AR_PEER-1}"
    export GGML_CUDA_AR_P2P_DIRECT="${GGML_CUDA_AR_P2P_DIRECT-1}"
fi
EOF
        printf 'exec %q "$@"\n' "${file}" >> "${launcher}"
        chmod 755 "${launcher}"
        mv -fT "${launcher}" "${dest}/${name}"
    else
        ln -sfn "${file}" "${dest}/${name}"
    fi
done

echo "build complete; ${dest} now points to ${root}/build/bin"
if [[ "${nvlink}" == 1 ]]; then
    echo "NVLink peer transfers enabled for installed launchers; AIKAR_NVLINK=0 disables automatic settings"
fi
