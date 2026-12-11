#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
fixture=$(mktemp -d)
trap 'rm -rf -- "${fixture}"' EXIT
project="${fixture}/project with spaces"
mkdir -p "${project}/build/bin" "${fixture}/tools"
cp "${root}/install.sh" "${project}/install.sh"
printf '#!/usr/bin/env bash\nexit 0\n' > "${project}/CUDA-build.sh"
cat > "${project}/build/bin/llama-fixture" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "${GGML_CUDA_P2P-unset}" "${GGML_CUDA_ALLREDUCE-unset}" "${GGML_CUDA_AR_PEER-unset}" "${GGML_CUDA_AR_P2P_DIRECT-unset}" "${CUDA_VISIBLE_DEVICES-unset}" "$@"
EOF
cat > "${fixture}/tools/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
if [[ "${FIXTURE_TOPOLOGY:-nvlink}" == nvlink ]]; then
    printf 'GPU0 GPU1\nGPU0 X NV6\nGPU1 NV6 X\n'
else
    printf 'GPU0 GPU1\nGPU0 X PHB\nGPU1 PHB X\n'
fi
EOF
touch "${project}/build/bin/libfixture.so.1"
chmod +x "${project}/CUDA-build.sh" "${project}/build/bin/llama-fixture" "${fixture}/tools/nvidia-smi"
export PATH="${fixture}/tools:${PATH}"
unset GGML_CUDA_P2P GGML_CUDA_ALLREDUCE GGML_CUDA_AR_PEER GGML_CUDA_AR_P2P_DIRECT

dest="${fixture}/nvlink bin"
AIKAR_INSTALL_DEST="${dest}" AIKAR_NVLINK=auto bash "${project}/install.sh" > /dev/null
[[ ! -L "${dest}/llama-fixture" && -L "${dest}/libfixture.so.1" ]]
actual=$(CUDA_VISIBLE_DEVICES=GPU-test "${dest}/llama-fixture" 'arg with spaces')
[[ "${actual}" == $'1\ninternal\n1\n1\nGPU-test\narg with spaces' ]]
actual=$(GGML_CUDA_ALLREDUCE=nccl GGML_CUDA_AR_PEER=0 "${dest}/llama-fixture")
[[ "${actual}" == $'1\nnccl\n0\n1\nunset' ]]
actual=$(AIKAR_NVLINK=0 "${dest}/llama-fixture")
[[ "${actual}" == $'unset\nunset\nunset\nunset\nunset' ]]

for mode in auto 0; do
    dest="${fixture}/plain-${mode}"
    FIXTURE_TOPOLOGY=pcie AIKAR_INSTALL_DEST="${dest}" AIKAR_NVLINK="${mode}" bash "${project}/install.sh" > /dev/null
    [[ -L "${dest}/llama-fixture" ]]
done
if AIKAR_INSTALL_DEST="${fixture}/invalid" AIKAR_NVLINK=invalid bash "${project}/install.sh" 2>/dev/null; then
    echo 'invalid NVLink mode was accepted' >&2
    exit 1
fi
echo 'installer: NVLink detection, launchers, overrides, library links, and arguments passed'
