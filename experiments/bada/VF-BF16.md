# VF BF16 tensor-core accuracy follow-up

## Outcome

The tensor-core implementation still does not reproduce arbitrary cuBLAS accumulation orders bit for bit. An opt-in accuracy path now uses 16-term slices and sums the FP32 partials in FP64 before one FP32 rounding. Exact mode still forwards tensor-core-sized BF16 calls to cuBLAS. The default VF tensor-core mode is unchanged.

## Traced path

A BF16 call reaches vf_bf16_cublasGemmEx -> legacy -> serve -> run_tc -> make_plan -> vf_bf16_scale -> gemm16 (cuBLASLt FP16 products with FP32 partials) -> vf_bf16_epilogue -> guarded fallback. BF16-to-FP16 conversion is checked to be lossless after power-of-two scaling. Numerical differences arise in the tensor-core partial accumulation and final reduction, not from an allowed lossy BF16-to-FP16 conversion.

The original 256-term slices use FP32 final summation. Candidate slice lengths 128, 64 and 32, with FP32 or FP64 summation, were measured. A 32-term/FP64 candidate still exceeded the 32-unit regression bound on crafted subtraction data (max 49.018818 units at k=1024). The selected 16-term/FP64 path passed the same test. A unit is 2^-24 * sum(abs(a*b)); this is a sampled numerical bound, not a universal relative-error guarantee near cancellation.

The engine already routes wide BF16-weight/F32-activation products through F32 compute on V100 (mm.cu). No global forced-BF16 conversion was enabled: it would introduce a separate activation-rounding change. Therefore choosing the new launcher mode permits VF BF16 tensor-core calls when the engine actually supplies BF16 operands; it does not guarantee such calls in every full-model training configuration.

## Real Qwen FFN comparison

Environment: Tesla V100-SXM2-16GB (SM70), driver 580.196.07, CUDA 12.9.2 compiler and cuBLAS 12.9.2. FP64 reference is a host matrix product over exactly decoded BF16 operands. Timing uses three warmups, then three alternating rounds of ten cuBLAS calls and ten VF calls, reporting the median per-call CUDA-event duration. The original VF variant was measured in a separate process; do not interpret that as a counterbalanced old-VF/new-VF throughput study.

Input weight is blk.0.ffn_gate.weight from the requested Qwen BF16 GGUF. Activations are BF16-rounded synthetic sine data.

| Shape m,n,k | Relative L2 vs cuBLAS | VF relative L2 vs FP64 | cuBLAS relative L2 vs FP64 | Maximum absolute difference vs cuBLAS | cuBLAS ms | VF accurate ms |
|---|---:|---:|---:|---:|---:|---:|
| 3584,64,1024 | 2.18637592e-07 | 2.9036331e-08 | 2.16765842e-07 | 2.23517418e-08 | 0.188211 | 0.233062 |
| 3584,256,1024 | 2.18918852e-07 | 2.90532526e-08 | 2.17022117e-07 | 2.60770321e-08 | 0.235418 | 0.827597 |

The original VF relative L2 error against FP64 was about 1.35e-7; the new path is about 2.90e-8 (about 4.6x smaller on these operands). cuBLAS itself has error, so a more accurate dot product need not match its bits more closely. The new path is slower than cuBLAS on these two tested shapes (about 1.24x and 3.52x the latency). This is an explicit accuracy/latency option, not a throughput improvement.

## BADA propagation check

A single trainable linear layer uses the first 256 rows of the real Qwen FFN weights, k=1024, batch=64, synthetic BF16 activations, and a fixed perturbed teacher for a least-squares target. Both executions start from identical FP32 masters and zero BADA state, apply the same BADA CUDA replay update, and store BF16 model weights for the next forward call. Only the forward GEMM provider differs: cuBLAS or VF accurate. Gradients are computed by the same host F32 matrix multiplication in both arms. There are three independent activation/teacher seeds, 128 updates each, including the step-120 restart, separately for F32 and BF16 GEMM outputs. This is a layer-level propagation experiment, not full-language-model convergence evidence.

| Output | Seed | Final loss relative difference | Final master relative L2 | Maximum master absolute difference |
|---|---:|---:|---:|---:|
| f32 | 1021 | 1.175109e-06 | 9.17665801e-08 | 3.28291208e-07 |
| f32 | 2083 | 2.30927446e-07 | 1.44607853e-07 | 5.80213964e-07 |
| f32 | 4099 | 1.67353234e-08 | 3.3883461e-07 | 9.71369445e-07 |
| bf16 | 1021 | 4.1616918e-07 | 2.76408923e-06 | 4.31993976e-06 |
| bf16 | 2083 | 7.72884564e-06 | 6.17699607e-06 | 1.05425715e-05 |
| bf16 | 4099 | 6.56855757e-06 | 3.4376344e-06 | 6.19981438e-06 |

All runs stayed finite. Packed momentum bytes differed between providers; statistic bytes matched in these six runs. With BF16 output, rounding-boundary crossings amplified some step-level differences: peak gradient relative L2 reached 0.002086 and peak output relative L2 0.000300. Thus tiny final loss differences must not be described as identical trajectories.

## Tests and controls

- New bf16-accuracy regression: normal, same-sign, positive log-normal, adversarial positive and crafted-subtraction families at k=1024 and 8192. It checks a 32-unit maximum bound, tensor-core-path dispatch, deterministic repeated bits, finite result classes and status. The old path failed six cases (maximum about 385.01 units); the new path passed all ten (maximum about 23.95 units).
- Default VF output SHA-256 values were unchanged across eleven real/synthetic comparisons when the new option was zero.
- GPU arithmetic, graph capture/replay, fallback and verify suites passed. Additional accurate-mode arithmetic, captured tensor-core calls (eight served), and safe-mode exact-bit checks passed.
- BADA CUDA codec/writeback/checkpoint regression passed with the accurate launcher option.
- BF16 host tests passed their checks and negative controls; the packaging-refusal subtest was skipped because the broader dist build predates the changed kernel blob. No full proxy/translator rebuild or sanitizer pass is claimed.
- Kernel source/fatbin/manifest rebuild check passed. `cargo test -p vf-fwdgen` passed all 23 tests.

## Use and reproduction

```sh
# Defaults to exact mode, including VF_SAFE=1:
experiments/bada/vf-safe.sh PROGRAM ARGS...

# Allow the new near-cuBLAS path for actual BF16 calls:
BADA_VF_BF16_MODE=accurate experiments/bada/vf-safe.sh PROGRAM ARGS...

# Direct VF use:
VF_CUBLAS_BF16_TC=1 VF_CUBLAS_BF16_ACCURATE=1 vf PROGRAM ARGS...

# Rebuild and run the focused regression:
cd "$HOME/volta-forever"
scripts/build-bf16-kernels.sh
scripts/build-forwarders.sh "$HOME/volta-forever/dist/forward" cublas,cublasLt
tests/gpu/forward-bf16.sh "$V100_GPU" bf16-accuracy
```

BADA_VF_BF16_MODE defaults to exact. Accurate mode sets VF_SAFE=0, VF_CUBLAS_BF16_TC=1 and VF_CUBLAS_BF16_ACCURATE=1, and refuses a runtime that lacks the new option. VF_SAFE=1 always retains its original meaning and disables tensor-core calls even when the accuracy flag is set.

Raw comparison JSON, source snapshots, alternate candidates, negative controls, the six training records and reproduction scripts are retained outside the repository in /mnt/openwebui/AIKAR/From-scratch/artifacts/bada-hbm/vf-precision. Temporary checkpoints generated in the preceding task were removed to recover space; their logs and previously verified hashes remain. Original model files were not modified.

Full-model training with this new math path, long-run quality, every possible shape/dtype/epilogue, and universal cuBLAS bit parity remain unverified.
