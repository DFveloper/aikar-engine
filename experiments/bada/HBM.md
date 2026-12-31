# BADA memory traffic optimization

Measured on Tesla V100-SXM2-16GB (SM70), driver 580.196.07, CUDA compiler 12.9.2, Release build, 128 threads per optimizer block. Existing user changes were preserved.

## Implementation

- Added BF16 and NVFP4 selection and parameter registration for BADA/AdamW STE. All eight requested storage types execute optimizer/writeback tests on CPU and CUDA.
- CUDA consumes Q8_0 accumulated gradients without allocating a decoded FP32 gradient.
- CUDA fuses BADA and contiguous writeback for FP16, BF16, FP32, Q4_0, NVFP4, Q8_0 and MXFP4; Q2_0 has a separate CUDA copy because its 64-value blocks span two optimizer warps.
- FP32 parameters share their model storage with their master. Reduced-precision parameters retain FP32 masters to preserve the update rule.
- NVFP4 reuses the existing scale/nearest-value helpers. Q4_0 explicitly matches FMA rounding of the existing CUDA copy.
- Added CUDA strided sigmoid backward using existing binary broadcasting infrastructure; fixed the CPU stride handling and the hybrid attention input access that prevented Qwen training.
- Existing GGML_OPT_PROFILE instrumentation now includes fused updates as mode=bada_fused.

## Bit-exact comparison and timing

The reference graph forces the optimizer output to remain visible, preventing writeback fusion. With Q8_0 gradients it explicitly casts to FP32 first, matching the earlier graph. The optimized graph consumes Q8_0 directly. Both use identical starting master weights, gradients, parameters and packed states. Master weights, model bytes, momentum bytes and statistic bytes are compared after every update.

Four real-weight slices preserve the original row width. Each configuration runs 128 updates including the step-120 restart, repeated in three fresh processes. The table reports the median of three per-process means of synchronized backend graph wall time. Input uploads and byte comparisons are outside the interval; host dispatch and synchronization are inside. This is an optimizer/writeback graph benchmark, not full training throughput or a hardware HBM counter.

| Source/type | Gradient | Elements / row width | Reference us | Optimized us | Ratio |
|---|---|---:|---:|---:|---:|
| gemma-nvfp4 | f32 | 65472 / 704 | 23.953 | 15.898 | 1.507x |
| gemma-nvfp4 | q8_0 | 65472 / 704 | 30.516 | 15.773 | 1.935x |
| gemma-q4_0 | f32 | 64768 / 2816 | 23.305 | 15.727 | 1.482x |
| gemma-q4_0 | q8_0 | 64768 / 2816 | 29.938 | 15.703 | 1.907x |
| qwen-bf16-bf16 | f32 | 65536 / 1024 | 21.305 | 15.320 | 1.391x |
| qwen-bf16-bf16 | q8_0 | 65536 / 1024 | 28.250 | 15.164 | 1.863x |
| qwen-f16-f16 | f32 | 65536 / 1024 | 20.648 | 15.125 | 1.365x |
| qwen-f16-f16 | q8_0 | 65536 / 1024 | 27.406 | 14.875 | 1.842x |

All eight output storage types were exercised on each slice, not only the types shown in the table. Separate cases cover 33-element scalar tails, zero state, invalid gradients, overflow skip, checkpoint continuation, malformed checkpoints and F32 master alias buffer clearing. CPU versus CUDA weight comparison in the original reference test uses tolerance; the fused versus unfused CUDA comparison uses exact bytes.

## Memory accounting

Complete optimizer-state blocks require 18/32 + 2/8 = 0.8125 bytes per parameter (6.5 bpw). Reduced-precision persistent model/master/state payload is model_bytes_per_parameter + 4 + 0.8125. Q8_0 accumulation adds 34/32 = 1.0625 bytes per parameter when allocated. F32 parameters require 4 + 0.8125 bytes after master aliasing. Allocator padding, metadata and activation/backward workspace are additional.

The fused writeback removes one logical FP32 master read (4 bytes/parameter). Direct Q8_0 gradients additionally remove an FP32 temporary write and read (8 bytes/parameter), totaling 12 logical bytes/parameter for the combined path. These are code-derived traffic counts, not measured DRAM transactions. Q2_0 retains the separate writeback.

The Qwen BF16 full-parameter smoke registered 752,393,024 parameters. Packed state was 611,319,656 bytes (6.500003445 bpw), with 3,007,578,112 separately allocated master bytes after F32 aliasing. State/master buffers occupied 3,618,929,536 bytes including 31,768 alignment bytes. This is close to the state/master payload bound; total training memory is not at that bound because the workspace remains substantial.

The Gemma selected-layer smoke registered 259,702,784 parameters across Q4_0 dense and NVFP4 expert weights. Packed state was 211,008,512 bytes (exactly 6.5 bpw); state/master buffers were 1,249,819,648 bytes with zero reported alignment overhead. Whole-model Gemma training was not attempted: FP32 masters for all parameters exceed the two V100s.

## Model training checks

- Qwen FP16: all 752,393,024 selected parameters, context/batch/microbatch 256, accumulation 2, four training windows, two optimizer steps, one validation window, checkpoint save passed; validation loss 1.30407703.
- Qwen BF16: all 752,393,024 selected parameters, context/batch/microbatch 256, accumulation 1, two training windows, two optimizer steps, one validation window, checkpoint save passed; validation loss 1.32426238.
- Gemma mixed Q4_0/NVFP4: last-layer down projection and expert down projection selected on two V100s, accumulation 2, four training windows, two optimizer steps, one validation window, adapter and state save passed; validation loss 2.17961788.

A separate Qwen BF16 one-layer profile with accumulation 2 recorded `bada_fused` CUDA events for 3,670,016 elements (358.400 and 248.832 us), confirming model-level dispatch to the fused path. These two diagnostic samples are not a throughput benchmark.

These short runs establish execution, not convergence or generalization. The FP16 and BF16 runs use different accumulation counts and are not a comparative performance study.

## VF BF16 result

The local VF runtime was tested directly with the real BF16 FFN matrix [3584,1024] and BF16 synthetic activations. Against CUDA 12.9.2, the safe skinny n=8 path had zero differing output bits (0.182374 ms reference, 0.024781 ms VF, ten event-timed calls after three warmups). For n=64 and n=256, VF_SAFE=1 forwarded the call and preserved all bits.

With tensor cores enabled outside safe mode, n=64 differed in 196,966 FP32 outputs and n=256 in 787,485 outputs; maximum absolute differences were 2.42144e-8 and 2.60770e-8. Those paths are excluded from Bit-Exact training.

The VF-linked Qwen BF16 smoke used the safe launcher and matched the CUDA 12.9 model and full optimizer checkpoint SHA-256 exactly. VF counters show no BF16-specific calls in that full-context workload; the engine selects other compute paths. Thus there is no claim that VF BF16 kernels accelerated the end-to-end run. The direct skinny test is the actual BF16-kernel-use evidence.

## Reproduction

Existing build: `/mnt/openwebui/AIKAR/From-scratch/build-bada-cuda`. CPU build: sibling `build-bada-cpu`. All raw logs, checkpoint hashes, tensor selection metadata, and the matrix runner are in `/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-hbm`.

```sh
ctest --test-dir /mnt/openwebui/AIKAR/From-scratch/build-bada-cpu -R "^(test-opt-lowbit|test-arg-parser)$" --output-on-failure
CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92 BADA_TEST_GPU=1 experiments/bada/vf-safe.sh /mnt/openwebui/AIKAR/From-scratch/build-bada-cuda/bin/test-opt-lowbit /mnt/openwebui/AIKAR/From-scratch/artifacts/bada-hbm /mnt/openwebui/AIKAR/From-scratch/artifacts/bada-hbm/gemma-nvfp4.f32 128 704
python3 /mnt/openwebui/AIKAR/From-scratch/artifacts/bada-hbm/run-matrix.py
```

The current CUDA build links the VF cuBLAS 13 forwarders using CUDA 12.9 headers/compiler. Run it through `experiments/bada/vf-safe.sh` so those names resolve to the local VF variants, then to CUDA 12.9. To reproduce the link configuration:

```sh
cmake -S . -B /mnt/openwebui/AIKAR/From-scratch/build-bada-cuda -DCUDA_cublas_LIBRARY="$HOME/volta-forever/dist/forward/bf16tc/libcublas.so.13" -DCUDA_cublasLt_LIBRARY="$HOME/volta-forever/dist/forward/bf16tc/libcublasLt.so.13"
cmake --build /mnt/openwebui/AIKAR/From-scratch/build-bada-cuda --target test-opt-lowbit test-backend-ops test-arg-parser llama-finetune-qat -j 4
```

No controlled end-to-end speedup, hardware-counter HBM reduction, full-model Gemma fine-tune, long-horizon quality gain, or sanitizer pass is claimed. Source-level traffic removal and exact graph parity are distinct from those missing measurements.

## Subsequent BF16 accuracy work

[VF-BF16.md](VF-BF16.md) documents the optional 16-term/FP64 VF path and the measured numerical/latency tradeoff. The launcher still defaults to exact mode; `BADA_VF_BF16_MODE=accurate` permits the new path only for actual BF16 library operands.
