# Volta FP4 and FP8 GEMM

## Scope and selection

Build with CUDA 11.8 or 12.x and an unmodified CUTLASS 3.5.1 checkout. Set `GGML_CUDA_VOLTA_CUTLASS` to the checkout root. Each SM70 object target patches its own build-directory headers. FP4 loads A/B at K0/K2 and stores to shared memory at K4/K6. FP8 keeps the cooperative pipeline and the existing W8A8 and W8A16 selection via `GGML_CUDA_VOLTA_FP8`. The unconfigured build omits both targets.

The [direct-weight eligibility rules](CUDA-VOLTA-NVFP4.md) still apply. Request Q4 on source 1 or use `GGML_CUDA_NVFP4_VOLTA=1` for unspecified precision. For model inference with Volta Q4 enabled, leave `GGML_CUDA_VOLTA_FP4` unset. The default converts eligible weights to Native Prefold in their GGML allocations on upload. The selector changes the implementation within Q4 and preserves the existing activation precision policy. In a separate Lumen check, switching from unspecified precision without Q4 opt-in to Q4 changed 51 of 511 prefill top-1 tokens. These precision choices are not interchangeable.

| Value | Dense behavior |
|---|---|
| unset | Native GEMV and small GEMM, CUTLASS at M >= 512 when `GGML_CUDA_NVFP4_VOLTA=1`. With explicit per-op Q4 alone the backend packs on demand because the precision is unknown at upload. |
| 0 | Original direct-weight kernels |
| auto | Warp8 for M and N multiples of 128, padded K-major otherwise |
| cache | Force native storage including explicit per-op Q4, CUTLASS at M >= 128 |
| r2p | Compact K-major with independent template masks for A and B. Only A needs masking for aligned N |

The CUTLASS route requires M and N at least 128, K divisible by 64, N divisible by 4, a 16-byte aligned output and valid launch bounds. Smaller matrices, odd N and expert routing retain the existing small, Split-K and grouped kernels. Expert data stays in GGML format. R2P can be selected explicitly to avoid padding. No new grouped CUTLASS kernel is enabled.

## Representation and lifetime

GGML stores four unsigned E4M3 bytes and 32 packed E2M1 bytes per 64 values. Each internal operand has K/8 planes of 32-bit words and K/16 planes of prefolded bytes. The bit embedding combines BREV and PRMT with packed half multiplication before the FP32-accumulating Volta MMA. The scale byte encodes the half bits of E4M3 times 128 shifted right seven bits. Raw 0x7f maps to zero before masking the high bit. The eight subnormal/zero entries have explicit encodings. The output operator applies the factor 128, per-row activation gain and optional scalar weight factor in the direct kernel's order.

K-major planes span physical rows. Warp8 groups eight rows before advancing through planes. At upload, aligned N selects Warp8 and other eligible N selects padded K-major. M tails use zero-padded activations in the same layout as the weights. Lookup verifies the dimensions and layout before reuse. Activation packing combines quantization, bit embedding, scale folding, layout writes and zero extension after the row maximum reduction. The padded weight packer writes zero words and scales outside N. The output iterator predicates logical M and N directly. No global FP16 expansion or crop pass is used.

For physical sizes MP and NP the two packed operands consume `9*(MP+NP)*K/16` bytes. Padding costs `9*(MP-M+NP-N)*K/16` bytes, including 292608 bytes at 2049 x 4096 x 4096. Each representation costs 4.5 bits/value before padding. The CUDA allocation includes any extra rows. A full upload uses a temporary conversion allocation for one matrix and an invalid-scale flag. The backend frees it before returning. Only dimensions and addresses remain in the buffer metadata. Noncanonical scale bytes (127 through 255) would lose information during folding, so the backend leaves the whole tensor in GGML format. The same fallback applies if conversion scratch is unavailable at upload.

Single-token MMVQ uses the original Q8_1 activation quantizer. Eight adjacent Warp8 rows share a 32-byte sector. BREV exposes the second four codes and PRMT selects signed E2M1 bytes in half units from register constants. DP4A accumulates integer products per 16 values. The scale is the embedded half times 2^-8 to compensate for the fold and doubled E2M1 values. The kernel preserves the four SM70 partial sums, warp reduction order, scalar gains, bias and GLU. Explicit Q4 uses the original split count and MMA order with native word loads, packed HMUL2 and FP32 accumulation.

Raw readback, partial modification and unsupported graph consumers restore GGML bytes in the same allocation using temporary device scratch. The tensor stays in GGML layout until a subsequent complete upload. Backend copies involving native storage use the generic tensor transfer path. Layout changes invalidate captured graph properties before reuse. Use backend APIs for access, or select mode 0 for direct access to raw device storage. Grouped MoE weights retain their original format.

## Reproduction

The scripts select only GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92. They do not set clocks or power limits. Run from the repository root. The validation script creates a separate results directory and uses about 1 GiB for the optional raw reference logits. The fixture script creates a separate file using local weights and the GGML reference quantizer.

```sh
CUTLASS="$HOME/volta-fp8/cutlass-3.5.1" tests/validate-volta-lowp.sh
PYTHONPATH=gguf-py python3 tests/volta-lumen-fixture.py /mnt/data/AIKAR/Lumen-2.6-Flare/Lumen-2.6-Flare-it-fixed-mxfp4.gguf build-volta-fp8/lumen.gguf build-volta-fp8/bin/libggml-base.so
SKIP_BUILD=1 MODEL=build-volta-fp8/lumen.gguf tests/validate-volta-lowp.sh
tests/trace-volta-lowp.sh
tests/replay-volta-fp4.sh
```

The trace script uses nvprof on CUDA 12.4. Replay uses the newest local experiment binaries under `~/volta-fp4/fp8-backport`. For NCU with authorized counter access set `NCU=1` for validation and run `tests/profile-volta-fp8.sh`. Keep results from profiled runs separate from wall times.

## V100-SXM2-16GB results

Measured on SM70 with CUDA 12.4.131 and driver 580.196.07 at the existing 150 W limit. Clocks were unlocked. These are single-device measurements.

### Native Prefold GEMV and small GEMM

The comparison used the library at 8a200d2be with its persistent mirror and the native implementation. Both used `GGML_CUDA_NVFP4_VOLTA=1` with the implementation selector unset. Run `llama-bench -m "$MODEL" -ngl 99 -p 64,512,1024 -n 64 -r 5 -o jsonl` on the mixed Lumen fixture below. Throughput includes inference dispatch and quantization. It excludes loading.

| Workload | Mirror tokens/s | Native tokens/s |
|---|---:|---:|
| pp64 | 3974 +/- 658 | 4212 +/- 813 |
| pp512 | 11607 +/- 552 | 12020 +/- 577 |
| pp1024 | 12155 +/- 524 | 12205 +/- 510 |
| tg64 | 119.69 +/- 0.56 | 123.90 +/- 0.37 |

The tg64 gain was 3.5%. Prefill differences were within run variation. Device-wide memory during decode settled at 2860 and 1682 MiB respectively. Sampled maxima over the benchmark were 3388 and 2210 MiB. The 150 ms sampling interval can miss short allocations.

The median of three GGML graph benchmarks follows in microseconds per call, with six warmups and 30 timed iterations per run. Use `test-volta-nvfp4 --bench-gemv 1 N K` for Q8_1 activations or `--bench-backend M N K` for Q4. The isolated long, narrow GEMV regressed even after specializing K and increasing the CTA to 512 threads. The model aggregate includes gated and ungated calls.

| Activation | M | N | K | Mirror us | Native us |
|---|---:|---:|---:|---:|---:|
| Q8_1 | 1 | 12288 | 1536 | 43.7 | 36.2 |
| Q8_1 | 1 | 1536 | 6144 | 20.5 | 23.6 |
| Q8_1 | 1 | 4096 | 4096 | 32.0 | 31.8 |
| Q4 | 1 | 4096 | 4096 | 61.1 | 46.5 |
| Q4 | 7 | 4096 | 4096 | 64.1 | 50.1 |
| Q4 | 32 | 4096 | 4096 | 85.2 | 63.4 |
| Q4 | 64 | 4096 | 4096 | 101.6 | 89.9 |
| Q4 | 128 | 4096 | 4096 | 194.1 | 168.7 |

Nsight Systems CUDA tracing of tg16 with one repetition recorded 240 NVFP4 GEMV launches in each trace, totaling 4.272 ms and 3.309 ms. Maximum registers per thread across these kernels fell from 105 to 56. Both traces had 315 upload repacks. Repack kernel time rose from 14.603 to 15.729 ms, excluding allocation, copies and synchronization. The native trace had no reverse conversions. The ungated Warp8 short-row SASS has 16 BREV, 160 PRMT, 32 IDP.4A and no LDL or STL instructions. NCU returned ERR_NVGPUCTRPERM. No hardware counter estimates are inferred from these timings.

The 511 scored Lumen positions in each of prefill and decode matched the saved baseline with zero maximum logit difference, KLD 0, cosine 1, zero top-1 flips and zero changed vectors. The five FP4 modes passed the backend suite. Native memcheck reported zero errors. The GEMV readback test covers K of 64, 192, 1536, 4096 and 6144 at N of 128 and 132. It compares the graph output to the same graph after restoration and checks the original weight bytes. The trace script verifies one upload and 36 native GEMV calls for each storage layout.

### Upload-time mirror verification at 8a200d2be

With `GGML_CUDA_NVFP4_VOLTA=1` and the kernel selector unset, nvprof recorded one repack and 36 CUTLASS launches per graph benchmark at M=2049, K=4096 and N=4096 or 4100. Simulating 512 MiB free through a process-local cudaMemGetInfo test double at N=4096 yielded zero repacks and 36 direct launches. The backend suite and Compute Sanitizer memcheck passed on the default. Comparing the saved Lumen raw logits against the direct Q4 reference with `cmp` gave identical bytes for both prefill and decode.

Five llama-bench repetitions on the same Lumen fixture gave 12029 vs 10546 tokens/s for pp512, 12325 vs 10887 for pp1024 and 119.94 vs 119.80 for tg32 (default vs direct Q4). These timings exclude model loading.

### Dense GGML and kernel timings

The following tables capture the original integration at 014a7753a. That version repacked M-tail weights into temporary K-major storage even in cache mode. The current default reuses the uploaded layout across prompt lengths.

F32 inputs and a scalar weight scale. Graph time includes dispatch, activation quantization, any per-call weight repack and synchronization, averaged over 30 calls after six warmups. The upload column is one host-to-device weight write including any mirror creation. Extra VRAM is the device free-memory change from before upload to after warmup, including pool granularity.

| M x N x K | Mode | Upload ms | Graph ms | Effective TFLOPS | Extra MiB |
|---|---|---:|---:|---:|---:|
| 2048 x 4096 x 4096 | 0 | 1.121 | 1.8832 | 36.492 | 8 |
| same | auto | 1.130 | 1.5080 | 45.571 | 16 |
| same | cache | 4.810 | 1.3588 | 50.575 | 18 |
| 2049 x 4096 x 4096 | 0 | 1.117 | 1.8823 | 36.527 | 8 |
| same | auto | 1.457 | 1.6404 | 41.911 | 16 |
| same | cache | 3.006 | 1.6413 | 41.889 | 26 |
| 2049 x 4100 x 4096 | 0 | 1.079 | 1.9715 | 34.907 | 8 |
| same | auto | 1.158 | 1.6507 | 41.691 | 18 |

GPU trace medians exclude preprocessing and dispatch. Each entry is the median of five runs dropping six warmups per run, with 30 timed kernels for FP4 or 50 for FP8.

| GGML kernel | M | N and K | TFLOPS |
|---|---:|---:|---:|
| Warp8 | 2048 | 4096 | 59.565 |
| Padded | 2049 | 4096 | 53.197 |
| R2P M-tail | 2049 | 4096 | 47.096 |
| W8A8 | 2048 | 4096 | 62.837 |
| W8A16 | 2048 | 4096 | 61.459 |

The archived FP8 kernel medians were 62.811 and 61.496. The observed changes are under 0.1% each. FP8 whole-graph results for F32 activations were 49.660 and 47.919 effective TFLOPS. The separate 4-expert 129 x 260 x 192 checks had matched-operand relative L2 errors of 1.34e-7 and 3.66e-7 respectively.

Standalone scaled runs at 2048 x 4096 x 4096 with 30 repetitions gave Warp8 60.177, split-prefetch aligned 57.525, split-prefetch R2P 48.104 and the 128 x 64 CTA 53.531 TFLOPS. The runs used warp8_prefold.d0SANt, split_prefetch.VAcoNJ/0-2 and tile_occupancy.CkP29p/A. No diagnostic or noscale numbers are included.

### Seven independent tail comparisons

K was 4096. These are whole-graph times from replay with temporary repacking. The tested shapes were selected for this integration. The earlier 1.2541x kernel-only maximum is a separate measurement.

| M | N | Padded ms | R2P ms |
|---:|---:|---:|---:|
| 513 | 4096 | 0.5376 | 0.5786 |
| 1025 | 4096 | 0.9080 | 0.9873 |
| 1537 | 4096 | 1.2735 | 1.3931 |
| 2049 | 4096 | 1.6411 | 1.8076 |
| 2049 | 4100 | 1.6518 | 1.8442 |
| 3073 | 4096 | 2.0681 | 2.2848 |
| 4095 | 4092 | 2.8223 | 3.1566 |

### Lumen inference and accuracy

The local Lumen 2.6 Flare IT fixed MXFP4 GGUF was converted into a mixed evaluation copy. The fixture dequantizes eligible 2D MXFP4 block matrices and requantizes them using GGML NVFP4 with external scale 1. Embeddings and other tensors keep their original representations. A second conversion produced a byte-identical file. All comparisons use this same converted checkpoint. These results do not measure quality loss from the conversion itself.

Mean tokens/s and sample standard deviation over three llama-bench repetitions with 99 GPU layers follow. Model loading is excluded.

| Workload | Direct | Temporary repack | Warp8 cache |
|---|---:|---:|---:|
| pp512 | 10561 +/- 636 | 10570 +/- 885 | 11880 +/- 1139 |
| pp1024 | 10907 +/- 408 | 10877 +/- 608 | 12286 +/- 733 |
| tg32 | 119.99 +/- 0.92 | 119.24 +/- 0.88 | 119.77 +/- 0.76 |

Cache prefill means were 12.5% and 12.6% higher than direct. Decode uses the existing path and the differences fall within run variation. With repeated repacking, the model prefill means stayed close to direct. In a separate pp1024/tg64 run, device-wide memory samples during decode settled at 1682 MiB direct and 2860 MiB cached. The difference was 1178 MiB. A CUDA-only Nsight Systems pp512 trace showed 315 weight repacks (14.607 ms GPU time) before the first GEMM. The trace contained 135 CUTLASS calls (16.925 ms), 135 activation packs (3.231 ms) and 135 row reductions (1.151 ms). These totals include warmup.

The raw-logit test used the first 1024 tokens of README.md, token hash 3020910536955784138, scoring positions 512 through 1022 against the direct path. Decode was teacher forced. Each comparison had 511 positions with zero top-1 token flips and zero changed logit vectors across the full vocabulary. The latter also rules out any ranking flips on these inputs.

| Cached vs direct | Mean KLD | Mean cosine | Maximum absolute difference | PPL |
|---|---:|---:|---:|---:|
| Prefill | 0 | 1 | 0 | 18.231101 |
| Decode | 0 | 1 | 0 | 16.230724 |

The four GGML FP4 modes passed the backend suite, including F16 and F32, dynamic and calibrated gains, scale-code coverage, zero, subnormal and extreme values, graph replay, readback after partial writes and memset, and expert routing with skew and skipped slots. FP8 exact tests covered all 256 byte values with zero matched-reference error in both modes. The standalone r2p_specialized.JZG1mA binaries passed 40/40 archived shapes. The padded_aligned.itBfWZ binary passed 24/24 replay cases. Compute Sanitizer memcheck reported zero errors for cache and R2P. Initcheck reported zero errors for the 2049 x 4100 x 4096 padded graph.

### SASS and profiling limits

The integrated SM70 object had zero ptxas spill loads/stores for all four variants. Static counts from cuobjdump per function were 16 BREV, 33 PRMT, 64 HMUL2, 512 HMMA and zero LDL/STL. The register counts were 228 Warp8, 225 padded, 218 M-tail and 221 general. R2P instruction counts were respectively 0, 0, 2 and 4. The physical stride removes row masking from the padded mainloop. The final store still uses logical bounds.

NCU 2024.1.1 refused fresh counter collection with ERR_NVGPUCTRPERM. No system settings were changed. The following numbers come only from archived reports in ~/volta-fp4/fp8-backport/prefold_results.H0r2BT at M=2048. K-major recorded 1.17 ms, 77.63% SM throughput, 5.30% DRAM throughput and 225 registers. R2P recorded 1.40 ms, 64.42% SM throughput, 4.40% DRAM throughput and 221 registers. Both had low DRAM throughput and the masked run showed lower SM utilization. This is consistent with the measured benefit of removing masks but does not isolate their cost. The separate ~/volta-fp8/llama_compare/memory_profile/ours_m2048.ncu-rep recorded 220 registers and 12.04% achieved occupancy for an earlier FP8 kernel. A new counter comparison requires counter access.

The test scope was one SM70 device and one mixed Lumen checkpoint. The reference performance maxima are not guarantees for other clocks, model layouts or GPUs.
