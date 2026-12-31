# BADA Gen57 production work

This directory freezes genome `4dfccdc7776d9c644eac`, reproduces its evaluator, and validates a CPU reference and a fused SM70 packed implementation. It does not start an evolutionary search. BARAM implementation, CLI selection and active tests are removed; original research records remain at `~/research/bada-mixed-precision/artifacts/bada_baram_modular_20261230`.

Read [the exact algorithm and layout](ALGORITHM.md), [the results directory](results), and [the research report](REPORT.md). Results are observations, not a claim that BADA beats AdamW in language-model training.

## Build and tests

`build.sh` compiles the standalone CUDA replay library, the CPU engine tests and a callable CPU reference. Build outputs are placed on the training volume to avoid the nearly full root disk. Override `BADA_BUILD_ROOT`, `BADA_CUDA_HOME`, and `BADA_NVCC_HOST` when moving machines. Python runners require the existing research environment's Python 3.12 and NumPy; no new packages are installed.

```sh
experiments/bada/build.sh
cmake -S . -B /mnt/openwebui/AIKAR/From-scratch/build-bada-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/home/user/aikar-engine/vendor/volta-forever/toolkits/cuda-12.9.2/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 '-DCMAKE_CUDA_FLAGS=-isystem /home/user/volta-forever/scripts/nvcc-host' -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CCACHE=OFF -DGGML_CUDA_FA=OFF -DGGML_CUDA_FA_QUANTS=f16-f16 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build /mnt/openwebui/AIKAR/From-scratch/build-bada-cuda --target test-opt-lowbit llama-finetune-qat -j 4
CUDA_VISIBLE_DEVICES=GPU-273978e4-75bc-9522-1b04-2f7314704d05 BADA_TEST_GPU=1 /mnt/openwebui/AIKAR/From-scratch/build-bada-cuda/bin/test-opt-lowbit /mnt/openwebui/AIKAR/From-scratch
```

The existing lowbit test covers arbitrary tails, a direct QAT graph through 180 steps and a restart, optimizer integration, checkpoint continuation, malformed checkpoints and state memory accounting. Checkpoint files are optimizer-only; save model weights and LR scheduler state alongside them. The QAT trainer uses its existing model/master/optimizer GGUF checkpoint path. CUDA 13's compute-sanitizer on this installation does not support V100, so a sanitizer pass is not claimed.

## Frozen and independent validation

Pin by GPU UUID because CUDA ordinal order differs from nvidia-smi order on this machine.

```sh
CUDA_VISIBLE_DEVICES=GPU-273978e4-75bc-9522-1b04-2f7314704d05 OPENBLAS_NUM_THREADS=1 python3.12 experiments/bada/reproduce.py
CUDA_VISIBLE_DEVICES=GPU-273978e4-75bc-9522-1b04-2f7314704d05 OPENBLAS_NUM_THREADS=1 python3.12 experiments/bada/verify.py
CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92 OPENBLAS_NUM_THREADS=1 python3.12 experiments/bada/verify_reference.py
CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92 OPENBLAS_NUM_THREADS=1 python3.12 experiments/bada/independent_profile.py
```

`reproduce.py` reruns singleton data901/init71 and two new data/init pairs with fresh FP32 AdamW baselines. `verify.py` compares packed CUDA with the frozen evaluator at 1/180/720/2160 steps for three seeds, records decoded momentum distortion against an unquantized EMA with the same restarts, checks tails/NaN/Inf and split continuation across a restart, then runs two 100000-step heavy-tail gradient streams. `verify_reference.py` compares CPU and fused CUDA directly with the original evaluator through 100000 steps for two additional replay seeds. Its largest temporary host gradient array is about 1.8 GiB; it does not write that array to disk. `independent_profile.py` tests a different 40-24-5 tanh neural architecture and probabilistic Student-t teacher data. This is a quality test, not a GPU throughput benchmark.

The original post-selection verification files were empty. A new seed on the old hetero generator is independent of selection but is not an unseen model profile. The tanh profile is a distinct additional test. No unseen real language-model validation is inferred from either one.

## Existing 6M training environment

`results/training_assets.json` records the actual 6,822,950-element GGUF and dataset hashes. The existing trainer uses Q4_0 fake-quantized model weights plus FP32 master weights for AdamW STE; this is the shared model representation for the new comparisons. FP32 master weights are reported separately from optimizer state. INT8 means Q8_0 moments including block scales (17 bpw), not 16 bpw. The old BADA9 baseline retains its CPU update and persistent CPU state; its transport cost and lower GPU-resident master memory must be disclosed.

The rebuilt engine exceeds the 16,000 MiB cap at parallel108 and parallel96. The common comparison uses parallel92 and accumulation5. In one-update boundary probes, AdamW passed parallel94 and exceeded the cap at95; BADA, INT8 and BADA9 passed95 and failed or exceeded the cap at96. These are workload-specific boundaries, not universal maximum batches. The primary and maximum-batch 600-second runs are separate.

`benchmark.py` runs all four modes with identical model bytes, seed42, deterministic data order, validation split, context512, constant LR, wd=0.01 and batch configuration. It hashes the binary, model and data, writes exact commands, samples GPU VRAM at 250 ms, refuses to overwrite runs, checks disk free space and limits output to final checkpoints. Run smoke before a longer comparison:

```sh
python3.12 experiments/bada/benchmark.py --comparison smoke --parallel 4 --accum 1
python3.12 experiments/bada/benchmark.py --comparison equal-work --parallel 92 --accum 5 --steps 20
python3.12 experiments/bada/benchmark.py --comparison equal-time --parallel 92 --accum 5 --seconds 600
```

Equal-time uses the existing `QAT_TRAIN_SECONDS` engine timer, after initial evaluation, and stops at an optimizer boundary. Report actual elapsed training time and overshoot; never relabel a shorter run as 600 seconds. Initialization and final checkpoint time are separate wall time. Each mode uses one V100; the two UUID-pinned devices can run separate modes concurrently, followed by device-swapped repeats when needed. The memory cap applies equally to all modes. Compare maximum feasible batches in separate runs with `--parallel`; do not mix these with the equal-batch results. LR grids use `--lr` and separate output directories; shared-LR results and tuning results remain separate. No new genomes are generated.

Large benchmark logs/checkpoints stay in `/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production`, not in this repository. The scripts stop below 3 GiB free and never delete original experiments. A conservative final checkpoint allowance is 87 MB per run plus logs; the initial benchmark output allowance is 4 GiB. Root disk had about 5.5 GiB free and the training volume about 100 GiB free at start.

## Bounded tuning and kernel profiling

`benchmark_matrix.py --gpu 0` and `--gpu 1` wait for the primary 600-second comparisons, then run each mode at its feasible maximum batch for 600 seconds. They use the same three-point LR grid [0.0003,0.001,0.003] at parallel92, accumulation5 and20 updates; the0.001 run is reused from the primary equal-work comparison. In the completed campaign, sustained INT8 at parallel95 exceeded the shared16,000MiB cap by2MiB and therefore used parallel94. This is a finite hyperparameter comparison, not genome exploration. Selecting on validation does not make the selected score an independent test result.

`--profile-events` disables CUDA graph capture and records a synchronized CUDA event around each optimizer tensor update. This profiling overhead changes end-to-end timing, so profiling runs remain separate from throughput runs. CPU BADA9 uses a host timer. Nsight Systems2026.5.2 produced an empty CUDA kernel trace on this installation; no Nsight kernel statistics are claimed. `parse_results.py` aggregates measured events and retains missing values as null. `plot_results.py`, using the system Python and matplotlib, exports PNG/PDF figures from the raw records.

The current training engine also required a shared matmul backward fix for broadcast batch dimensions. The old binary completed a one-update control, while the rebuilt engine initially asserted on a fourth batch dimension. The fix reduces consecutive broadcast groups along both batch dimensions. Finite-difference tests cover third-, fourth-, and simultaneous-axis repeats on CPU and CUDA; the real model is then exercised with all four optimizers. Treat old-binary benchmarks as historical evidence, not paired comparisons against the new binary.

`momentum_distortion.py` uses the CPU reference to separate representation error from implementation parity. Across the recorded replay seeds/horizons, exact packed-evaluator agreement coexists with about9.34%-20.17% decoded-momentum error against a dense EMA with the same restart schedule. These are different metrics.

`benchmark_finish.py --gpu 0` and `--gpu 1` wait for the LR grid, then perform isolated repeats of the20-update shared-LR comparison and frozen-checkpoint evaluation with a common inference batch. `summarize.py` creates `MEASURED.md`, CSV/JSON summaries and a validation-selected LR table from completed raw results. It excludes failed runs from successful comparisons and labels the first-pass timing interference.

## Current status

The bounded follow-ups are complete: the 600-second maximum-batch comparisons, the full LR grid [0.0003,0.001,0.003], isolated equal-work repeats and uniform frozen-checkpoint evaluation. The epochs0 validation path was fixed to allow zero epochs with zero warmup and the trainer was rebuilt. No benchmark process is active currently. The optional real-model run beyond step120 was intentionally not added; the direct optimizer test crossing119->128 and the100000-step replay remain the restart evidence.

Both V100s were used concurrently through the normal driver cooling and protection path during the follow-up campaign, reaching82-83C with active SW Thermal Slowdown. Per-run and 5-second temperature/clock records are retained in the raw artifact directory. Thermal telemetry prevents treating the observed wall-clock differences as optimizer-caused speedups. No fan, power, clock or driver setting was changed. The first equal-work AdamW timing also briefly overlapped a lowbit integration test, as recorded in `results/concurrency_audit.json`.

## Bit-exact memory traffic follow-up

See [HBM.md](HBM.md) for the eight-type training/writeback changes, real-weight byte comparisons, measured graph timings, model smoke runs, memory accounting and VF BF16 limitations. The safe VF launcher is `vf-safe.sh`; it requires linking the CUDA build to the VF forwarders as documented there.

See [VF-BF16.md](VF-BF16.md) for the later investigation of cuBLAS parity, the optional VF BF16 accuracy path and its layer-level BADA propagation tests.
