# Gemma 4 NVFP4 performance work

## Scope

Track Gemma 4 NVFP4 kernel and model-serving work here. The canonical CUDA implementation and historical measurements are in [CUDA-VOLTA-NVFP4.md](../../backend/CUDA-VOLTA-NVFP4.md). That report includes a V100 kernel harness, correctness and sanitizer results, partial-offload model throughput, quality limitations and unavailable occupancy counters.

## Current record

This directory is the index for future task-specific additions. Reuse the canonical report rather than copying its historical measurements. New experiments must identify the exact Gemma 4 checkpoint and NVFP4 conversion, offload split, KV format, active experts, prompt/decode workload, hardware and quality comparison.
