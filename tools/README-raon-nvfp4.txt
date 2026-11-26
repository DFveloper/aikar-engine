Raon-1-mini standard llama.cpp NVFP4 repack

Artifact: /mnt/openwebui/AIKAR/Raon-1-mini/output/Raon-1-mini-NVFP4.gguf
Source: https://huggingface.co/KRAFTON/Raon-1-mini-nvfp4
Source revision: f6962d7a7d498fbb32347514e5f254b1b577b7b8
License: Apache-2.0 (../source/LICENSE)

This is a standard GGUF NVFP4 file, with 36 bytes per 64 weights.
There is no AIKAR-specific row header. Quantization version is 2.
NVFP4 weights use 4.5 BPW, including the original E4M3 block scales.
The full mixed-precision model is approximately 4.90 BPW, including metadata.
The standard NVFP4 layout is shared with upstream llama.cpp.
Raon execution requires the Raon architecture changes from KRAFTON's
raon-1-mini branch, integrated into /home/user/aikar-engine.

No weight quantizer or calibration pass was used.
FP4 codes and block scales are preserved exactly, with a reversible bit permutation.
Original global scales are retained as .scale tensors; expert scales follow expert IDs.
Original .input_scale tensors are retained.
BF16 embedding and other BF16 tensors retain their original bytes.
The FP8 output weight retains its original E4M3 bytes. Its E8M0 scales are
stored as exactly equivalent F32 powers of two in output.block_scale.
Small mHC scale/bias arrays are concatenated and exactly promoted from BF16 to F32.
MLA K/V matrices are split and transposed without changing values.
A_log is stored unchanged; -exp(A_log) is computed by the runtime.
BF16 norm and convolution weights are cast by the runtime when needed.

Raon-1-mini-NVFP4.verification.json records the exhaustive source comparison.
Raon-1-mini-NVFP4.manifest.json maps output tensors to source tensors and hashes.
Raon-1-mini-NVFP4.gguf.sha256 records the complete file checksum.
The original source shards and their verified Hugging Face LFS hashes remain in ../source.

Reproduce with the integrated engine:
python3 /home/user/aikar-engine/tools/repack_raon_nvfp4.py --source /mnt/openwebui/AIKAR/Raon-1-mini/source --output /path/to/Raon-1-mini-NVFP4.gguf

Verify an existing file:
python3 /home/user/aikar-engine/tools/repack_raon_nvfp4.py --source /mnt/openwebui/AIKAR/Raon-1-mini/source --output /path/to/Raon-1-mini-NVFP4.gguf --verify-only

Run layout/bit-preservation tests:
python3 /home/user/aikar-engine/tools/test_raon_nvfp4_repack.py
