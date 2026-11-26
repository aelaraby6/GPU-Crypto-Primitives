# gpu-crypto-primitives

SHA-256 core functions (Ch, Maj, Σ0, Σ1, σ0, σ1) on the GPU with CPU verification,
plus a toy proof-of-work nonce search using `atomicMin`.

> Educational only: the toy hash in Part B is NOT secure.

## Structure
- `include/cuda_utils.cuh` : CUDA_CHECK macro
- `include/bitops.cuh`     : rotr, Ch, Maj, Σ, σ, combine (host + device)
- `include/toy_hash.cuh`   : toy hash for Part B
- `src/part_a.cu`          : Part A (primitives kernel, CPU vs GPU)
- `src/part_b.cu`          : Part B (mining kernel)
- `src/main.cu`            : entry point

## Build & run (Colab, T4)
```
!make
!./gpu_crypto
```
