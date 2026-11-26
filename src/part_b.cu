// Part B: Toy Proof-of-Work (simple hash for learning, NOT secure!)
#include <cstdio>
#include <cstdint>
#include "cuda_utils.cuh"
#include "toy_hash.cuh"
#include "parts.h"

// Each thread tries one nonce. If the hash has at least zero_bits leading
// zeros we record the smallest successful nonce with atomicMin.
__global__ void mineKernel(uint32_t data, uint32_t zero_bits,
                           uint32_t start, unsigned int* best) {
    uint32_t nonce = start + blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = toy_hash(data, nonce);
    if ((uint32_t)__clz(h) >= zero_bits) {      // __clz = count leading zeros
        atomicMin(best, nonce);
    }
}

void partB() {
    printf("\n=== Part B: Toy mining ===\n");
    const uint32_t data = 0xCAFEBABEu;
    const uint32_t total = 1u << 24;            // 16 million attempts
    const int threads = 256;
    const int blocks = total / threads;

    for (uint32_t zero_bits = 8; zero_bits <= 20; zero_bits += 4) {
        unsigned int h_best = 0xFFFFFFFFu;
        unsigned int* d_best;
        CUDA_CHECK(cudaMalloc(&d_best, sizeof(unsigned int)));
        CUDA_CHECK(cudaMemcpy(d_best, &h_best, sizeof(unsigned int), cudaMemcpyHostToDevice));

        cudaEvent_t s, e;
        CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
        CUDA_CHECK(cudaEventRecord(s));
        mineKernel<<<blocks, threads>>>(data, zero_bits, 0, d_best);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));

        CUDA_CHECK(cudaMemcpy(&h_best, d_best, sizeof(unsigned int), cudaMemcpyDeviceToHost));

        if (h_best == 0xFFFFFFFFu) {
            printf("zero_bits=%2u : no nonce found in %u tries (%.2f ms)\n", zero_bits, total, ms);
        } else {
            uint32_t h = toy_hash(data, h_best);      // verify on the CPU
            bool ok = (h == 0) ? true : (__builtin_clz(h) >= (int)zero_bits);
            printf("zero_bits=%2u : nonce=%u hash=0x%08X verify=%s (%.2f ms)\n",
                   zero_bits, h_best, h, ok ? "OK" : "BAD", ms);
        }
        CUDA_CHECK(cudaFree(d_best));
        CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
    }
}
