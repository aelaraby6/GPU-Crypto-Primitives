// Part A: SHA-256 primitives on one million elements (CPU vs GPU)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <ctime>
#include "cuda_utils.cuh"
#include "bitops.cuh"
#include "parts.h"

__global__ void primitivesKernel(const uint32_t* a, const uint32_t* b,
                                 const uint32_t* c, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = combine(a[i], b[i], c[i]);
}

static uint32_t xorshift32(uint32_t& s) {   // simple random generator
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

void partA() {
    printf("=== Part A: SHA-256 primitives ===\n");

    // small tests to make sure rotr is correct
    if (rotr(0x00000001u, 1) != 0x80000000u || rotr(0x12345678u, 8) != 0x78123456u) {
        printf("rotr self-test FAILED\n");
        exit(1);
    }
    printf("rotr self-test passed\n");

    const int n = 1 << 20;
    const size_t bytes = n * sizeof(uint32_t);

    uint32_t *h_a = (uint32_t*)malloc(bytes), *h_b = (uint32_t*)malloc(bytes);
    uint32_t *h_c = (uint32_t*)malloc(bytes), *h_out = (uint32_t*)malloc(bytes);
    uint32_t *h_ref = (uint32_t*)malloc(bytes);

    uint32_t seed = 2463534242u;
    for (int i = 0; i < n; ++i) {
        h_a[i] = xorshift32(seed);
        h_b[i] = xorshift32(seed);
        h_c[i] = xorshift32(seed);
    }

    // CPU reference + (approximate) timing
    clock_t t0 = clock();
    for (int i = 0; i < n; ++i) h_ref[i] = combine(h_a[i], h_b[i], h_c[i]);
    double cpu_ms = 1000.0 * (clock() - t0) / CLOCKS_PER_SEC;

    // GPU
    uint32_t *d_a, *d_b, *d_c, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));  CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));  CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c, bytes, cudaMemcpyHostToDevice));

    const int threads = 256, blocks = (n + threads - 1) / threads;
    primitivesKernel<<<blocks, threads>>>(d_a, d_b, d_c, d_out, n);   // warm-up
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    primitivesKernel<<<blocks, threads>>>(d_a, d_b, d_c, d_out, n);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float gpu_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, s, e));

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    int mismatches = 0;
    for (int i = 0; i < n; ++i) if (h_out[i] != h_ref[i]) ++mismatches;

    printf("n = %d, mismatches = %d -> %s\n", n, mismatches, mismatches == 0 ? "PASSED" : "FAILED");
    printf("CPU: %.3f ms | GPU kernel only: %.3f ms\n", cpu_ms, gpu_ms);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
    free(h_a); free(h_b); free(h_c); free(h_out); free(h_ref);
}
