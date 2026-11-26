#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// Bitwise functions that run on CPU and GPU from the same code
__host__ __device__ inline uint32_t rotr(uint32_t x, uint32_t n) {
    n &= 31;
    return (x >> n) | (x << ((32 - n) & 31));
}
__host__ __device__ inline uint32_t Ch (uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (~x & z); }
__host__ __device__ inline uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }
__host__ __device__ inline uint32_t Sigma0(uint32_t x) { return rotr(x, 2)  ^ rotr(x, 13) ^ rotr(x, 22); }
__host__ __device__ inline uint32_t Sigma1(uint32_t x) { return rotr(x, 6)  ^ rotr(x, 11) ^ rotr(x, 25); }
__host__ __device__ inline uint32_t sigma0(uint32_t x) { return rotr(x, 7)  ^ rotr(x, 18) ^ (x >> 3); }
__host__ __device__ inline uint32_t sigma1(uint32_t x) { return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10); }

// Mix all outputs into one value (a checksum) so they are easy to compare
__host__ __device__ inline uint32_t combine(uint32_t a, uint32_t b, uint32_t c) {
    return Ch(a, b, c) ^ Maj(a, b, c) ^ Sigma0(a) ^ Sigma1(b) ^ sigma0(c) ^ sigma1(a);
}
