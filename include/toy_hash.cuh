#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// Simple bit-mixing hash for learning. NOT secure!
__host__ __device__ inline uint32_t toy_hash(uint32_t data, uint32_t nonce) {
    uint32_t h = data ^ 0x9e3779b9u;
    h ^= nonce;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}
