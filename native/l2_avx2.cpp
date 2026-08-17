// Reference AVX2 L2² kernel (x86_64). The Rust engine mirrors this in
// engine/src/distance.rs via std::arch::x86_64 intrinsics.
//
// Compile (optional):
//   cl /O2 /arch:AVX2 /c l2_avx2.cpp
//
#include <immintrin.h>
#include <stddef.h>

// Calculates L2 distance squared for 384-dimensional vectors using AVX2.
// Omits sqrt — only relative order matters for HNSW ranking.
float l2_sq_distance_avx2(const float* pVect1, const float* pVect2, size_t dim) {
    __m256 sum = _mm256_setzero_ps();

    for (size_t i = 0; i < dim; i += 8) {
        __m256 v1 = _mm256_loadu_ps(pVect1 + i);
        __m256 v2 = _mm256_loadu_ps(pVect2 + i);
        __m256 diff = _mm256_sub_ps(v1, v2);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }

    float buffer[8];
    _mm256_storeu_ps(buffer, sum);

    float final_dist = 0;
    for (int i = 0; i < 8; ++i) {
        final_dist += buffer[i];
    }
    return final_dist;
}
