#pragma once
// Distance kernels: scalar always available; AVX2 used when compiled with
// -mavx2 (or /arch:AVX2). Same-signature pairs so the index can hold a
// function pointer chosen once at construction.

#include <cstddef>
#include <cmath>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace hnswlite {

using dist_fn = float (*)(const float*, const float*, std::size_t);

inline float l2_scalar(const float* a, const float* b, std::size_t d) {
    float s = 0.f;
    for (std::size_t i = 0; i < d; ++i) {
        const float diff = a[i] - b[i];
        s += diff * diff;
    }
    return s;
}

inline float ip_scalar(const float* a, const float* b, std::size_t d) {
    float s = 0.f;
    for (std::size_t i = 0; i < d; ++i) s += a[i] * b[i];
    return 1.f - s;  // convert similarity to a distance
}

#if defined(__AVX2__)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

inline float l2_avx2(const float* a, const float* b, std::size_t d) {
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        const __m256 diff = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(diff, diff, acc);
    }
    float s = hsum256(acc);
    for (; i < d; ++i) {  // tail
        const float diff = a[i] - b[i];
        s += diff * diff;
    }
    return s;
}

inline float ip_avx2(const float* a, const float* b, std::size_t d) {
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s = hsum256(acc);
    for (; i < d; ++i) s += a[i] * b[i];
    return 1.f - s;
}
#endif

enum class Metric { L2, InnerProduct };

inline dist_fn pick_distance(Metric m) {
#if defined(__AVX2__)
    return m == Metric::L2 ? l2_avx2 : ip_avx2;
#else
    return m == Metric::L2 ? l2_scalar : ip_scalar;
#endif
}

}  // namespace hnswlite
