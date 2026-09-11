#pragma once
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Tiny fixed-size linear algebra helpers (3x3 / 3-vectors).
// All operate on column-major 3x3 matrices stored as float[9].
// Column j, row i  ->  m[j*3 + i]
// ---------------------------------------------------------------------------

namespace hemath {

static inline void mat3_copy(const float* src, float* dst) {
    std::memcpy(dst, src, 9 * sizeof(float));
}

static inline void mat3_mul(const float* A, const float* B, float* C) {
    // C = A * B  (all column-major 3x3)
    for (int col = 0; col < 3; ++col)
        for (int row = 0; row < 3; ++row) {
            float s = 0.f;
            for (int k = 0; k < 3; ++k) s += A[k*3+row] * B[col*3+k];
            C[col*3+row] = s;
        }
}

static inline void vec3_cross(const float* a, const float* b, float* c) {
    c[0] = a[1]*b[2] - a[2]*b[1];
    c[1] = a[2]*b[0] - a[0]*b[2];
    c[2] = a[0]*b[1] - a[1]*b[0];
}

static inline float vec3_dot(const float* a, const float* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static inline float vec3_norm(const float* a) {
    return std::sqrt(vec3_dot(a, a));
}

static inline void vec3_normalize(float* a) {
    float n = vec3_norm(a);
    if (n > 1e-10f) { a[0]/=n; a[1]/=n; a[2]/=n; }
}

// Analytical symmetric 3x3 eigendecomposition (column-major).
// Returns eigenvalues in ascending order; eigvecs stored column-wise.
// Uses Cardano's formula + Gram-Schmidt.
void eigen3x3_sym(const float* M, float* eigvals, float* eigvecs);

// Solve  A x = b  where A is 3x3 column-major.
// Uses Cramer's rule (exact for 3x3, no external dependencies).
// Returns false if A is singular (|det| < 1e-12).
bool solve3x3(const float* A, const float* b, float* x);

} // namespace hemath