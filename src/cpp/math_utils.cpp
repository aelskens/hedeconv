#include "math_utils.h"
#include <cmath>
#include <cstring>
#include <algorithm>

namespace hemath {

// ---------------------------------------------------------------------------
// Analytical symmetric 3x3 eigen-decomposition (Cardano + shifted QR iter).
// Sufficient for the 3x3 covariance matrices we encounter.
// Eigenvalues returned ascending; eigenvectors column-major in eigvecs[9].
// ---------------------------------------------------------------------------
void eigen3x3_sym(const float* M, float* eigvals, float* eigvecs) {
    // M is symmetric, column-major: M[col*3+row]
    // Extract unique elements
    double a = M[0], b = M[4], c = M[8];   // diagonal
    double d = M[3], e = M[7], f = M[6];   // off-diag (d=M[1][0], e=M[2][1], f=M[2][0])

    // Characteristic polynomial coefficients: lambda^3 - p2*lambda^2 + p1*lambda - p0 = 0
    double p2 = a + b + c;
    double p1 = a*b + b*c + a*c - d*d - e*e - f*f;
    double p0 = a*b*c + 2.0*d*e*f - a*e*e - b*f*f - c*d*d;

    // Cardano substitution: lambda = t + p2/3
    double q = (3.0*p1 - p2*p2) / 9.0;
    double r = (9.0*p2*p1 - 27.0*p0 - 2.0*p2*p2*p2) / 54.0;
    double disc = q*q*q + r*r;

    double lam[3];
    if (disc <= 0.0) {
        // Three real roots via trigonometric method
        double rho  = std::sqrt(-q*q*q);
        double theta = std::acos(std::max(-1.0, std::min(1.0, r / rho)));
        double cbr  = 2.0 * std::cbrt(rho);
        lam[0] = cbr * std::cos((theta + 4.0*M_PI) / 3.0) + p2/3.0;
        lam[1] = cbr * std::cos((theta + 2.0*M_PI) / 3.0) + p2/3.0;
        lam[2] = cbr * std::cos( theta              / 3.0) + p2/3.0;
    } else {
        double sq   = std::sqrt(disc);
        double s    = std::cbrt(r + sq);
        double t2   = std::cbrt(r - sq);
        lam[0] = lam[1] = (s + t2) + p2/3.0;
        lam[2] = lam[0];
    }

    // Sort ascending
    std::sort(lam, lam+3);
    for (int i = 0; i < 3; ++i) eigvals[i] = (float)lam[i];

    // Compute eigenvectors via (M - lambda*I) cross products
    for (int k = 0; k < 3; ++k) {
        double lk = lam[k];
        // Rows of (M - lk*I)
        double r0[3] = {a-lk, d,    f};
        double r1[3] = {d,    b-lk, e};
        double r2[3] = {f,    e,    c-lk};

        // Candidate cross products
        double v[3][3];
        v[0][0] = r0[1]*r1[2] - r0[2]*r1[1];
        v[0][1] = r0[2]*r1[0] - r0[0]*r1[2];
        v[0][2] = r0[0]*r1[1] - r0[1]*r1[0];

        v[1][0] = r0[1]*r2[2] - r0[2]*r2[1];
        v[1][1] = r0[2]*r2[0] - r0[0]*r2[2];
        v[1][2] = r0[0]*r2[1] - r0[1]*r2[0];

        v[2][0] = r1[1]*r2[2] - r1[2]*r2[1];
        v[2][1] = r1[2]*r2[0] - r1[0]*r2[2];
        v[2][2] = r1[0]*r2[1] - r1[1]*r2[0];

        // Pick the one with the largest norm
        int best = 0;
        double blen = 0.0;
        for (int i = 0; i < 3; ++i) {
            double len = v[i][0]*v[i][0] + v[i][1]*v[i][1] + v[i][2]*v[i][2];
            if (len > blen) { blen = len; best = i; }
        }
        double inv = 1.0 / std::sqrt(blen + 1e-30);
        eigvecs[k*3+0] = (float)(v[best][0]*inv);
        eigvecs[k*3+1] = (float)(v[best][1]*inv);
        eigvecs[k*3+2] = (float)(v[best][2]*inv);
    }
}

// ---------------------------------------------------------------------------
// Solve 3x3 linear system A x = b  (column-major A).
// Uses Cramer's rule (exact for 3x3, avoids external dependencies).
// ---------------------------------------------------------------------------
bool solve3x3(const float* A, const float* b, float* x) {
    // Expand column-major: A[:,0] A[:,1] A[:,2]
    float a00=A[0], a10=A[1], a20=A[2];
    float a01=A[3], a11=A[4], a21=A[5];
    float a02=A[6], a12=A[7], a22=A[8];

    float det = a00*(a11*a22 - a12*a21)
              - a01*(a10*a22 - a12*a20)
              + a02*(a10*a21 - a11*a20);

    if (std::fabs(det) < 1e-12f) return false;

    float inv = 1.f / det;
    x[0] = inv * (b[0]*(a11*a22-a12*a21) - a01*(b[1]*a22-a12*b[2]) + a02*(b[1]*a21-a11*b[2]));
    x[1] = inv * (a00*(b[1]*a22-a12*b[2]) - b[0]*(a10*a22-a12*a20) + a02*(a10*b[2]-b[1]*a20));
    x[2] = inv * (a00*(a11*b[2]-b[1]*a21) - a01*(a10*b[2]-b[1]*a20) + b[0]*(a10*a21-a11*a20));
    return true;
}

} // namespace hemath
