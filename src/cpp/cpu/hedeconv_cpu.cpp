/**
 * hedeconv_cpu.cpp
 *
 * CPU path for H&E colour deconvolution.
 * Parallelised with OpenMP; inner loops written for auto-vectorisation
 * (no intrinsics needed, the compiler handles AVX2/NEON when enabled).
 *
 * Pipeline:
 *   RGB (uint8 as float) -> OD  ->  stain_matrix (PCA)  ->  stain_conc  ->  uint8 stain
 */

#include "hedeconv_cpu.h"
#include "../math_utils.h"

#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <limits>

// Named constants for haematoxylin fixed rescale range.
// Values match the original Python defaults; also used in hedeconv_gpu.cu.
static constexpr float kHaemLo    = -0.1082f;
static constexpr float kHaemHi    =  1.627f;
static constexpr float kQuantileLo =  0.005f;  // 0.5th percentile
static constexpr float kQuantileHi =  0.995f;  // 99.5th percentile

// ---------------------------------------------------------------------------
// 1.  RGB -> Optical Density
// ---------------------------------------------------------------------------
void cpu_rgb2od(const float* __restrict__ rgb,   // [N x 3], values in [0,255]
                float*       __restrict__ od,    // [N x 3]
                int                      N,
                const float*             white)  // [3]
{
    // Hoist per-channel reciprocals so the compiler can vectorise the loop
    // body without needing to re-derive the division each iteration.
    const float rw0 = 1.f / white[0];
    const float rw1 = 1.f / white[1];
    const float rw2 = 1.f / white[2];

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        od[i*3+0] = -logf((rgb[i*3+0] + 1.f) * rw0);
        od[i*3+1] = -logf((rgb[i*3+1] + 1.f) * rw1);
        od[i*3+2] = -logf((rgb[i*3+2] + 1.f) * rw2);
    }
}

// ---------------------------------------------------------------------------
// 2.  Estimate background white (99th-percentile brightness)
// ---------------------------------------------------------------------------
void cpu_estimate_white(const float* rgb, int N, int percentile, float* white)
{
    // Brightness ≈ simple average of channels (fast approx of luminance)
    std::vector<float> bright(N);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i)
        bright[i] = (rgb[i*3+0] + rgb[i*3+1] + rgb[i*3+2]) / 3.f;

    // O(N) percentile via nth_element
    int idx = std::max(0, std::min(N-1, (int)(percentile / 100.f * (N-1))));
    std::nth_element(bright.begin(), bright.begin()+idx, bright.end());
    float thresh = bright[idx];

    double sum[3] = {0, 0, 0};
    long   cnt    = 0;
    for (int i = 0; i < N; ++i) {
        if ((rgb[i*3+0] + rgb[i*3+1] + rgb[i*3+2]) / 3.f >= thresh) {
            sum[0] += rgb[i*3+0];
            sum[1] += rgb[i*3+1];
            sum[2] += rgb[i*3+2];
            ++cnt;
        }
    }
    if (cnt == 0) { white[0] = white[1] = white[2] = 255.f; return; }
    white[0] = (float)std::ceil(sum[0] / cnt);
    white[1] = (float)std::ceil(sum[1] / cnt);
    white[2] = (float)std::ceil(sum[2] / cnt);
}

// ---------------------------------------------------------------------------
// 3.  OD -> 3x3 stain matrix  (Macenko SVD/PCA method)
//
// Returns stains column-major in float[9]:
//   col 0 = haematoxylin direction
//   col 1 = eosin / DAB direction
//   col 2 = cross product (residual)
// ---------------------------------------------------------------------------
void cpu_od2stain_mat(const float* od,        // [N x 3]
                      int          N,
                      float        alpha,
                      float        beta,
                      float*       stain_mat)  // [9], column-major
{
    using namespace hemath;

    // --- Filter pixels below transparency threshold ---
    std::vector<float> od_filt;
    od_filt.reserve(N * 3);
    for (int i = 0; i < N; ++i) {
        float r = od[i*3+0], g = od[i*3+1], b = od[i*3+2];
        if (r >= beta && g >= beta && b >= beta) {
            od_filt.push_back(r);
            od_filt.push_back(g);
            od_filt.push_back(b);
        }
    }
    int M = (int)(od_filt.size() / 3);
    if (M < 3) throw std::runtime_error("Too few opaque pixels for stain estimation");

    // --- Compute 3x3 covariance (channel-wise mean subtracted) ---
    double mean[3] = {0, 0, 0};
    for (int i = 0; i < M; ++i) {
        mean[0] += od_filt[i*3+0];
        mean[1] += od_filt[i*3+1];
        mean[2] += od_filt[i*3+2];
    }
    mean[0] /= M; mean[1] /= M; mean[2] /= M;

    double cov[9] = {0};  // column-major 3x3
    for (int i = 0; i < M; ++i) {
        double v[3] = { od_filt[i*3+0]-mean[0],
                        od_filt[i*3+1]-mean[1],
                        od_filt[i*3+2]-mean[2] };
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 3; ++r)
                cov[c*3+r] += v[c] * v[r];
    }
    double inv_m = 1.0 / (M - 1);
    for (int k = 0; k < 9; ++k) cov[k] *= inv_m;

    float cov_f[9];
    for (int k = 0; k < 9; ++k) cov_f[k] = (float)cov[k];

    // --- Eigen-decomposition (ascending eigenvalues) ---
    float eigvals[3], eigvecs[9];
    eigen3x3_sym(cov_f, eigvals, eigvecs);
    // eigvecs[:,1] and eigvecs[:,2] are the two largest principal directions

    // --- Project filtered OD onto the plane of the two largest eigenvectors ---
    const float* ev1 = eigvecs + 1*3;
    const float* ev2 = eigvecs + 2*3;

    std::vector<float> angles(M);
    for (int i = 0; i < M; ++i) {
        float* p = od_filt.data() + i*3;
        float proj1 = p[0]*ev1[0] + p[1]*ev1[1] + p[2]*ev1[2];
        float proj2 = p[0]*ev2[0] + p[1]*ev2[1] + p[2]*ev2[2];
        angles[i] = std::atan2(proj2, proj1);
    }

    // --- Percentile bounds of angles ---
    std::vector<float> sorted_ang = angles;
    std::sort(sorted_ang.begin(), sorted_ang.end());
    int lo_idx = std::max(0, std::min(M-1, (int)(alpha / 100.f * (M-1))));
    int hi_idx = std::max(0, std::min(M-1, (int)((100.f-alpha) / 100.f * (M-1))));
    float lo_ang = sorted_ang[lo_idx];
    float hi_ang = sorted_ang[hi_idx];

    // --- Project back to 3D stain vectors ---
    float v_lo[3], v_hi[3];
    for (int k = 0; k < 3; ++k) {
        v_lo[k] = ev1[k]*std::cos(lo_ang) + ev2[k]*std::sin(lo_ang);
        v_hi[k] = ev1[k]*std::cos(hi_ang) + ev2[k]*std::sin(hi_ang);
    }

    // Heuristic: haematoxylin has the larger R component
    float* hem = (v_lo[0] > v_hi[0]) ? v_lo : v_hi;
    float* eos = (v_lo[0] > v_hi[0]) ? v_hi : v_lo;

    vec3_normalize(hem);
    vec3_normalize(eos);

    // Third basis vector = cross product (normalised residual)
    float res[3];
    vec3_cross(hem, eos, res);
    vec3_normalize(res);

    // Fill column-major stain_mat: col 0 = hem, col 1 = eos, col 2 = res
    for (int k = 0; k < 3; ++k) {
        stain_mat[0*3+k] = hem[k];
        stain_mat[1*3+k] = eos[k];
        stain_mat[2*3+k] = res[k];
    }
}

// ---------------------------------------------------------------------------
// 4.  OD -> stain concentrations  (per-pixel linear solve)
//
// stainc[i,:] = stain_mat \ od[i,:]
// stain_mat is 3x3 and fixed per image, so we pre-invert it once.
//
// A_inv storage: row-major, A_inv[row*3 + col].
// x_j = solve3x3(stain_mat, e_j) gives column j of the inverse, i.e.
//   x_j[row] = A_inv[row, j]
// so we store: A_inv[row*3 + j] = x_j[row].
// ---------------------------------------------------------------------------
void cpu_od2stainc(const float* __restrict__ od,       // [N x 3]
                   float*       __restrict__ stainc,   // [N x 3]
                   int                      N,
                   const float*             stain_mat) // [9], column-major
{
    float A_inv[9];
    {
        using namespace hemath;
        float e0[3]={1,0,0}, e1[3]={0,1,0}, e2[3]={0,0,1};
        float x0[3], x1[3], x2[3];
        solve3x3(stain_mat, e0, x0);  // x0 = A_inv[:,0]
        solve3x3(stain_mat, e1, x1);  // x1 = A_inv[:,1]
        solve3x3(stain_mat, e2, x2);  // x2 = A_inv[:,2]
        for (int row = 0; row < 3; ++row) {
            A_inv[row*3+0] = x0[row];
            A_inv[row*3+1] = x1[row];
            A_inv[row*3+2] = x2[row];
        }
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const float* o = od     + i*3;
        float*       s = stainc + i*3;
        s[0] = A_inv[0]*o[0] + A_inv[1]*o[1] + A_inv[2]*o[2];
        s[1] = A_inv[3]*o[0] + A_inv[4]*o[1] + A_inv[5]*o[2];
        s[2] = A_inv[6]*o[0] + A_inv[7]*o[1] + A_inv[8]*o[2];
    }
}

// ---------------------------------------------------------------------------
// 5.  Stain concentrations -> uint8 output image
//
// Each channel is independently rescaled to [0, 255].
// Channel 0 (haematoxylin) uses a fixed physiological range.
// Channels 1 & 2 use the [kQuantileLo, kQuantileHi] percentile range.
//
// To avoid allocating a full N-element copy just for the percentile search,
// we gather the channel into a temporary only once per channel, then run
// nth_element twice in-place on that same buffer.
// ---------------------------------------------------------------------------
static float channel_quantile(std::vector<float>& buf, int N, float q)
{
    int idx = std::max(0, std::min(N-1, (int)(q * (N-1))));
    std::nth_element(buf.begin(), buf.begin()+idx, buf.end());
    return buf[idx];
}

void cpu_stainc2stain(const float* __restrict__ stainc,  // [N x 3]
                      float*       __restrict__ stain,   // [N x 3], uint8-range
                      int                      N)
{
    for (int ch = 0; ch < 3; ++ch) {
        float lo, hi;

        if (ch == 0) {
            // Haematoxylin: fixed physiological range
            lo = kHaemLo;
            hi = kHaemHi;
        } else {
            // Eosin / residual: data-driven quantile range.
            // Gather this channel into a temp buffer once, then find both
            // quantile indices in-place (nth_element is O(N) each call).
            std::vector<float> chan(N);
            for (int i = 0; i < N; ++i) chan[i] = stainc[i*3+ch];
            lo = channel_quantile(chan, N, kQuantileLo);
            hi = channel_quantile(chan, N, kQuantileHi);
        }

        if (hi - lo < 1e-8f) hi = lo + 1e-8f;
        float scale = 255.f / (hi - lo);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            float v = (stainc[i*3+ch] - lo) * scale;
            stain[i*3+ch] = (v < 0.f) ? 0.f : (v > 255.f) ? 255.f : v;
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level CPU pipeline
// ---------------------------------------------------------------------------
void cpu_deconvolve(const float* rgb,      // [H*W x 3]
                    float*       stainc,   // [H*W x 3]  (output)
                    float*       stain,    // [H*W x 3]  (output)
                    int          H,
                    int          W,
                    const float* white_in, // [3] or nullptr
                    float        alpha,
                    float        beta)
{
    const int N = H * W;

    // Step 1: White estimation
    float white[3];
    if (white_in) {
        white[0] = white_in[0]; white[1] = white_in[1]; white[2] = white_in[2];
    } else {
        cpu_estimate_white(rgb, N, 99, white);
    }

    // Step 2: RGB → OD
    std::vector<float> od(N * 3);
    cpu_rgb2od(rgb, od.data(), N, white);

    // Step 3: Stain matrix (Macenko PCA)
    float stain_mat[9];
    cpu_od2stain_mat(od.data(), N, alpha, beta, stain_mat);

    // Step 4: OD → stain concentrations
    cpu_od2stainc(od.data(), stainc, N, stain_mat);

    // Step 5: Rescale concentrations to uint8 range
    cpu_stainc2stain(stainc, stain, N);
}