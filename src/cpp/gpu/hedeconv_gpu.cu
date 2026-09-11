/**
 * hedeconv_gpu.cu
 *
 * CUDA GPU path for H&E colour deconvolution.
 *
 * Kernel map:
 *   kernel_rgb2od        — pixel-wise log transform
 *   kernel_od2stainc     — pixel-wise 3x3 matrix-vector multiply (pre-inverted)
 *   kernel_stainc2stain  — pixel-wise rescale to uint8 range
 *
 * The stain matrix estimation (od2stain_mat) runs on the CPU because it
 * involves a global reduction (covariance) + 3x3 eigen-decomposition and is
 * called only once per image.  Everything else — which dominates runtime —
 * runs on the GPU.
 *
 * Memory transfer strategy
 * ────────────────────────
 * The only host↔device traffic per call is:
 *   H→D  rgb_in          (input, unavoidable)
 *   D→H  od (subset)     (stain-matrix estimation needs the OD values)
 *   D→H  stainc, stain   (caller-visible outputs)
 *
 * Quantile computation for the rescale step (step 5) stays fully on-device
 * using Thrust — no intermediate D→H copy of the full stainc buffer.
 */

#include "hedeconv_gpu.h"
#include "../math_utils.h"       // eigen3x3_sym, solve3x3 (CPU, called once)
#include "../cpu/hedeconv_cpu.h" // cpu_od2stain_mat

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/iterator/counting_iterator.h>

#include <cmath>
#include <vector>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Helper macros
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("CUDA error: ")               \
                                     + cudaGetErrorString(err));                \
        }                                                                       \
    } while (0)

// Named constants shared with the CPU path (avoids magic numbers in two files)
static constexpr float kHaemLo    = -0.1082f;
static constexpr float kHaemHi    =  1.627f;
static constexpr float kQuantileLo =  0.005f;  // 0.5th percentile
static constexpr float kQuantileHi =  0.995f;  // 99.5th percentile

// ---------------------------------------------------------------------------
// Kernel 1: RGB → Optical Density
//   od[i] = -log((rgb[i] + 1) / white)
// ---------------------------------------------------------------------------
__global__ void kernel_rgb2od(const float* __restrict__ rgb,
                               float*       __restrict__ od,
                               int                      N,
                               float                    w0,
                               float                    w1,
                               float                    w2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    od[i*3+0] = -logf((rgb[i*3+0] + 1.f) / w0);
    od[i*3+1] = -logf((rgb[i*3+1] + 1.f) / w1);
    od[i*3+2] = -logf((rgb[i*3+2] + 1.f) / w2);
}

// ---------------------------------------------------------------------------
// Kernel 2: OD → stain concentrations
//   stainc[i] = A_inv * od[i]   (3x3 matrix stored in constant memory)
//
// c_A_inv layout: element [row, col] = c_A_inv[row*3 + col]
// stainc[row] = A_inv[row,0]*o0 + A_inv[row,1]*o1 + A_inv[row,2]*o2
// ---------------------------------------------------------------------------
__constant__ float c_A_inv[9];  // row-major 3x3 inverse stain matrix

__global__ void kernel_od2stainc(const float* __restrict__ od,
                                  float*       __restrict__ stainc,
                                  int                      N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float o0 = od[i*3+0], o1 = od[i*3+1], o2 = od[i*3+2];
    stainc[i*3+0] = c_A_inv[0]*o0 + c_A_inv[1]*o1 + c_A_inv[2]*o2;  // row 0
    stainc[i*3+1] = c_A_inv[3]*o0 + c_A_inv[4]*o1 + c_A_inv[5]*o2;  // row 1
    stainc[i*3+2] = c_A_inv[6]*o0 + c_A_inv[7]*o1 + c_A_inv[8]*o2;  // row 2
}

// ---------------------------------------------------------------------------
// Kernel 3: Stain concentrations → uint8-range stain image
//   Per-channel rescale: out = clamp((in - lo) / (hi - lo) * 255, 0, 255)
// ---------------------------------------------------------------------------
__constant__ float c_scale[3];  // 255 / (hi - lo) per channel
__constant__ float c_lo[3];     // lower bound per channel

__global__ void kernel_stainc2stain(const float* __restrict__ stainc,
                                     float*       __restrict__ stain,
                                     int                      N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    for (int ch = 0; ch < 3; ++ch) {
        float v = (stainc[i*3+ch] - c_lo[ch]) * c_scale[ch];
        stain[i*3+ch] = fmaxf(0.f, fminf(255.f, v));
    }
}

// ---------------------------------------------------------------------------
// On-device quantile via Thrust
//
// Gathers every 3rd element (channel `ch` from interleaved stainc), sorts a
// copy on-device, then returns the value at the requested fractional index.
// Only 4 bytes cross the bus (the single quantile float).
// ---------------------------------------------------------------------------
static float device_quantile(const float* d_stainc, int N, int ch, float q)
{
    thrust::device_vector<float> d_chan(N);
    thrust::transform(
        thrust::counting_iterator<int>(0),
        thrust::counting_iterator<int>(N),
        d_chan.begin(),
        [d_stainc, ch] __device__ (int i) { return d_stainc[i*3 + ch]; }
    );

    thrust::device_vector<float> d_sorted = d_chan;  // copy, then sort
    thrust::sort(d_sorted.begin(), d_sorted.end());

    int idx = max(0, min(N - 1, (int)(q * (N - 1))));
    return d_sorted[idx];  // single scalar D→H transfer
}

// ---------------------------------------------------------------------------
// White estimation: fully on-device except for the final 3-float result.
//
// Algorithm:
//   1. Compute per-pixel average brightness (mean of 3 channels).
//   2. Find the 99th-percentile brightness threshold (Thrust sort on copy).
//   3. For each channel, compute the mean of pixels above that threshold
//      via transform_reduce — stays on device, only 3 floats come back.
// ---------------------------------------------------------------------------
static void gpu_estimate_white(const float* d_rgb, int N, float* white)
{
    // Step 1 & 2: per-pixel brightness → 99th-percentile threshold
    thrust::device_vector<float> d_bright(N);
    thrust::transform(
        thrust::counting_iterator<int>(0),
        thrust::counting_iterator<int>(N),
        d_bright.begin(),
        [d_rgb] __device__ (int i) {
            return (d_rgb[i*3+0] + d_rgb[i*3+1] + d_rgb[i*3+2]) / 3.f;
        }
    );

    thrust::device_vector<float> d_bright_sorted = d_bright;
    thrust::sort(d_bright_sorted.begin(), d_bright_sorted.end());

    int thresh_idx = max(0, min(N - 1, (int)(0.99f * (N - 1))));
    float thresh = d_bright_sorted[thresh_idx];  // 4-byte D→H

    // Step 3: per-channel mean of bright pixels, fully on-device
    for (int ch = 0; ch < 3; ++ch) {
        // Pair<channel_value, indicator> → reduce
        // Use transform_reduce: map each pixel to (value * is_bright, is_bright),
        // accumulate with a custom binary op, then divide at the end.
        // For clarity, use two separate reductions (sum of values, count).
        float ch_sum = thrust::transform_reduce(
            thrust::counting_iterator<int>(0),
            thrust::counting_iterator<int>(N),
            [d_rgb, d_bright, ch, thresh] __device__ (int i) -> float {
                return (d_bright[i] >= thresh) ? d_rgb[i*3 + ch] : 0.f;
            },
            0.f,
            thrust::plus<float>()
        );
        int ch_cnt = thrust::transform_reduce(
            thrust::counting_iterator<int>(0),
            thrust::counting_iterator<int>(N),
            [d_bright, thresh] __device__ (int i) -> int {
                return (d_bright[i] >= thresh) ? 1 : 0;
            },
            0,
            thrust::plus<int>()
        );
        white[ch] = (ch_cnt > 0) ? std::ceil(ch_sum / ch_cnt) : 255.f;
    }
}

// ---------------------------------------------------------------------------
// Top-level GPU pipeline
// ---------------------------------------------------------------------------
bool gpu_available() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess) && (count > 0);
}

void gpu_deconvolve(const float* h_rgb,      // host [H*W x 3]
                    float*       h_stainc,   // host [H*W x 3]  (output)
                    float*       h_stain,    // host [H*W x 3]  (output)
                    int          H,
                    int          W,
                    const float* white_in,   // host [3] or nullptr
                    float        alpha,
                    float        beta)
{
    const int N = H * W;
    const size_t bytes3 = (size_t)N * 3 * sizeof(float);
    constexpr int kBlockSize = 256;
    const int grid = (N + kBlockSize - 1) / kBlockSize;

    // --- Allocate device memory ---
    float *d_rgb = nullptr, *d_od = nullptr, *d_stainc = nullptr, *d_stain = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rgb,    bytes3));
    CUDA_CHECK(cudaMalloc(&d_od,     bytes3));
    CUDA_CHECK(cudaMalloc(&d_stainc, bytes3));
    CUDA_CHECK(cudaMalloc(&d_stain,  bytes3));

    // --- Copy input to device ---
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, bytes3, cudaMemcpyHostToDevice));

    // --- Step 1: White estimation ---
    float white[3];
    if (white_in) {
        white[0] = white_in[0]; white[1] = white_in[1]; white[2] = white_in[2];
    } else {
        gpu_estimate_white(d_rgb, N, white);
    }

    // --- Step 2: RGB → OD (GPU) ---
    kernel_rgb2od<<<grid, kBlockSize>>>(d_rgb, d_od, N, white[0], white[1], white[2]);
    CUDA_CHECK(cudaGetLastError());

    // d_rgb is no longer needed — free early to reduce peak device memory
    cudaFree(d_rgb);
    d_rgb = nullptr;

    // --- Step 3: Stain matrix estimation (CPU) ---
    // od2stain_mat is a global reduction + 3x3 eigen-decomp; runs once per image.
    // The D→H copy here is unavoidable; moving it to GPU would require a
    // device-side covariance kernel and is not worth the complexity.
    std::vector<float> h_od(N * 3);
    CUDA_CHECK(cudaMemcpy(h_od.data(), d_od, bytes3, cudaMemcpyDeviceToHost));

    float stain_mat[9];
    cpu_od2stain_mat(h_od.data(), N, alpha, beta, stain_mat);

    // Pre-invert stain_mat and upload to constant memory.
    // solve3x3 returns column j of A_inv via x_j[row] = A_inv[row, j].
    // Store row-major so the kernel can index as c_A_inv[row*3 + col].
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
    CUDA_CHECK(cudaMemcpyToSymbol(c_A_inv, A_inv, 9 * sizeof(float)));

    // --- Step 4: OD → stain concentrations (GPU) ---
    kernel_od2stainc<<<grid, kBlockSize>>>(d_od, d_stainc, N);
    CUDA_CHECK(cudaGetLastError());

    // --- Step 5: Compute per-channel rescale bounds fully on-device ---
    // Channel 0 (haematoxylin): fixed physiological range, no quantile needed.
    // Channels 1, 2 (eosin / residual): 0.5th and 99.5th percentile.
    float lo_arr[3], scale_arr[3];

    lo_arr[0]    = kHaemLo;
    scale_arr[0] = 255.f / (kHaemHi - kHaemLo);

    for (int ch = 1; ch < 3; ++ch) {
        float lo = device_quantile(d_stainc, N, ch, kQuantileLo);
        float hi = device_quantile(d_stainc, N, ch, kQuantileHi);
        if (hi - lo < 1e-8f) hi = lo + 1e-8f;
        lo_arr[ch]    = lo;
        scale_arr[ch] = 255.f / (hi - lo);
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_lo,    lo_arr,    3 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_scale, scale_arr, 3 * sizeof(float)));

    // --- Step 6: Stainc → stain image (GPU) ---
    kernel_stainc2stain<<<grid, kBlockSize>>>(d_stainc, d_stain, N);
    CUDA_CHECK(cudaGetLastError());

    // Synchronise before copying results back to host
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- Copy results to host ---
    CUDA_CHECK(cudaMemcpy(h_stainc, d_stainc, bytes3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_stain,  d_stain,  bytes3, cudaMemcpyDeviceToHost));

    // --- Cleanup ---
    cudaFree(d_od);
    cudaFree(d_stainc);
    cudaFree(d_stain);
}