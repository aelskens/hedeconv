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
 */

#include "hedeconv_gpu.h"
#include "../math_utils.h"    // eigen3x3_sym, solve3x3 (CPU side, called once)

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>

#include <cmath>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <numeric>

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
    od[i*3+0] = -__logf((rgb[i*3+0] + 1.f) / w0);
    od[i*3+1] = -__logf((rgb[i*3+1] + 1.f) / w1);
    od[i*3+2] = -__logf((rgb[i*3+2] + 1.f) / w2);
}

// ---------------------------------------------------------------------------
// Kernel 2: OD → stain concentrations
//   stainc[i] = A_inv * od[i]   (3x3 matrix stored in constant memory)
// ---------------------------------------------------------------------------
__constant__ float c_A_inv[9];  // column-major 3x3 inverse stain matrix

// c_A_inv stored row-major: element [row, col] = c_A_inv[row*3 + col]
// stainc[row] = A_inv[row,0]*o0 + A_inv[row,1]*o1 + A_inv[row,2]*o2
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
// GPU-side white estimation
// Simple: sort per-channel and take ceil of mean of top-1% pixels by average brightness
// We use Thrust for the sort.
// ---------------------------------------------------------------------------
static void gpu_estimate_white(const float* d_rgb, int N, float* white) {
    // Compute per-pixel average brightness on device → find 99th percentile → mean of bright pixels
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

    int idx = (int)(0.99f * (N-1));
    float thresh = d_bright_sorted[idx];

    // Sum channels for pixels above threshold
    // Use a simple transform-reduce approach
    thrust::device_vector<float> d_sums(3, 0.f);
    thrust::device_vector<long>  d_cnt(1, 0L);

    // For simplicity, copy to host for the reduction (only ~1% of pixels)
    std::vector<float> h_rgb(N*3);
    CUDA_CHECK(cudaMemcpy(h_rgb.data(), d_rgb, N*3*sizeof(float), cudaMemcpyDeviceToHost));
    float h_thresh = thresh;

    double sum[3] = {0,0,0}; long cnt = 0;
    for (int i = 0; i < N; ++i) {
        float br = (h_rgb[i*3+0]+h_rgb[i*3+1]+h_rgb[i*3+2])/3.f;
        if (br >= h_thresh) {
            sum[0]+=h_rgb[i*3+0]; sum[1]+=h_rgb[i*3+1]; sum[2]+=h_rgb[i*3+2]; ++cnt;
        }
    }
    if (cnt == 0) { white[0]=white[1]=white[2]=255.f; return; }
    white[0] = std::ceil(sum[0]/cnt);
    white[1] = std::ceil(sum[1]/cnt);
    white[2] = std::ceil(sum[2]/cnt);
}

// ---------------------------------------------------------------------------
// od2stain_mat — CPU implementation reused from cpu/hedeconv_cpu.cpp
// (declared via its header so we can link it in)
#include "../cpu/hedeconv_cpu.h"
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Top-level GPU pipeline
// ---------------------------------------------------------------------------
bool gpu_available() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess) && (count > 0);
}

void gpu_deconvolve(const float* h_rgb,      // host [H*W x 3]
                    float*       h_stainc,   // host [H*W x 3]
                    float*       h_stain,    // host [H*W x 3]
                    int          H,
                    int          W,
                    const float* white_in,   // host [3] or nullptr
                    float        alpha,
                    float        beta)
{
    int N = H * W;
    size_t bytes3 = (size_t)N * 3 * sizeof(float);

    // --- Allocate device memory ---
    float *d_rgb = nullptr, *d_od = nullptr, *d_stainc = nullptr, *d_stain = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rgb,    bytes3));
    CUDA_CHECK(cudaMalloc(&d_od,     bytes3));
    CUDA_CHECK(cudaMalloc(&d_stainc, bytes3));
    CUDA_CHECK(cudaMalloc(&d_stain,  bytes3));

    // --- Copy input to device ---
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, bytes3, cudaMemcpyHostToDevice));

    // --- 1. White estimation ---
    float white[3];
    if (white_in) {
        white[0]=white_in[0]; white[1]=white_in[1]; white[2]=white_in[2];
    } else {
        gpu_estimate_white(d_rgb, N, white);
    }

    // --- 2. RGB → OD (GPU kernel) ---
    constexpr int BS = 256;
    int grid = (N + BS - 1) / BS;
    kernel_rgb2od<<<grid, BS>>>(d_rgb, d_od, N, white[0], white[1], white[2]);
    CUDA_CHECK(cudaGetLastError());

    // --- 3. Stain matrix estimation (CPU: needs global reduction + eigen) ---
    std::vector<float> h_od(N * 3);
    CUDA_CHECK(cudaMemcpy(h_od.data(), d_od, bytes3, cudaMemcpyDeviceToHost));

    float stain_mat[9];
    cpu_od2stain_mat(h_od.data(), N, alpha, beta, stain_mat);

    // --- Pre-invert stain_mat and upload to constant memory ---
    float A_inv[9];
    {
        using namespace hemath;
        float e0[3]={1,0,0}, e1[3]={0,1,0}, e2[3]={0,0,1};
        float x0[3], x1[3], x2[3];
        solve3x3(stain_mat, e0, x0);
        solve3x3(stain_mat, e1, x1);
        solve3x3(stain_mat, e2, x2);
        // x0/x1/x2 are columns 0/1/2 of A_inv; store row-major for the kernel
        // A_inv_rowmajor[row*3 + col] = x_col[row]
        for (int row=0;row<3;++row) {
            A_inv[row*3+0] = x0[row];
            A_inv[row*3+1] = x1[row];
            A_inv[row*3+2] = x2[row];
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_A_inv, A_inv, 9*sizeof(float)));

    // --- 4. OD → stain concentrations (GPU kernel) ---
    kernel_od2stainc<<<grid, BS>>>(d_od, d_stainc, N);
    CUDA_CHECK(cudaGetLastError());

    // --- 5. Compute rescale range (CPU, fast) ---
    CUDA_CHECK(cudaMemcpy(h_stainc, d_stainc, bytes3, cudaMemcpyDeviceToHost));

    float lo_arr[3], scale_arr[3];
    // Channel 0 (H): fixed range (-0.1082, 1.627)
    lo_arr[0] = -0.1082f;
    scale_arr[0] = 255.f / (1.627f - (-0.1082f));
    // Channels 1,2: quantile 0.5% / 99.5%
    for (int ch = 1; ch < 3; ++ch) {
        std::vector<float> chan(N);
        for (int i = 0; i < N; ++i) chan[i] = h_stainc[i*3+ch];
        int lo_idx = std::max(0, (int)(0.005f*(N-1)));
        int hi_idx = std::min(N-1,(int)(0.995f*(N-1)));
        std::nth_element(chan.begin(), chan.begin()+lo_idx, chan.end());
        float lo = chan[lo_idx];
        std::nth_element(chan.begin(), chan.begin()+hi_idx, chan.end());
        float hi = chan[hi_idx];
        if (hi - lo < 1e-8f) hi = lo + 1e-8f;
        lo_arr[ch] = lo;
        scale_arr[ch] = 255.f / (hi - lo);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_lo,    lo_arr,    3*sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_scale, scale_arr, 3*sizeof(float)));

    // Re-upload stainc to device (may have been modified by host readback)
    CUDA_CHECK(cudaMemcpy(d_stainc, h_stainc, bytes3, cudaMemcpyHostToDevice));

    // --- 6. Stainc → stain image (GPU kernel) ---
    kernel_stainc2stain<<<grid, BS>>>(d_stainc, d_stain, N);
    CUDA_CHECK(cudaGetLastError());

    // --- Copy results back ---
    CUDA_CHECK(cudaMemcpy(h_stainc, d_stainc, bytes3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_stain,  d_stain,  bytes3, cudaMemcpyDeviceToHost));

    // --- Cleanup ---
    cudaFree(d_rgb); cudaFree(d_od); cudaFree(d_stainc); cudaFree(d_stain);
}