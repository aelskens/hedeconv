#pragma once
#include <stdexcept>

bool gpu_available();

void gpu_deconvolve(const float* h_rgb, float* h_stainc, float* h_stain,
                    int H, int W, const float* white, float alpha, float beta);

// ---------------------------------------------------------------------------
// Stub implementations compiled when CUDA is NOT available.
// When CUDA IS available, hedeconv_gpu.cu provides the real ones.
// ---------------------------------------------------------------------------
#ifndef HEDECONV_HAS_CUDA

inline bool gpu_available() { return false; }

inline void gpu_deconvolve(const float*, float*, float*, int, int,
                            const float*, float, float) {
    throw std::runtime_error("hedeconv was compiled without CUDA support");
}

#endif
