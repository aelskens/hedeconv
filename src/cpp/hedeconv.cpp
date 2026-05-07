/**
 * hedeconv.cpp
 *
 * C-API dispatcher: routes to GPU path if available and requested,
 * otherwise falls back to the CPU path.
 *
 * This file compiles into the shared library exposed to Python.
 */

#include "hedeconv.h"
#include "cpu/hedeconv_cpu.h"
#include "gpu/hedeconv_gpu.h"

#include <cstring>
#include <stdexcept>
#include <cstdio>

extern "C" {

int he_cuda_available(void) {
#ifdef HEDECONV_HAS_CUDA
    return gpu_available() ? 1 : 0;
#else
    return 0;
#endif
}

void he_estimate_white(const float* rgb_in, int H, int W,
                       int percentile, float* white_out) {
    cpu_estimate_white(rgb_in, H * W, percentile, white_out);
}

int he_deconvolve(const float* rgb_in,
                  float*       stainc_out,
                  float*       stain_out,
                  int          H,
                  int          W,
                  const float* white,
                  float        alpha,
                  float        beta,
                  int          use_gpu)
{
    try {
        if (use_gpu && he_cuda_available()) {
            gpu_deconvolve(rgb_in, stainc_out, stain_out, H, W, white, alpha, beta);
        } else {
            cpu_deconvolve(rgb_in, stainc_out, stain_out, H, W, white, alpha, beta);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[hedeconv] error: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "[hedeconv] unknown error\n");
        return 2;
    }
}

} // extern "C"
