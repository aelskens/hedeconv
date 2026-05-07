#pragma once
#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

/**
 * Deconvolve an H&E (or H-DAB) stained RGB image into stain concentration channels.
 *
 * Inputs / outputs are all row-major float32 arrays.
 *
 * @param rgb_in     Input image  [H x W x 3], uint8 values in [0,255] stored as float32.
 * @param stainc_out Output stain concentrations [H x W x 3]:
 *                     channel 0 = Hematoxylin
 *                     channel 1 = Eosin / DAB
 *                     channel 2 = residual
 * @param stain_out  Output stain image [H x W x 3], uint8-scaled (stored as float32 in [0,255]).
 * @param H          Image height in pixels.
 * @param W          Image width in pixels.
 * @param white      Background (white) colour [3].  Pass NULL to auto-estimate.
 * @param alpha      Percentile for stain-vector cone estimation (default 1).
 * @param beta       OD transparency threshold (default 0.15).
 * @param use_gpu    Non-zero -> try CUDA; falls back to CPU if unavailable.
 * @return           0 on success, non-zero on error.
 */
int he_deconvolve(
    const float* rgb_in,
    float*       stainc_out,
    float*       stain_out,
    int          H,
    int          W,
    const float* white,       /* nullable */
    float        alpha,
    float        beta,
    int          use_gpu
);

/**
 * Query whether a CUDA-capable device is present.
 * @return 1 if CUDA available, 0 otherwise.
 */
int he_cuda_available(void);

/**
 * Fill `white_out[3]` with the estimated white (background) colour from the image.
 */
void he_estimate_white(
    const float* rgb_in,
    int          H,
    int          W,
    int          percentile,
    float*       white_out
);

#ifdef __cplusplus
}
#endif
