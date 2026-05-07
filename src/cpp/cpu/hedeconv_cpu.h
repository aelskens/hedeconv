#pragma once

void cpu_deconvolve(const float* rgb, float* stainc, float* stain,
                    int H, int W, const float* white, float alpha, float beta);

void cpu_estimate_white(const float* rgb, int N, int percentile, float* white);

void cpu_od2stain_mat(const float* od, int N, float alpha, float beta, float* stain_mat);
