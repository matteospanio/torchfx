#pragma once

#include <torch/types.h>
#include <tuple>

namespace torchfx {

// Apply a single biquad filter section using DF2T CUDA kernels.
// Input:  x [C, T], b0/b1/b2 numerator, a1/a2 denominator, state [C, 2] = {s1, s2},
//         threshold: T <= threshold uses the sequential kernel.
// Output: (y [C, T], new_state [C, 2])
std::tuple<torch::Tensor, torch::Tensor> biquad_forward_cuda(
    const torch::Tensor& x,
    double b0, double b1, double b2,
    double a1,
    double a2,
    const torch::Tensor& state,
    int threshold);

// Apply a cascade of biquad sections (SOS format) using DF2T CUDA kernels.
// Input:  x [C, T], sos [K, 6] (device), sos_cpu [K, 6] (CPU), state [K, C, 2] = {s1, s2},
//         threshold: per-section dispatch boundary.
// Output: (y [C, T], new_state [K, C, 2])
std::tuple<torch::Tensor, torch::Tensor> sos_forward_cuda(
    const torch::Tensor& x,
    const torch::Tensor& sos,
    const torch::Tensor& sos_cpu,
    const torch::Tensor& state,
    int threshold);

}  // namespace torchfx
