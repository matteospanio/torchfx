#include <torch/torch.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "torchfx/limiter_kernel.h"

namespace torchfx {

template <typename scalar_t>
__global__ void limiter_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ peak_env,
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ state,  // [C, 1] = (g), in/out
    scalar_t threshold_lin,
    scalar_t attack_coeff,
    scalar_t release_coeff,
    int64_t C,
    int64_t T) {
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= C) return;

  const scalar_t* in_c = input + channel * T;
  const scalar_t* peak_c = peak_env + channel * T;
  scalar_t* out_c = output + channel * T;

  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  constexpr scalar_t one = static_cast<scalar_t>(1);
  const scalar_t one_minus_attack = one - attack_coeff;
  const scalar_t one_minus_release = one - release_coeff;

  scalar_t g = state[channel];
  for (int64_t n = 0; n < T; ++n) {
    const scalar_t gr = fmin(one, threshold_lin / fmax(peak_c[n], eps));
    if (gr < g) {
      g = attack_coeff * g + one_minus_attack * gr;
    } else {
      g = release_coeff * g + one_minus_release * gr;
    }
    const scalar_t clamp = threshold_lin / fmax(fabs(in_c[n]), eps);
    const scalar_t g_out = fmin(g, clamp);
    out_c[n] = g_out * in_c[n];
  }
  state[channel] = g;
}

std::tuple<torch::Tensor, torch::Tensor> limiter_forward_cuda(
    const torch::Tensor& x,
    const torch::Tensor& peak_env,
    double threshold_lin,
    double attack_coeff,
    double release_coeff,
    const torch::Tensor& state) {
  TORCH_CHECK(x.is_cuda(), "limiter_forward_cuda: input must be on CUDA");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "limiter_forward_cuda: input must be 1D [T] or 2D [C, T]");
  TORCH_CHECK(peak_env.is_cuda() && peak_env.device() == x.device() &&
                  peak_env.dtype() == x.dtype() && peak_env.sizes() == x.sizes(),
              "limiter_forward_cuda: peak_env must match x device, dtype, and shape");

  const c10::cuda::CUDAGuard device_guard(x.device());

  auto x_cont = x.contiguous();
  auto peak_cont = peak_env.contiguous();
  const bool was_1d = (x_cont.dim() == 1);
  if (was_1d) {
    x_cont = x_cont.unsqueeze(0);
    peak_cont = peak_cont.unsqueeze(0);
  }
  const int64_t C = x_cont.size(0);
  const int64_t T = x_cont.size(1);
  auto output = torch::empty_like(x_cont);

  torch::Tensor st = state;
  if (!st.defined()) {
    st = torch::ones({C, 1}, x_cont.options());
  } else {
    TORCH_CHECK(st.is_cuda() && st.device() == x_cont.device() && st.dim() == 2 &&
                    st.size(0) == C && st.size(1) == 1 && st.dtype() == x_cont.dtype(),
                "limiter_forward_cuda: state must be CUDA [C, 1] on x.device() with x.dtype()");
    st = st.contiguous();
  }

  if (C == 0 || T == 0) {
    return std::make_tuple(was_1d ? output.squeeze(0) : output, st);
  }

  const int threads = 128;
  const int blocks = static_cast<int>((C + threads - 1) / threads);
  const auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "limiter_forward_cuda", [&] {
    limiter_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        x_cont.data_ptr<scalar_t>(), peak_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(),
        st.data_ptr<scalar_t>(),
        static_cast<scalar_t>(threshold_lin), static_cast<scalar_t>(attack_coeff),
        static_cast<scalar_t>(release_coeff), C, T);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(was_1d ? output.squeeze(0) : output, st);
}

}  // namespace torchfx
