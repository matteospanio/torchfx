#include <torch/torch.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "torchfx/delay_kernel.h"

// Feedforward 1-tap delay line with wet/dry mixing:
//   y[n] = x[n] + (mix * decay) * x[n - delay_samples]   for n >= delay_samples
//   y[n] = x[n]                                          for n < delay_samples

namespace torchfx {

template <typename scalar_t>
__global__ void delay_line_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int64_t delay_samples,
    scalar_t coeff,
    int64_t T) {
  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= T) return;

  const int64_t idx = channel * T + n;
  const scalar_t xn = input[idx];
  const scalar_t delayed = (n >= delay_samples) ? input[idx - delay_samples] : scalar_t(0);
  output[idx] = xn + coeff * delayed;
}

torch::Tensor delay_line_forward_cuda(
    const torch::Tensor& x,
    int delay_samples,
    double decay,
    double mix) {
  TORCH_CHECK(x.is_cuda(), "delay_line_forward_cuda: input must be on CUDA");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "delay_line_forward_cuda: input must be 1D [T] or 2D [C, T]");
  TORCH_CHECK(delay_samples >= 0,
              "delay_line_forward_cuda: delay_samples must be non-negative, got ", delay_samples);

  const c10::cuda::CUDAGuard device_guard(x.device());

  auto x_cont = x.contiguous();
  const bool was_1d = (x_cont.dim() == 1);
  if (was_1d) {
    x_cont = x_cont.unsqueeze(0);
  }
  const int64_t C = x_cont.size(0);
  const int64_t T = x_cont.size(1);

  if (C == 0 || T == 0) {
    return was_1d ? torch::empty({T}, x.options()) : torch::empty({C, T}, x.options());
  }

  // Short-circuit: clone so caller never gets an aliased view of input.
  if (T <= delay_samples) {
    return x.clone();
  }

  auto output = torch::empty_like(x_cont);
  const int threads = 256;
  const int64_t blocks_t = (T + threads - 1) / threads;
  dim3 grid(static_cast<unsigned int>(blocks_t), static_cast<unsigned int>(C));
  const auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "delay_line_forward_cuda", [&] {
    delay_line_kernel<scalar_t><<<grid, threads, 0, stream>>>(
        x_cont.data_ptr<scalar_t>(),
        output.data_ptr<scalar_t>(),
        static_cast<int64_t>(delay_samples),
        static_cast<scalar_t>(mix * decay),
        T);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return was_1d ? output.squeeze(0) : output;
}

}  // namespace torchfx
