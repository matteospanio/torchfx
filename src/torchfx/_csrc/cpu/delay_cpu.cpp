#include <ATen/Parallel.h>
#include <torch/torch.h>
#include <cstdint>
#include "torchfx/common.h"

template <typename scalar_t>
static void delay_loop(
    const scalar_t* TORCHFX_RESTRICT in_ptr,
    scalar_t* TORCHFX_RESTRICT out_ptr,
    int64_t C,
    int64_t T,
    int64_t delay_samples,
    scalar_t coeff) {
  auto run_range = [&](int64_t begin, int64_t end) {
    for (int64_t c = begin; c < end; ++c) {
      const scalar_t* TORCHFX_RESTRICT in_c = in_ptr + c * T;
      scalar_t* TORCHFX_RESTRICT out_c = out_ptr + c * T;

      for (int64_t n = 0; n < delay_samples; ++n) {
        out_c[n] = in_c[n];
      }
      for (int64_t n = delay_samples; n < T; ++n) {
        out_c[n] = in_c[n] + coeff * in_c[n - delay_samples];
      }
    }
  };

  if (C > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, C, 1, run_range);
  } else {
    run_range(0, C);
  }
}

torch::Tensor delay_line_forward_cpu(
    const torch::Tensor& x,
    int delay_samples,
    double decay,
    double mix) {
  TORCH_CHECK(!x.is_cuda(), "delay_line_forward_cpu: input must be on CPU");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "delay_line_forward_cpu: input must be 1D [T] or 2D [C, T]");
  TORCH_CHECK(delay_samples >= 0,
              "delay_line_forward_cpu: delay_samples must be non-negative, got ", delay_samples);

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

  // Clone so caller never receives an aliased view of input.
  if (T <= delay_samples) {
    return x.clone();
  }

  auto output = torch::empty_like(x_cont);
  AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "delay_line_forward_cpu", [&] {
    delay_loop<scalar_t>(
        x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(),
        C, T, static_cast<int64_t>(delay_samples), static_cast<scalar_t>(mix * decay));
  });

  return was_1d ? output.squeeze(0) : output;
}
