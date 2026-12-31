#include <torch/torch.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>
#include "torchfx/compressor_kernel.h"

// Feed-forward compressor with decoupled peak/RMS detector, templated on
// `bool IsRMS` with log2/exp2 and linear-domain below-knee bypass.

namespace torchfx {

template <typename scalar_t, bool IsRMS>
__global__ void compressor_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ state,  // [C, 3] = (y1, yL, ms), in/out
    scalar_t threshold_db,
    scalar_t slope_comp,           // inv_ratio - 1 (<= 0)
    scalar_t knee_db,
    scalar_t half_knee,
    scalar_t inv_two_knee,
    scalar_t thr_knee_lo_lin,      // 10^((threshold_db - half_knee) / 20)
    scalar_t makeup_db,
    scalar_t makeup_lin,           // 10^(makeup_db / 20)
    scalar_t attack_coeff,
    scalar_t one_minus_attack,
    scalar_t release_coeff,
    scalar_t rms_coeff,
    scalar_t one_minus_rms,
    int64_t C,
    int64_t T) {
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= C) return;

  const scalar_t* in_c = input + channel * T;
  scalar_t* out_c = output + channel * T;

  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  // 20 * log10(2) and log2(10) / 20
  constexpr scalar_t k20Log10_2 = static_cast<scalar_t>(6.02059991327962390427);
  constexpr scalar_t kLog2_10_Div20 = static_cast<scalar_t>(0.16609640474436811739);

  scalar_t y1 = state[channel * 3 + 0];
  scalar_t yL = state[channel * 3 + 1];
  scalar_t ms = state[channel * 3 + 2];

  for (int64_t n = 0; n < T; ++n) {
    const scalar_t xn = in_c[n];

    scalar_t rect;
    if constexpr (IsRMS) {
      ms = rms_coeff * ms + one_minus_rms * xn * xn;
      rect = sqrt(fmax(ms, scalar_t(0)));
    } else {
      rect = fabs(xn);
    }

    y1 = fmax(rect, release_coeff * y1);
    yL = attack_coeff * yL + one_minus_attack * y1;

    // Linear-domain fast bypass: below knee, gain reduction is 0 dB.
    if (yL <= thr_knee_lo_lin) {
      out_c[n] = makeup_lin * xn;
      continue;
    }

    const scalar_t L = k20Log10_2 * log2(fmax(yL, eps));
    const scalar_t over = L - threshold_db;
    scalar_t gr_db;
    if (knee_db > scalar_t(0) && over <= half_knee) {
      const scalar_t t = over + half_knee;
      gr_db = slope_comp * t * t * inv_two_knee;
    } else {
      gr_db = slope_comp * over;
    }

    const scalar_t g = exp2((gr_db + makeup_db) * kLog2_10_Div20);
    out_c[n] = g * xn;
  }

  state[channel * 3 + 0] = y1;
  state[channel * 3 + 1] = yL;
  state[channel * 3 + 2] = ms;
}

std::tuple<torch::Tensor, torch::Tensor> compressor_forward_cuda(
    const torch::Tensor& x,
    double threshold_db,
    double inv_ratio,
    double knee_db,
    double makeup_db,
    double attack_coeff,
    double release_coeff,
    double rms_coeff,
    int detector,
    const torch::Tensor& state) {
  TORCH_CHECK(x.is_cuda(), "compressor_forward_cuda: input must be on CUDA");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "compressor_forward_cuda: input must be 1D [T] or 2D [C, T]");

  const c10::cuda::CUDAGuard device_guard(x.device());

  auto x_cont = x.contiguous();
  const bool was_1d = (x_cont.dim() == 1);
  if (was_1d) {
    x_cont = x_cont.unsqueeze(0);
  }
  const int64_t C = x_cont.size(0);
  const int64_t T = x_cont.size(1);
  auto output = torch::empty_like(x_cont);

  torch::Tensor st = state;
  if (!st.defined()) {
    st = torch::zeros({C, 3}, x_cont.options());
  } else {
    TORCH_CHECK(st.is_cuda() && st.device() == x_cont.device() && st.dim() == 2 &&
                    st.size(0) == C && st.size(1) == 3 && st.dtype() == x_cont.dtype(),
                "compressor_forward_cuda: state must be CUDA [C, 3] on x.device() with x.dtype()");
    st = st.contiguous();
  }

  if (C == 0 || T == 0) {
    return std::make_tuple(was_1d ? output.squeeze(0) : output, st);
  }

  const double slope_comp = inv_ratio - 1.0;
  const double half_knee = 0.5 * knee_db;
  const double inv_two_knee = (knee_db > 0.0) ? (1.0 / (2.0 * knee_db)) : 0.0;
  const double thr_knee_lo_lin = std::pow(10.0, (threshold_db - half_knee) / 20.0);
  const double makeup_lin = std::pow(10.0, makeup_db / 20.0);

  const int threads = 128;
  const int blocks = static_cast<int>((C + threads - 1) / threads);
  const auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "compressor_forward_cuda", [&] {
    if (detector == 1) {
      compressor_kernel<scalar_t, true><<<blocks, threads, 0, stream>>>(
          x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), st.data_ptr<scalar_t>(),
          static_cast<scalar_t>(threshold_db), static_cast<scalar_t>(slope_comp),
          static_cast<scalar_t>(knee_db), static_cast<scalar_t>(half_knee),
          static_cast<scalar_t>(inv_two_knee), static_cast<scalar_t>(thr_knee_lo_lin),
          static_cast<scalar_t>(makeup_db), static_cast<scalar_t>(makeup_lin),
          static_cast<scalar_t>(attack_coeff), static_cast<scalar_t>(1.0 - attack_coeff),
          static_cast<scalar_t>(release_coeff), static_cast<scalar_t>(rms_coeff),
          static_cast<scalar_t>(1.0 - rms_coeff), C, T);
    } else {
      compressor_kernel<scalar_t, false><<<blocks, threads, 0, stream>>>(
          x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), st.data_ptr<scalar_t>(),
          static_cast<scalar_t>(threshold_db), static_cast<scalar_t>(slope_comp),
          static_cast<scalar_t>(knee_db), static_cast<scalar_t>(half_knee),
          static_cast<scalar_t>(inv_two_knee), static_cast<scalar_t>(thr_knee_lo_lin),
          static_cast<scalar_t>(makeup_db), static_cast<scalar_t>(makeup_lin),
          static_cast<scalar_t>(attack_coeff), static_cast<scalar_t>(1.0 - attack_coeff),
          static_cast<scalar_t>(release_coeff), static_cast<scalar_t>(rms_coeff),
          static_cast<scalar_t>(1.0 - rms_coeff), C, T);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(was_1d ? output.squeeze(0) : output, st);
}

}  // namespace torchfx
