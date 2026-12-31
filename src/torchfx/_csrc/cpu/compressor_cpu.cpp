#include <ATen/Parallel.h>
#include <torch/torch.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "torchfx/common.h"

template <typename scalar_t, bool IsRMS>
static void compressor_loop(
    const scalar_t* TORCHFX_RESTRICT in_ptr,
    scalar_t* TORCHFX_RESTRICT out_ptr,
    scalar_t* TORCHFX_RESTRICT state_ptr,  // [C, 3] = (y1, yL, ms), in/out
    int64_t C,
    int64_t T,
    scalar_t threshold_db,
    scalar_t slope_comp,
    scalar_t knee_db,
    scalar_t half_knee,
    scalar_t inv_two_knee,
    scalar_t thr_knee_lo_lin,
    scalar_t makeup_db,
    scalar_t makeup_lin,
    scalar_t attack_coeff,
    scalar_t one_minus_attack,
    scalar_t release_coeff,
    scalar_t rms_coeff,
    scalar_t one_minus_rms) {
  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  constexpr scalar_t k20Log10_2 = static_cast<scalar_t>(6.02059991327962390427);
  constexpr scalar_t kLog2_10_Div20 = static_cast<scalar_t>(0.16609640474436811739);

  auto run_range = [&](int64_t begin, int64_t end) {
    torchfx::ScopedFTZ ftz;
    for (int64_t c = begin; c < end; ++c) {
      const scalar_t* TORCHFX_RESTRICT in_c = in_ptr + c * T;
      scalar_t* TORCHFX_RESTRICT out_c = out_ptr + c * T;

      scalar_t y1 = state_ptr[c * 3 + 0];
      scalar_t yL = state_ptr[c * 3 + 1];
      scalar_t ms = state_ptr[c * 3 + 2];

      for (int64_t n = 0; n < T; ++n) {
        const scalar_t xn = in_c[n];

        scalar_t rect;
        if constexpr (IsRMS) {
          ms = rms_coeff * ms + one_minus_rms * xn * xn;
          rect = std::sqrt(std::max(ms, scalar_t(0)));
        } else {
          rect = std::abs(xn);
        }

        y1 = std::max(rect, release_coeff * y1);
        yL = attack_coeff * yL + one_minus_attack * y1;

        if (yL <= thr_knee_lo_lin) {
          out_c[n] = makeup_lin * xn;
          continue;
        }

        const scalar_t L = k20Log10_2 * std::log2(std::max(yL, eps));
        const scalar_t over = L - threshold_db;
        scalar_t gr_db;
        if (knee_db > scalar_t(0) && over <= half_knee) {
          const scalar_t t = over + half_knee;
          gr_db = slope_comp * t * t * inv_two_knee;
        } else {
          gr_db = slope_comp * over;
        }

        const scalar_t g = std::exp2((gr_db + makeup_db) * kLog2_10_Div20);
        out_c[n] = g * xn;
      }

      state_ptr[c * 3 + 0] = y1;
      state_ptr[c * 3 + 1] = yL;
      state_ptr[c * 3 + 2] = ms;
    }
  };

  if (C > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, C, 1, run_range);
  } else {
    run_range(0, C);
  }
}

std::tuple<torch::Tensor, torch::Tensor> compressor_forward_cpu(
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
  TORCH_CHECK(!x.is_cuda(), "compressor_forward_cpu: input must be on CPU");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "compressor_forward_cpu: input must be 1D [T] or 2D [C, T]");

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
    TORCH_CHECK(!st.is_cuda() && st.dim() == 2 && st.size(0) == C && st.size(1) == 3 &&
                    st.dtype() == x_cont.dtype(),
                "compressor_forward_cpu: state must be CPU [C, 3] with the input dtype");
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

  AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "compressor_forward_cpu", [&] {
    if (detector == 1) {
      compressor_loop<scalar_t, true>(
          x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), st.data_ptr<scalar_t>(), C, T,
          static_cast<scalar_t>(threshold_db), static_cast<scalar_t>(slope_comp),
          static_cast<scalar_t>(knee_db), static_cast<scalar_t>(half_knee),
          static_cast<scalar_t>(inv_two_knee), static_cast<scalar_t>(thr_knee_lo_lin),
          static_cast<scalar_t>(makeup_db), static_cast<scalar_t>(makeup_lin),
          static_cast<scalar_t>(attack_coeff), static_cast<scalar_t>(1.0 - attack_coeff),
          static_cast<scalar_t>(release_coeff), static_cast<scalar_t>(rms_coeff),
          static_cast<scalar_t>(1.0 - rms_coeff));
    } else {
      compressor_loop<scalar_t, false>(
          x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), st.data_ptr<scalar_t>(), C, T,
          static_cast<scalar_t>(threshold_db), static_cast<scalar_t>(slope_comp),
          static_cast<scalar_t>(knee_db), static_cast<scalar_t>(half_knee),
          static_cast<scalar_t>(inv_two_knee), static_cast<scalar_t>(thr_knee_lo_lin),
          static_cast<scalar_t>(makeup_db), static_cast<scalar_t>(makeup_lin),
          static_cast<scalar_t>(attack_coeff), static_cast<scalar_t>(1.0 - attack_coeff),
          static_cast<scalar_t>(release_coeff), static_cast<scalar_t>(rms_coeff),
          static_cast<scalar_t>(1.0 - rms_coeff));
    }
  });

  return std::make_tuple(was_1d ? output.squeeze(0) : output, st);
}
