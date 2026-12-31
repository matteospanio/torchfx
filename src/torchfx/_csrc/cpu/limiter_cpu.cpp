#include <ATen/Parallel.h>
#include <torch/torch.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include "torchfx/common.h"

// CPU look-ahead brick-wall limiter.
// When `peak_env` is undefined, computes the forward look-ahead peak
//   peak[n] = max_{0 <= k <= L} |x[n+k]|
// in O(T) time via a monotonic deque directly inside each channel loop (zero
// intermediate [C, T] allocations, independent of lookahead length L).

template <typename scalar_t>
static void limiter_loop_precomputed(
    const scalar_t* TORCHFX_RESTRICT in_ptr,
    const scalar_t* TORCHFX_RESTRICT peak_ptr,
    scalar_t* TORCHFX_RESTRICT out_ptr,
    scalar_t* TORCHFX_RESTRICT state_ptr,  // [C, 1] = (g), in/out
    int64_t C,
    int64_t T,
    scalar_t threshold_lin,
    scalar_t attack_coeff,
    scalar_t release_coeff) {
  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  constexpr scalar_t one = static_cast<scalar_t>(1);
  const scalar_t one_minus_attack = one - attack_coeff;
  const scalar_t one_minus_release = one - release_coeff;

  auto run_range = [&](int64_t begin, int64_t end) {
    torchfx::ScopedFTZ ftz;
    for (int64_t c = begin; c < end; ++c) {
      const scalar_t* TORCHFX_RESTRICT in_c = in_ptr + c * T;
      const scalar_t* TORCHFX_RESTRICT peak_c = peak_ptr + c * T;
      scalar_t* TORCHFX_RESTRICT out_c = out_ptr + c * T;

      scalar_t g = state_ptr[c];
      for (int64_t n = 0; n < T; ++n) {
        const scalar_t gr = std::min(one, threshold_lin / std::max(peak_c[n], eps));
        if (gr < g) {
          g = attack_coeff * g + one_minus_attack * gr;
        } else {
          g = release_coeff * g + one_minus_release * gr;
        }
        const scalar_t clamp = threshold_lin / std::max(std::abs(in_c[n]), eps);
        out_c[n] = std::min(g, clamp) * in_c[n];
      }
      state_ptr[c] = g;
    }
  };

  if (C > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, C, 1, run_range);
  } else {
    run_range(0, C);
  }
}

template <typename scalar_t>
static void limiter_loop_fused(
    const scalar_t* TORCHFX_RESTRICT in_ptr,
    scalar_t* TORCHFX_RESTRICT out_ptr,
    scalar_t* TORCHFX_RESTRICT state_ptr,  // [C, 1] = (g), in/out
    int64_t C,
    int64_t T,
    int64_t lookahead,
    scalar_t threshold_lin,
    scalar_t attack_coeff,
    scalar_t release_coeff) {
  constexpr scalar_t eps = static_cast<scalar_t>(1e-12);
  constexpr scalar_t one = static_cast<scalar_t>(1);
  const scalar_t one_minus_attack = one - attack_coeff;
  const scalar_t one_minus_release = one - release_coeff;

  auto run_range = [&](int64_t begin, int64_t end) {
    torchfx::ScopedFTZ ftz;
    std::deque<int64_t> dq;
    for (int64_t c = begin; c < end; ++c) {
      const scalar_t* TORCHFX_RESTRICT in_c = in_ptr + c * T;
      scalar_t* TORCHFX_RESTRICT out_c = out_ptr + c * T;

      scalar_t g = state_ptr[c];
      if (lookahead <= 0) {
        for (int64_t n = 0; n < T; ++n) {
          const scalar_t ax = std::abs(in_c[n]);
          const scalar_t gr = std::min(one, threshold_lin / std::max(ax, eps));
          if (gr < g) {
            g = attack_coeff * g + one_minus_attack * gr;
          } else {
            g = release_coeff * g + one_minus_release * gr;
          }
          const scalar_t clamp = threshold_lin / std::max(ax, eps);
          out_c[n] = std::min(g, clamp) * in_c[n];
        }
      } else {
        dq.clear();
        const int64_t init_end = std::min<int64_t>(T - 1, lookahead);
        for (int64_t j = 0; j <= init_end; ++j) {
          const scalar_t aj = std::abs(in_c[j]);
          while (!dq.empty() && std::abs(in_c[dq.back()]) <= aj) {
            dq.pop_back();
          }
          dq.push_back(j);
        }

        for (int64_t n = 0; n < T; ++n) {
          if (n > 0) {
            if (!dq.empty() && dq.front() < n) {
              dq.pop_front();
            }
            const int64_t j = n + lookahead;
            if (j < T) {
              const scalar_t aj = std::abs(in_c[j]);
              while (!dq.empty() && std::abs(in_c[dq.back()]) <= aj) {
                dq.pop_back();
              }
              dq.push_back(j);
            }
          }
          const scalar_t peak_n = std::abs(in_c[dq.front()]);
          const scalar_t gr = std::min(one, threshold_lin / std::max(peak_n, eps));
          if (gr < g) {
            g = attack_coeff * g + one_minus_attack * gr;
          } else {
            g = release_coeff * g + one_minus_release * gr;
          }
          const scalar_t clamp = threshold_lin / std::max(std::abs(in_c[n]), eps);
          out_c[n] = std::min(g, clamp) * in_c[n];
        }
      }
      state_ptr[c] = g;
    }
  };

  if (C > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, C, 1, run_range);
  } else {
    run_range(0, C);
  }
}

std::tuple<torch::Tensor, torch::Tensor> limiter_forward_cpu(
    const torch::Tensor& x,
    const torch::Tensor& peak_env,
    double threshold_lin,
    double attack_coeff,
    double release_coeff,
    const torch::Tensor& state,
    int64_t lookahead_samples) {
  TORCH_CHECK(!x.is_cuda(), "limiter_forward_cpu: input must be on CPU");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "limiter_forward_cpu: input must be 1D [T] or 2D [C, T]");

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
    st = torch::ones({C, 1}, x_cont.options());
  } else {
    TORCH_CHECK(!st.is_cuda() && st.dim() == 2 && st.size(0) == C && st.size(1) == 1 &&
                    st.dtype() == x_cont.dtype(),
                "limiter_forward_cpu: state must be CPU [C, 1] with the input dtype");
    st = st.contiguous();
  }

  if (C == 0 || T == 0) {
    return std::make_tuple(was_1d ? output.squeeze(0) : output, st);
  }

  if (peak_env.defined()) {
    TORCH_CHECK(!peak_env.is_cuda() && peak_env.dtype() == x.dtype() &&
                    peak_env.sizes() == x.sizes(),
                "limiter_forward_cpu: peak_env must be CPU with matching shape and dtype");
    auto peak_cont = peak_env.contiguous();
    if (was_1d) peak_cont = peak_cont.unsqueeze(0);
    AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "limiter_forward_cpu", [&] {
      limiter_loop_precomputed<scalar_t>(
          x_cont.data_ptr<scalar_t>(), peak_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(),
          st.data_ptr<scalar_t>(), C, T, static_cast<scalar_t>(threshold_lin),
          static_cast<scalar_t>(attack_coeff), static_cast<scalar_t>(release_coeff));
    });
  } else {
    AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "limiter_forward_cpu", [&] {
      limiter_loop_fused<scalar_t>(
          x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), st.data_ptr<scalar_t>(),
          C, T, lookahead_samples, static_cast<scalar_t>(threshold_lin),
          static_cast<scalar_t>(attack_coeff), static_cast<scalar_t>(release_coeff));
    });
  }

  return std::make_tuple(was_1d ? output.squeeze(0) : output, st);
}
