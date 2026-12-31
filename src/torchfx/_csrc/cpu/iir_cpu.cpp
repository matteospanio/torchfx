#include <ATen/Parallel.h>
#include <torch/torch.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>
#include "torchfx/common.h"

// Direct Form II Transposed (DF2T) CPU biquad & SOS cascade kernels.
// State is [C, 2] (biquad) or [K, C, 2] (SOS) holding {s1, s2} per (section, channel).

#ifdef _MSC_VER
#define TORCHFX_OMP_SIMD
#else
#define TORCHFX_OMP_SIMD _Pragma("omp simd")
#endif

template <typename scalar_t>
static std::tuple<torch::Tensor, torch::Tensor> biquad_forward_cpu_impl(
    const torch::Tensor& x,      // [C, T] contiguous
    const torch::Tensor& b,      // [3] contiguous
    scalar_t a1,
    scalar_t a2,
    const torch::Tensor& state)  // [C, 2] contiguous
{
  auto st = state.clone();
  const int64_t C = x.size(0);
  const int64_t T = x.size(1);
  auto y = torch::empty_like(x);
  if (C == 0 || T == 0) {
    return std::make_tuple(y, st);
  }

  const scalar_t* TORCHFX_RESTRICT xp = x.data_ptr<scalar_t>();
  scalar_t* TORCHFX_RESTRICT yp = y.data_ptr<scalar_t>();
  scalar_t* TORCHFX_RESTRICT stp = st.data_ptr<scalar_t>();
  const scalar_t* bp = b.data_ptr<scalar_t>();

  const scalar_t b0 = bp[0];
  const scalar_t b1 = bp[1];
  const scalar_t b2 = bp[2];

  auto run_range = [&](int64_t begin, int64_t end) {
    torchfx::ScopedFTZ ftz;
    for (int64_t c = begin; c < end; ++c) {
      const scalar_t* TORCHFX_RESTRICT xc = xp + c * T;
      scalar_t* TORCHFX_RESTRICT yc = yp + c * T;
      scalar_t s1 = stp[c * 2 + 0];
      scalar_t s2 = stp[c * 2 + 1];

      for (int64_t n = 0; n < T; ++n) {
        const scalar_t xn = xc[n];
        const scalar_t yn = b0 * xn + s1;
        s1 = b1 * xn - a1 * yn + s2;
        s2 = b2 * xn - a2 * yn;
        yc[n] = yn;
      }

      stp[c * 2 + 0] = s1;
      stp[c * 2 + 1] = s2;
    }
  };

  if (C > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, C, 1, run_range);
  } else {
    run_range(0, C);
  }

  return std::make_tuple(y, st);
}

template <typename scalar_t>
static std::tuple<torch::Tensor, torch::Tensor> sos_forward_cpu_impl(
    const torch::Tensor& x,      // [C, T] contiguous
    const torch::Tensor& sos,    // [K, 6] contiguous
    const torch::Tensor& state)  // [K, C, 2] contiguous
{
  auto st = state.clone();
  const int64_t K = sos.size(0);
  const int64_t C = x.size(0);
  const int64_t T = x.size(1);
  auto y = torch::empty_like(x);
  if (C == 0 || T == 0 || K == 0) {
    return std::make_tuple(y, st);
  }

  const scalar_t* sp = sos.data_ptr<scalar_t>();
  struct SosCoeffs {
    scalar_t b0, b1, b2, a1, a2;
  };
  std::vector<SosCoeffs> coeffs(K);
  for (int64_t s = 0; s < K; ++s) {
    const scalar_t a0 = sp[s * 6 + 3];
    TORCH_CHECK(a0 != scalar_t(0), "sos_forward_cpu: denominator a0 must be non-zero");
    const scalar_t inv = (a0 == scalar_t(1)) ? scalar_t(1) : (scalar_t(1) / a0);
    coeffs[s] = {
        sp[s * 6 + 0] * inv,
        sp[s * 6 + 1] * inv,
        sp[s * 6 + 2] * inv,
        sp[s * 6 + 4] * inv,
        sp[s * 6 + 5] * inv,
    };
  }

  const scalar_t* TORCHFX_RESTRICT xp = x.data_ptr<scalar_t>();
  scalar_t* TORCHFX_RESTRICT yp = y.data_ptr<scalar_t>();
  scalar_t* TORCHFX_RESTRICT stp = st.data_ptr<scalar_t>();

  static constexpr int64_t STACK_MAX = 16;

  auto run_range = [&](int64_t begin, int64_t end) {
    torchfx::ScopedFTZ ftz;
    for (int64_t c = begin; c < end; ++c) {
      scalar_t stack_s1[STACK_MAX], stack_s2[STACK_MAX];
      std::vector<scalar_t> heap_s1, heap_s2;
      scalar_t* TORCHFX_RESTRICT s1;
      scalar_t* TORCHFX_RESTRICT s2;
      if (K <= STACK_MAX) {
        s1 = stack_s1;
        s2 = stack_s2;
      } else {
        heap_s1.resize(K);
        heap_s2.resize(K);
        s1 = heap_s1.data();
        s2 = heap_s2.data();
      }

      for (int64_t s = 0; s < K; ++s) {
        const int64_t idx = (s * C + c) * 2;
        s1[s] = stp[idx + 0];
        s2[s] = stp[idx + 1];
      }

      const scalar_t* TORCHFX_RESTRICT xc = xp + c * T;
      scalar_t* TORCHFX_RESTRICT yc = yp + c * T;

      for (int64_t n = 0; n < T; ++n) {
        scalar_t v = xc[n];
        for (int64_t s = 0; s < K; ++s) {
          const auto& co = coeffs[s];
          const scalar_t out = co.b0 * v + s1[s];
          s1[s] = co.b1 * v - co.a1 * out + s2[s];
          s2[s] = co.b2 * v - co.a2 * out;
          v = out;
        }
        yc[n] = v;
      }

      for (int64_t s = 0; s < K; ++s) {
        const int64_t idx = (s * C + c) * 2;
        stp[idx + 0] = s1[s];
        stp[idx + 1] = s2[s];
      }
    }
  };

  if (C > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, C, 1, run_range);
  } else {
    run_range(0, C);
  }

  return std::make_tuple(y, st);
}

// Cache-blocked cross-channel SIMD DF2T SOS cascade.
// Inside each L1-resident [B, W] tile, the loop runs section-outer / time-inner
// so all 2 state vectors (s1, s2) and 5 coefficients stay in SIMD registers for
// the entire 256-sample tile (zero per-sample state reloads).
template <typename scalar_t>
static std::tuple<torch::Tensor, torch::Tensor> sos_forward_cpu_simd_impl(
    const torch::Tensor& x,      // [C, T] contiguous
    const torch::Tensor& sos,    // [K, 6] contiguous
    const torch::Tensor& state)  // [K, C, 2] contiguous
{
  auto st = state.clone();
  const int64_t K = sos.size(0);
  const int64_t C = x.size(0);
  const int64_t T = x.size(1);
  auto y = torch::empty_like(x);
  if (C == 0 || T == 0 || K == 0) {
    return std::make_tuple(y, st);
  }

  const scalar_t* sp = sos.data_ptr<scalar_t>();
  std::vector<scalar_t> cb0(K), cb1(K), cb2(K), ca1(K), ca2(K);
  for (int64_t s = 0; s < K; ++s) {
    const scalar_t a0 = sp[s * 6 + 3];
    TORCH_CHECK(a0 != scalar_t(0), "sos_forward_cpu: denominator a0 must be non-zero");
    const scalar_t inv = (a0 == scalar_t(1)) ? scalar_t(1) : (scalar_t(1) / a0);
    cb0[s] = sp[s * 6 + 0] * inv;
    cb1[s] = sp[s * 6 + 1] * inv;
    cb2[s] = sp[s * 6 + 2] * inv;
    ca1[s] = sp[s * 6 + 4] * inv;
    ca2[s] = sp[s * 6 + 5] * inv;
  }

  const scalar_t* TORCHFX_RESTRICT xp = x.data_ptr<scalar_t>();
  scalar_t* TORCHFX_RESTRICT yp = y.data_ptr<scalar_t>();
  scalar_t* TORCHFX_RESTRICT stp = st.data_ptr<scalar_t>();

  constexpr int64_t W = 4;
  constexpr int64_t B = 256;
  constexpr int64_t STACK_MAX_K = 16;
  const int64_t num_groups = (C + W - 1) / W;

  auto run_groups = [&](int64_t g_begin, int64_t g_end) {
    torchfx::ScopedFTZ ftz;
    alignas(64) scalar_t tile[B * W];
    alignas(64) scalar_t stack_s1[STACK_MAX_K * W];
    alignas(64) scalar_t stack_s2[STACK_MAX_K * W];
    std::vector<scalar_t> heap_s1, heap_s2;
    scalar_t* ss1;
    scalar_t* ss2;
    if (K <= STACK_MAX_K) {
      ss1 = stack_s1;
      ss2 = stack_s2;
    } else {
      heap_s1.resize(K * W);
      heap_s2.resize(K * W);
      ss1 = heap_s1.data();
      ss2 = heap_s2.data();
    }

    for (int64_t g = g_begin; g < g_end; ++g) {
      const int64_t c0 = g * W;
      const int64_t cw = std::min<int64_t>(W, C - c0);

      std::memset(ss1, 0, sizeof(scalar_t) * K * W);
      std::memset(ss2, 0, sizeof(scalar_t) * K * W);
      for (int64_t s = 0; s < K; ++s) {
        for (int64_t c = 0; c < cw; ++c) {
          const int64_t idx = (s * C + (c0 + c)) * 2;
          ss1[s * W + c] = stp[idx + 0];
          ss2[s * W + c] = stp[idx + 1];
        }
      }

      for (int64_t bt = 0; bt < T; bt += B) {
        const int64_t bb = std::min<int64_t>(B, T - bt);
        if (cw < W) std::memset(tile, 0, sizeof(scalar_t) * bb * W);

        // Gather [cw, bb] -> tile[bb][W]
        for (int64_t c = 0; c < cw; ++c) {
          const scalar_t* xrow = xp + (c0 + c) * T + bt;
          for (int64_t n = 0; n < bb; ++n) tile[n * W + c] = xrow[n];
        }

        // Section-outer, time-inner inside the L1 tile: state vectors stay in registers.
        for (int64_t s = 0; s < K; ++s) {
          const scalar_t b0 = cb0[s], b1 = cb1[s], b2 = cb2[s], a1 = ca1[s], a2 = ca2[s];
          scalar_t p1[W], p2[W];
          for (int64_t c = 0; c < W; ++c) {
            p1[c] = ss1[s * W + c];
            p2[c] = ss2[s * W + c];
          }
          for (int64_t n = 0; n < bb; ++n) {
            scalar_t* TORCHFX_RESTRICT row = &tile[n * W];
            TORCHFX_OMP_SIMD
            for (int64_t c = 0; c < W; ++c) {
              const scalar_t xi = row[c];
              const scalar_t yn = b0 * xi + p1[c];
              p1[c] = b1 * xi - a1 * yn + p2[c];
              p2[c] = b2 * xi - a2 * yn;
              row[c] = yn;
            }
          }
          for (int64_t c = 0; c < W; ++c) {
            ss1[s * W + c] = p1[c];
            ss2[s * W + c] = p2[c];
          }
        }

        // Scatter tile[bb][cw] -> y[c0..][bt..]
        for (int64_t c = 0; c < cw; ++c) {
          scalar_t* yrow = yp + (c0 + c) * T + bt;
          for (int64_t n = 0; n < bb; ++n) yrow[n] = tile[n * W + c];
        }
      }

      for (int64_t s = 0; s < K; ++s) {
        for (int64_t c = 0; c < cw; ++c) {
          const int64_t idx = (s * C + (c0 + c)) * 2;
          stp[idx + 0] = ss1[s * W + c];
          stp[idx + 1] = ss2[s * W + c];
        }
      }
    }
  };

  if (num_groups > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, num_groups, 1, run_groups);
  } else {
    run_groups(0, num_groups);
  }

  return std::make_tuple(y, st);
}

std::tuple<torch::Tensor, torch::Tensor> biquad_forward_cpu(
    const torch::Tensor& x,      // [C, T]
    const torch::Tensor& b,      // [3]
    double a1,
    double a2,
    const torch::Tensor& state)  // [C, 2]
{
  TORCH_CHECK(!x.is_cuda(), "biquad_forward_cpu: x must be on CPU");
  TORCH_CHECK(!b.is_cuda(), "biquad_forward_cpu: b must be on CPU");
  TORCH_CHECK(!state.is_cuda(), "biquad_forward_cpu: state must be on CPU");
  TORCH_CHECK(x.dim() == 2, "biquad_forward_cpu: x must be [C, T]");
  TORCH_CHECK(b.dim() == 1 && b.numel() == 3, "biquad_forward_cpu: b must be 1D with 3 elements");
  TORCH_CHECK(state.dim() == 2 && state.size(0) == x.size(0) && state.size(1) == 2,
              "biquad_forward_cpu: state must be [C, 2]");
  TORCH_CHECK(x.is_floating_point(), "biquad_forward_cpu: x must be floating-point");

  const auto exec_dtype = (x.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;
  const auto x_exec = x.to(exec_dtype).contiguous();
  const auto b_exec = b.to(exec_dtype).contiguous();
  const auto st_exec = state.to(exec_dtype).contiguous();

  if (exec_dtype == torch::kFloat32) {
    return biquad_forward_cpu_impl<float>(
        x_exec, b_exec, static_cast<float>(a1), static_cast<float>(a2), st_exec);
  }
  return biquad_forward_cpu_impl<double>(x_exec, b_exec, a1, a2, st_exec);
}

std::tuple<torch::Tensor, torch::Tensor> sos_forward_cpu(
    const torch::Tensor& x,      // [C, T]
    const torch::Tensor& sos,    // [K, 6]
    const torch::Tensor& state)  // [K, C, 2]
{
  TORCH_CHECK(!x.is_cuda(), "sos_forward_cpu: x must be on CPU");
  TORCH_CHECK(!sos.is_cuda(), "sos_forward_cpu: sos must be on CPU");
  TORCH_CHECK(!state.is_cuda(), "sos_forward_cpu: state must be on CPU");
  TORCH_CHECK(x.dim() == 2, "sos_forward_cpu: x must be [C, T]");
  TORCH_CHECK(sos.dim() == 2 && sos.size(1) == 6, "sos_forward_cpu: sos must be [K, 6]");
  TORCH_CHECK(state.dim() == 3 && state.size(0) == sos.size(0) &&
                  state.size(1) == x.size(0) && state.size(2) == 2,
              "sos_forward_cpu: state must be [K, C, 2]");
  TORCH_CHECK(x.is_floating_point(), "sos_forward_cpu: x must be floating-point");

  const auto exec_dtype = (x.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;
  const auto x_exec = x.to(exec_dtype).contiguous();
  const auto sos_exec = sos.to(exec_dtype).contiguous();
  const auto st_exec = state.to(exec_dtype).contiguous();

  // Keep env-var toggles readable per-call so test_simd_sos.py can A/B in-process.
  const char* no_simd = std::getenv("TORCHFX_NO_SIMD");
  const char* force_simd = std::getenv("TORCHFX_FORCE_SIMD");
  const int64_t C = x_exec.size(0);
  const int64_t nthreads = std::max<int64_t>(1, static_cast<int64_t>(at::get_num_threads()));
  // Engage W=4 SIMD only when enough groups exist to keep cores busy (C >= 4 * nthreads,
  // or C >= 4 when single-threaded), avoiding half-idle cores at e.g. C=8 on 4 cores.
  const bool use_simd =
      (no_simd == nullptr || no_simd[0] != '1') &&
      ((force_simd != nullptr && force_simd[0] == '1') || C >= 4 * nthreads);

  if (exec_dtype == torch::kFloat32) {
    return use_simd ? sos_forward_cpu_simd_impl<float>(x_exec, sos_exec, st_exec)
                    : sos_forward_cpu_impl<float>(x_exec, sos_exec, st_exec);
  }
  return use_simd ? sos_forward_cpu_simd_impl<double>(x_exec, sos_exec, st_exec)
                  : sos_forward_cpu_impl<double>(x_exec, sos_exec, st_exec);
}
