#include <torch/torch.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <vector>
#include "torchfx/parallel_scan.h"
#include "torchfx/biquad_kernel.h"

namespace torchfx {

std::tuple<torch::Tensor, torch::Tensor> sos_forward_cuda(
    const torch::Tensor& x,          // [C, T]
    const torch::Tensor& sos,        // [K, 6] (device — only used on sequential branch if needed)
    const torch::Tensor& sos_cpu_in, // [K, 6] (CPU float64 preferred)
    const torch::Tensor& state,      // [K, C, 2]
    int threshold) {
  TORCH_CHECK(x.is_cuda(), "sos_forward_cuda: input must be on CUDA");
  TORCH_CHECK(x.dim() == 2, "sos_forward_cuda: input must be [C, T]");
  TORCH_CHECK(sos.dim() == 2 && sos.size(1) == 6, "sos_forward_cuda: sos must be [K, 6]");
  TORCH_CHECK(!sos_cpu_in.is_cuda() && sos_cpu_in.dim() == 2 && sos_cpu_in.size(1) == 6,
              "sos_forward_cuda: sos_cpu must be CPU [K, 6]");
  TORCH_CHECK(state.is_cuda() && state.device() == x.device(),
              "sos_forward_cuda: state must be on the same CUDA device as x");

  const c10::cuda::CUDAGuard device_guard(x.device());

  auto x_c = x.contiguous();
  const int64_t K = sos_cpu_in.size(0);
  const int64_t C = x_c.size(0);
  const int64_t T = x_c.size(1);

  TORCH_CHECK(state.dim() == 3 && state.size(0) == K && state.size(1) == C && state.size(2) == 2,
              "sos_forward_cuda: state must be [K, C, 2]");
  TORCH_CHECK(state.scalar_type() == x_c.scalar_type(),
              "sos_forward_cuda: state dtype must match x dtype");

  // Materialize contiguous state; if input was non-contiguous we copy back at the
  // end so in-place CUDA-graph state updates are never silently dropped.
  const bool state_was_contig = state.is_contiguous();
  torch::Tensor state_c = state_was_contig ? state : state.contiguous();

  if (C == 0 || T == 0 || K == 0) {
    return std::make_tuple(torch::empty({C, T}, x_c.options()), state);
  }

  // Extract normalized [b0, b1, b2, a1, a2] directly from CPU float64 pointer
  // (avoids 5*K tensor-index + .item<double>() calls).
  auto sos_cpu_f64 = (sos_cpu_in.scalar_type() == torch::kFloat64 && sos_cpu_in.is_contiguous())
                         ? sos_cpu_in
                         : sos_cpu_in.to(torch::kFloat64).contiguous();
  const double* sp = sos_cpu_f64.data_ptr<double>();

  // Small-T sequential branch: fuse ALL K sections into ONE CUDA launch + ONE
  // output allocation (reads device-resident `sos` directly so CUDA graph
  // capture sees zero H2D copies and skips all scan scratch allocations!).
  if (T <= threshold) {
    TORCH_CHECK(sos.is_cuda() && sos.device() == x_c.device(),
                "sos_forward_cuda: sos must be on the same CUDA device as x");
    auto sos_dev = (sos.scalar_type() == x_c.scalar_type() && sos.is_contiguous())
                       ? sos
                       : sos.to(x_c.scalar_type()).contiguous();
    auto y_out = torch::empty({C, T}, x_c.options());
    fused_sos_sequential_into(x_c, sos_dev, state_c, y_out);
    if (!state_was_contig) {
      const_cast<torch::Tensor&>(state).copy_(state_c);
    }
    return std::make_tuple(y_out, state);
  }

  // Parallel scan branch (T > threshold).
  const char* fused_env = std::getenv("TORCHFX_FUSED_SCAN");
  const bool use_fused = (fused_env == nullptr) || (fused_env[0] != '0');

  auto opts = x_c.options();
  auto y_a = torch::empty({C, T}, opts);
  torch::Tensor y_b = (K > 1) ? torch::empty({C, T}, opts) : torch::Tensor();
  auto next_state = torch::empty({K, C, 2}, opts);

  const int64_t num_blocks = (T + 512 - 1) / 512;
  auto i32 = opts.dtype(torch::kInt32);
  torch::Tensor block_agg, status, aggregate, prefix, tile_counter;
  if (use_fused) {
    TORCH_CHECK(K < (int64_t{1} << 29),
                "fused scan: cascade depth ", K, " exceeds the epoch-tag range (2^29)");
    status = torch::zeros({C * num_blocks}, i32);
    aggregate = torch::empty({C * num_blocks * 6}, opts);
    prefix = torch::empty({C * num_blocks * 6}, opts);
    tile_counter = torch::zeros({K * C}, i32);
  } else {
    block_agg = torch::empty({C * num_blocks * 6}, opts);
  }

  torch::Tensor section_input = x_c;
  for (int64_t s = 0; s < K; ++s) {
    const double a0 = sp[s * 6 + 3];
    TORCH_CHECK(a0 != 0.0, "sos_forward_cuda: denominator a0 must be non-zero");
    const double inv = (a0 == 1.0) ? 1.0 : (1.0 / a0);
    const double b0 = sp[s * 6 + 0] * inv;
    const double b1 = sp[s * 6 + 1] * inv;
    const double b2 = sp[s * 6 + 2] * inv;
    const double a1 = sp[s * 6 + 4] * inv;
    const double a2 = sp[s * 6 + 5] * inv;

    torch::Tensor& y_out = (s % 2 == 0) ? y_a : y_b;
    auto state_s = state_c[s];
    auto next_state_s = next_state[s];

    if (use_fused) {
      auto counter_s = tile_counter.narrow(0, s * C, C);
      fused_sos_scan_df2t_into(section_input, b0, b1, b2, a1, a2, state_s,
                               y_out, next_state_s, status, aggregate, prefix,
                               counter_s, static_cast<int>(s));
    } else {
      oracle_sos_scan_df2t_into(section_input, b0, b1, b2, a1, a2, state_s,
                                y_out, next_state_s, block_agg);
    }
    section_input = y_out;
  }

  // Single state writeback for all K sections (preserves CUDA-graph state buffer
  // address stability with 1 copy instead of K state_update kernel launches).
  const_cast<torch::Tensor&>(state).copy_(next_state);
  return std::make_tuple(section_input, state);
}

std::tuple<torch::Tensor, torch::Tensor> biquad_forward_cuda(
    const torch::Tensor& x,
    double b0, double b1, double b2,
    double a1,
    double a2,
    const torch::Tensor& state,
    int threshold) {
  TORCH_CHECK(x.is_cuda(), "biquad_forward_cuda: input must be on CUDA");
  TORCH_CHECK(x.dim() == 2, "biquad_forward_cuda: input must be [C, T]");
  TORCH_CHECK(state.dim() == 2 && state.size(0) == x.size(0) && state.size(1) == 2,
              "biquad_forward_cuda: state must be [C, 2]");

  const c10::cuda::CUDAGuard device_guard(x.device());
  auto sos_cpu = torch::tensor({{b0, b1, b2, 1.0, a1, a2}},
                               torch::TensorOptions().dtype(torch::kFloat64));
  auto sos_dev = sos_cpu.to(x.options());
  // sos_forward_cuda expects [K=1, C, 2] state and mutates it in place.
  auto state_3d = state.unsqueeze(0);
  auto [y, new_state_3d] = sos_forward_cuda(x, sos_dev, sos_cpu, state_3d, threshold);
  return std::make_tuple(y, new_state_3d.squeeze(0));
}

}  // namespace torchfx
