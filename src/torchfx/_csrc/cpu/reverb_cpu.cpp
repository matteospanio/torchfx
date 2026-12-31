#include <ATen/Parallel.h>
#include <torch/torch.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "torchfx/common.h"
#include "torchfx/reverb_kernel.h"

namespace {

template <typename scalar_t>
void reverb_loop(
    const scalar_t* TORCHFX_RESTRICT in_ptr,
    scalar_t* TORCHFX_RESTRICT out_ptr,
    scalar_t* TORCHFX_RESTRICT scratch,
    scalar_t* TORCHFX_RESTRICT fstore_ptr,
    int* TORCHFX_RESTRICT idx_ptr,
    int64_t C,
    int64_t T,
    const torchfx::ReverbDims& dims,
    scalar_t feedback,
    scalar_t damp,
    scalar_t input_gain,
    scalar_t allpass_fb,
    scalar_t wet,
    scalar_t dry) {
  const scalar_t one_minus_damp = static_cast<scalar_t>(1) - damp;
  constexpr int n_idx = torchfx::kReverbNumCombs + torchfx::kReverbNumAllpass;

  auto run_range = [&](int64_t begin, int64_t end) {
    torchfx::ScopedFTZ ftz;
    for (int64_t c = begin; c < end; ++c) {
      const scalar_t* TORCHFX_RESTRICT in_c = in_ptr + c * T;
      scalar_t* TORCHFX_RESTRICT out_c = out_ptr + c * T;
      scalar_t* buf = scratch + c * static_cast<int64_t>(dims.total);

      scalar_t fstore[torchfx::kReverbNumCombs];
      int cidx[torchfx::kReverbNumCombs];
      int aidx[torchfx::kReverbNumAllpass];
      scalar_t* fs_c = fstore_ptr + c * torchfx::kReverbNumCombs;
      int* idx_c = idx_ptr + c * n_idx;
      for (int i = 0; i < torchfx::kReverbNumCombs; ++i) {
        fstore[i] = fs_c[i];
        int p = idx_c[i];
        cidx[i] = (p >= 0 && p < dims.comb_len[i]) ? p : 0;
      }
      for (int j = 0; j < torchfx::kReverbNumAllpass; ++j) {
        int p = idx_c[torchfx::kReverbNumCombs + j];
        aidx[j] = (p >= 0 && p < dims.ap_len[j]) ? p : 0;
      }

      for (int64_t n = 0; n < T; ++n) {
        const scalar_t xn = in_c[n];
        const scalar_t inp = xn * input_gain;
        scalar_t acc = 0;

        for (int i = 0; i < torchfx::kReverbNumCombs; ++i) {
          scalar_t* cb = buf + dims.comb_off[i];
          const scalar_t bo = cb[cidx[i]];
          fstore[i] = bo * one_minus_damp + fstore[i] * damp;
          cb[cidx[i]] = inp + fstore[i] * feedback;
          if (++cidx[i] >= dims.comb_len[i]) cidx[i] = 0;
          acc += bo;
        }
        for (int j = 0; j < torchfx::kReverbNumAllpass; ++j) {
          scalar_t* ab = buf + dims.comb_total + dims.ap_off[j];
          const scalar_t bo = ab[aidx[j]];
          ab[aidx[j]] = acc + bo * allpass_fb;
          acc = bo - acc;
          if (++aidx[j] >= dims.ap_len[j]) aidx[j] = 0;
        }
        out_c[n] = xn * dry + acc * wet;
      }

      for (int i = 0; i < torchfx::kReverbNumCombs; ++i) {
        fs_c[i] = fstore[i];
        idx_c[i] = cidx[i];
      }
      for (int j = 0; j < torchfx::kReverbNumAllpass; ++j) {
        idx_c[torchfx::kReverbNumCombs + j] = aidx[j];
      }
    }
  };

  if (C > 1 && C * T >= torchfx::kCpuParallelMinWork) {
    at::parallel_for(0, C, 1, run_range);
  } else {
    run_range(0, C);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> reverb_forward_cpu(
    const torch::Tensor& x,
    int fs,
    double feedback,
    double damp,
    double input_gain,
    double allpass_fb,
    double wet,
    double dry,
    const torch::Tensor& scratch_in,
    const torch::Tensor& fstore_in,
    const torch::Tensor& idx_in) {
  TORCH_CHECK(!x.is_cuda(), "reverb_forward_cpu: input must be on CPU");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "reverb_forward_cpu: input must be 1D [T] or 2D [C, T]");
  TORCH_CHECK(fs > 0, "reverb_forward_cpu: fs must be positive, got ", fs);

  auto x_cont = x.contiguous();
  const bool was_1d = (x_cont.dim() == 1);
  if (was_1d) {
    x_cont = x_cont.unsqueeze(0);
  }
  const int64_t C = x_cont.size(0);
  const int64_t T = x_cont.size(1);

  const torchfx::ReverbDims dims = torchfx::compute_reverb_dims(fs);
  auto output = torch::empty_like(x_cont);
  const int n_idx = torchfx::kReverbNumCombs + torchfx::kReverbNumAllpass;

  torch::Tensor scratch = scratch_in, fstore = fstore_in, idx = idx_in;
  if (!scratch.defined()) {
    scratch = torch::zeros({C, static_cast<int64_t>(dims.total)}, x_cont.options());
    fstore = torch::zeros({C, torchfx::kReverbNumCombs}, x_cont.options());
    idx = torch::zeros({C, n_idx}, x_cont.options().dtype(torch::kInt32));
  } else {
    TORCH_CHECK(fstore.defined() && idx.defined(),
                "reverb_forward_cpu: scratch/fstore/idx must be passed together");
    TORCH_CHECK(!scratch.is_cuda() && scratch.dim() == 2 && scratch.size(0) == C &&
                    scratch.size(1) == dims.total && scratch.dtype() == x_cont.dtype(),
                "reverb_forward_cpu: scratch must be CPU [C, ", dims.total, "] with input dtype");
    TORCH_CHECK(!fstore.is_cuda() && fstore.dim() == 2 && fstore.size(0) == C &&
                    fstore.size(1) == torchfx::kReverbNumCombs && fstore.dtype() == x_cont.dtype(),
                "reverb_forward_cpu: fstore must be CPU [C, ", torchfx::kReverbNumCombs, "]");
    TORCH_CHECK(!idx.is_cuda() && idx.dim() == 2 && idx.size(0) == C && idx.size(1) == n_idx &&
                    idx.dtype() == torch::kInt32,
                "reverb_forward_cpu: idx must be CPU int32 [C, ", n_idx, "]");
    scratch = scratch.contiguous();
    fstore = fstore.contiguous();
    idx = idx.contiguous();
  }

  if (C == 0 || T == 0) {
    return std::make_tuple(was_1d ? output.squeeze(0) : output, scratch, fstore, idx);
  }

  AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "reverb_forward_cpu", [&] {
    reverb_loop<scalar_t>(
        x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), scratch.data_ptr<scalar_t>(),
        fstore.data_ptr<scalar_t>(), idx.data_ptr<int>(),
        C, T, dims, static_cast<scalar_t>(feedback), static_cast<scalar_t>(damp),
        static_cast<scalar_t>(input_gain), static_cast<scalar_t>(allpass_fb),
        static_cast<scalar_t>(wet), static_cast<scalar_t>(dry));
  });

  return std::make_tuple(was_1d ? output.squeeze(0) : output, scratch, fstore, idx);
}
