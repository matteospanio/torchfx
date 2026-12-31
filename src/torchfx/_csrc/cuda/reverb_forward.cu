#include <torch/torch.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "torchfx/reverb_kernel.h"

namespace torchfx {

template <typename scalar_t>
__global__ void reverb_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ scratch,
    scalar_t* __restrict__ fstore_g,  // [C, kReverbNumCombs] damping state, in/out
    int* __restrict__ idx_g,          // [C, combs+allpasses] ring positions, in/out
    int64_t C,
    int64_t T,
    ReverbDims dims,
    scalar_t feedback,
    scalar_t damp,
    scalar_t input_gain,
    scalar_t allpass_fb,
    scalar_t wet,
    scalar_t dry) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;

  const scalar_t one_minus_damp = static_cast<scalar_t>(1) - damp;
  const scalar_t* in_c = input + c * T;
  scalar_t* out_c = output + c * T;
  scalar_t* buf = scratch + c * static_cast<int64_t>(dims.total);

  scalar_t fstore[kReverbNumCombs];
  int cidx[kReverbNumCombs];
  int aidx[kReverbNumAllpass];
  scalar_t* fs_c = fstore_g + c * kReverbNumCombs;
  int* idx_c = idx_g + c * (kReverbNumCombs + kReverbNumAllpass);
#pragma unroll
  for (int i = 0; i < kReverbNumCombs; ++i) {
    fstore[i] = fs_c[i];
    int p = idx_c[i];
    cidx[i] = (p >= 0 && p < dims.comb_len[i]) ? p : 0;
  }
#pragma unroll
  for (int j = 0; j < kReverbNumAllpass; ++j) {
    int p = idx_c[kReverbNumCombs + j];
    aidx[j] = (p >= 0 && p < dims.ap_len[j]) ? p : 0;
  }

  for (int64_t n = 0; n < T; ++n) {
    const scalar_t xn = in_c[n];
    const scalar_t inp = xn * input_gain;
    scalar_t acc = 0;

#pragma unroll
    for (int i = 0; i < kReverbNumCombs; ++i) {
      scalar_t* cb = buf + dims.comb_off[i];
      const scalar_t bo = cb[cidx[i]];
      fstore[i] = bo * one_minus_damp + fstore[i] * damp;
      cb[cidx[i]] = inp + fstore[i] * feedback;
      if (++cidx[i] >= dims.comb_len[i]) cidx[i] = 0;
      acc += bo;
    }
#pragma unroll
    for (int j = 0; j < kReverbNumAllpass; ++j) {
      scalar_t* ab = buf + dims.comb_total + dims.ap_off[j];
      const scalar_t bo = ab[aidx[j]];
      ab[aidx[j]] = acc + bo * allpass_fb;
      acc = bo - acc;
      if (++aidx[j] >= dims.ap_len[j]) aidx[j] = 0;
    }
    out_c[n] = xn * dry + acc * wet;
  }

#pragma unroll
  for (int i = 0; i < kReverbNumCombs; ++i) {
    fs_c[i] = fstore[i];
    idx_c[i] = cidx[i];
  }
#pragma unroll
  for (int j = 0; j < kReverbNumAllpass; ++j) idx_c[kReverbNumCombs + j] = aidx[j];
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> reverb_forward_cuda(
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
  TORCH_CHECK(x.is_cuda(), "reverb_forward_cuda: input must be on CUDA");
  TORCH_CHECK(x.dim() == 1 || x.dim() == 2,
              "reverb_forward_cuda: input must be 1D [T] or 2D [C, T]");
  TORCH_CHECK(fs > 0, "reverb_forward_cuda: fs must be positive, got ", fs);

  const c10::cuda::CUDAGuard device_guard(x.device());

  auto x_cont = x.contiguous();
  const bool was_1d = (x_cont.dim() == 1);
  if (was_1d) {
    x_cont = x_cont.unsqueeze(0);
  }
  const int64_t C = x_cont.size(0);
  const int64_t T = x_cont.size(1);

  const ReverbDims dims = compute_reverb_dims(fs);
  auto output = torch::empty_like(x_cont);
  const int n_idx = kReverbNumCombs + kReverbNumAllpass;

  torch::Tensor scratch = scratch_in, fstore = fstore_in, idx = idx_in;
  if (!scratch.defined()) {
    scratch = torch::zeros({C, static_cast<int64_t>(dims.total)}, x_cont.options());
    fstore = torch::zeros({C, kReverbNumCombs}, x_cont.options());
    idx = torch::zeros({C, n_idx}, x_cont.options().dtype(torch::kInt32));
  } else {
    TORCH_CHECK(fstore.defined() && idx.defined(),
                "reverb_forward_cuda: scratch/fstore/idx must be passed together");
    TORCH_CHECK(scratch.is_cuda() && scratch.device() == x_cont.device() && scratch.dim() == 2 &&
                    scratch.size(0) == C && scratch.size(1) == dims.total &&
                    scratch.dtype() == x_cont.dtype(),
                "reverb_forward_cuda: scratch must be CUDA [C, ", dims.total, "] on x.device()");
    TORCH_CHECK(fstore.is_cuda() && fstore.device() == x_cont.device() && fstore.dim() == 2 &&
                    fstore.size(0) == C && fstore.size(1) == kReverbNumCombs &&
                    fstore.dtype() == x_cont.dtype(),
                "reverb_forward_cuda: fstore must be CUDA [C, ", kReverbNumCombs, "] on x.device()");
    TORCH_CHECK(idx.is_cuda() && idx.device() == x_cont.device() && idx.dim() == 2 &&
                    idx.size(0) == C && idx.size(1) == n_idx && idx.dtype() == torch::kInt32,
                "reverb_forward_cuda: idx must be CUDA int32 [C, ", n_idx, "] on x.device()");
    scratch = scratch.contiguous();
    fstore = fstore.contiguous();
    idx = idx.contiguous();
  }

  if (C == 0 || T == 0) {
    return std::make_tuple(was_1d ? output.squeeze(0) : output, scratch, fstore, idx);
  }

  const int threads = 128;
  const int blocks = static_cast<int>((C + threads - 1) / threads);
  const auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(x_cont.scalar_type(), "reverb_forward_cuda", [&] {
    reverb_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        x_cont.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), scratch.data_ptr<scalar_t>(),
        fstore.data_ptr<scalar_t>(), idx.data_ptr<int>(),
        C, T, dims, static_cast<scalar_t>(feedback),
        static_cast<scalar_t>(damp), static_cast<scalar_t>(input_gain),
        static_cast<scalar_t>(allpass_fb), static_cast<scalar_t>(wet), static_cast<scalar_t>(dry));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(was_1d ? output.squeeze(0) : output, scratch, fstore, idx);
}

}  // namespace torchfx
