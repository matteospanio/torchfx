#include <torch/extension.h>

#ifdef WITH_CUDA
#include "torchfx/biquad_kernel.h"
#include "torchfx/compressor_kernel.h"
#include "torchfx/delay_kernel.h"
#include "torchfx/expander_kernel.h"
#include "torchfx/limiter_kernel.h"
#include "torchfx/reverb_kernel.h"

namespace {

std::tuple<torch::Tensor, torch::Tensor> biquad_forward(
    const torch::Tensor& x,
    const torch::Tensor& b,
    double a1,
    double a2,
    const torch::Tensor& state,
    int threshold) {
  TORCH_CHECK(x.is_cuda(), "torchfx_ext.biquad_forward is CUDA-only; CPU uses fluxion-dsp");
  auto b_cpu = b.is_cuda() ? b.detach().cpu() : b;
  const double b0 = b_cpu[0].item<double>();
  const double b1 = b_cpu[1].item<double>();
  const double b2 = b_cpu[2].item<double>();
  return torchfx::biquad_forward_cuda(x, b0, b1, b2, a1, a2, state, threshold);
}

std::tuple<torch::Tensor, torch::Tensor> sos_forward(
    const torch::Tensor& x,
    const torch::Tensor& sos,
    const torch::Tensor& sos_cpu,
    const torch::Tensor& state,
    int threshold) {
  TORCH_CHECK(x.is_cuda(), "torchfx_ext.sos_forward is CUDA-only; CPU uses fluxion-dsp");
  return torchfx::sos_forward_cuda(x, sos, sos_cpu, state, threshold);
}

torch::Tensor delay_line_forward(
    const torch::Tensor& x,
    int delay_samples,
    double decay,
    double mix) {
  TORCH_CHECK(x.is_cuda(), "torchfx_ext.delay_line_forward is CUDA-only; CPU uses fluxion-dsp");
  return torchfx::delay_line_forward_cuda(x, delay_samples, decay, mix);
}

std::tuple<torch::Tensor, torch::Tensor> compressor_forward(
    const torch::Tensor& x,
    double threshold_db,
    double inv_ratio,
    double knee_db,
    double makeup_db,
    double attack_coeff,
    double release_coeff,
    double rms_coeff,
    int detector,
    const c10::optional<torch::Tensor>& state_opt) {
  TORCH_CHECK(x.is_cuda(), "torchfx_ext.compressor_forward is CUDA-only; CPU uses fluxion-dsp");
  const torch::Tensor state = state_opt.has_value() ? *state_opt : torch::Tensor();
  return torchfx::compressor_forward_cuda(
      x, threshold_db, inv_ratio, knee_db, makeup_db, attack_coeff, release_coeff, rms_coeff,
      detector, state);
}

std::tuple<torch::Tensor, torch::Tensor> expander_forward(
    const torch::Tensor& x,
    double threshold_db,
    double slope,
    double knee_db,
    double floor_db,
    double attack_coeff,
    double release_coeff,
    double rms_coeff,
    int detector,
    const c10::optional<torch::Tensor>& state_opt) {
  TORCH_CHECK(x.is_cuda(), "torchfx_ext.expander_forward is CUDA-only; CPU uses fluxion-dsp");
  const torch::Tensor state = state_opt.has_value() ? *state_opt : torch::Tensor();
  return torchfx::expander_forward_cuda(
      x, threshold_db, slope, knee_db, floor_db, attack_coeff, release_coeff, rms_coeff, detector,
      state);
}

std::tuple<torch::Tensor, torch::Tensor> limiter_forward(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& peak_env_opt,
    double threshold_lin,
    double attack_coeff,
    double release_coeff,
    const c10::optional<torch::Tensor>& state_opt,
    int64_t lookahead_samples) {
  TORCH_CHECK(x.is_cuda(), "torchfx_ext.limiter_forward is CUDA-only; CPU uses fluxion-dsp");
  (void)lookahead_samples;
  TORCH_CHECK(peak_env_opt.has_value(), "limiter_forward CUDA requires precomputed peak_env");
  const torch::Tensor state = state_opt.has_value() ? *state_opt : torch::Tensor();
  return torchfx::limiter_forward_cuda(
      x, *peak_env_opt, threshold_lin, attack_coeff, release_coeff, state);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> reverb_forward(
    const torch::Tensor& x,
    int fs,
    double feedback,
    double damp,
    double input_gain,
    double allpass_fb,
    double wet,
    double dry,
    const c10::optional<torch::Tensor>& scratch_opt,
    const c10::optional<torch::Tensor>& fstore_opt,
    const c10::optional<torch::Tensor>& idx_opt) {
  TORCH_CHECK(x.is_cuda(), "torchfx_ext.reverb_forward is CUDA-only; CPU uses fluxion-dsp");
  const torch::Tensor scratch = scratch_opt.has_value() ? *scratch_opt : torch::Tensor();
  const torch::Tensor fstore = fstore_opt.has_value() ? *fstore_opt : torch::Tensor();
  const torch::Tensor idx = idx_opt.has_value() ? *idx_opt : torch::Tensor();
  return torchfx::reverb_forward_cuda(
      x, fs, feedback, damp, input_gain, allpass_fb, wet, dry, scratch, fstore, idx);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "TorchFX CUDA extension (CPU kernels are provided by fluxion-dsp)";
  m.def("biquad_forward", &biquad_forward, "DF2T biquad filter forward (CUDA)");
  m.def("sos_forward", &sos_forward, "DF2T SOS cascade forward (CUDA)");
  m.def("delay_line_forward", &delay_line_forward, "Delay line forward (CUDA)");
  m.def("compressor_forward", &compressor_forward, "Compressor forward (CUDA)");
  m.def("expander_forward", &expander_forward, "Expander / noise gate forward (CUDA)");
  m.def("limiter_forward", &limiter_forward, "Look-ahead brick-wall limiter forward (CUDA)");
  m.def("reverb_forward", &reverb_forward, "Freeverb-style algorithmic reverb forward (CUDA)");
}
#endif
