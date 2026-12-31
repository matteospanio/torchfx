#include <torch/extension.h>

#ifdef WITH_CUDA
#include "torchfx/biquad_kernel.h"
#include "torchfx/delay_kernel.h"
#include "torchfx/compressor_kernel.h"
#include "torchfx/expander_kernel.h"
#include "torchfx/limiter_kernel.h"
#include "torchfx/reverb_kernel.h"
#endif

// CPU implementation declarations
std::tuple<torch::Tensor, torch::Tensor> biquad_forward_cpu(
    const torch::Tensor& x,
    const torch::Tensor& b,
    double a1,
    double a2,
    const torch::Tensor& state);

std::tuple<torch::Tensor, torch::Tensor> sos_forward_cpu(
    const torch::Tensor& x,
    const torch::Tensor& sos,
    const torch::Tensor& state);

torch::Tensor delay_line_forward_cpu(
    const torch::Tensor& x,
    int delay_samples,
    double decay,
    double mix);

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
    const torch::Tensor& state);

std::tuple<torch::Tensor, torch::Tensor> expander_forward_cpu(
    const torch::Tensor& x,
    double threshold_db,
    double slope,
    double knee_db,
    double floor_db,
    double attack_coeff,
    double release_coeff,
    double rms_coeff,
    int detector,
    const torch::Tensor& state);

std::tuple<torch::Tensor, torch::Tensor> limiter_forward_cpu(
    const torch::Tensor& x,
    const torch::Tensor& peak_env,
    double threshold_lin,
    double attack_coeff,
    double release_coeff,
    const torch::Tensor& state,
    int64_t lookahead_samples);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> reverb_forward_cpu(
    const torch::Tensor& x,
    int fs,
    double feedback,
    double damp,
    double input_gain,
    double allpass_fb,
    double wet,
    double dry,
    const torch::Tensor& scratch,
    const torch::Tensor& fstore,
    const torch::Tensor& idx);

std::tuple<torch::Tensor, torch::Tensor> biquad_forward(
    const torch::Tensor& x,
    const torch::Tensor& b,
    double a1,
    double a2,
    const torch::Tensor& state,
    int threshold) {
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    auto b_cpu = b.is_cuda() ? b.detach().cpu() : b;
    const double b0 = b_cpu[0].item<double>();
    const double b1 = b_cpu[1].item<double>();
    const double b2 = b_cpu[2].item<double>();
    return torchfx::biquad_forward_cuda(x, b0, b1, b2, a1, a2, state, threshold);
  }
#else
  TORCH_CHECK(!x.is_cuda(), "CUDA extension not compiled; move tensors to CPU");
#endif
  (void)threshold;
  return biquad_forward_cpu(x, b, a1, a2, state);
}

std::tuple<torch::Tensor, torch::Tensor> sos_forward(
    const torch::Tensor& x,
    const torch::Tensor& sos,
    const torch::Tensor& sos_cpu,
    const torch::Tensor& state,
    int threshold) {
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    return torchfx::sos_forward_cuda(x, sos, sos_cpu, state, threshold);
  }
#else
  TORCH_CHECK(!x.is_cuda(), "CUDA extension not compiled; move tensors to CPU");
#endif
  (void)threshold;
  return sos_forward_cpu(x, sos, state);
}

torch::Tensor delay_line_forward(
    const torch::Tensor& x,
    int delay_samples,
    double decay,
    double mix) {
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    return torchfx::delay_line_forward_cuda(x, delay_samples, decay, mix);
  }
#else
  TORCH_CHECK(!x.is_cuda(), "CUDA extension not compiled; move tensors to CPU");
#endif
  return delay_line_forward_cpu(x, delay_samples, decay, mix);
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
  const torch::Tensor state = state_opt.has_value() ? *state_opt : torch::Tensor();
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    return torchfx::compressor_forward_cuda(x, threshold_db, inv_ratio, knee_db,
                                            makeup_db, attack_coeff, release_coeff,
                                            rms_coeff, detector, state);
  }
#else
  TORCH_CHECK(!x.is_cuda(), "CUDA extension not compiled; move tensors to CPU");
#endif
  return compressor_forward_cpu(x, threshold_db, inv_ratio, knee_db, makeup_db,
                                attack_coeff, release_coeff, rms_coeff, detector, state);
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
  const torch::Tensor state = state_opt.has_value() ? *state_opt : torch::Tensor();
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    return torchfx::expander_forward_cuda(x, threshold_db, slope, knee_db,
                                          floor_db, attack_coeff, release_coeff,
                                          rms_coeff, detector, state);
  }
#else
  TORCH_CHECK(!x.is_cuda(), "CUDA extension not compiled; move tensors to CPU");
#endif
  return expander_forward_cpu(x, threshold_db, slope, knee_db, floor_db,
                              attack_coeff, release_coeff, rms_coeff, detector, state);
}

std::tuple<torch::Tensor, torch::Tensor> limiter_forward(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& peak_env_opt,
    double threshold_lin,
    double attack_coeff,
    double release_coeff,
    const c10::optional<torch::Tensor>& state_opt,
    int64_t lookahead_samples) {
  const torch::Tensor peak_env = peak_env_opt.has_value() ? *peak_env_opt : torch::Tensor();
  const torch::Tensor state = state_opt.has_value() ? *state_opt : torch::Tensor();
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    TORCH_CHECK(peak_env.defined(), "limiter_forward (CUDA): peak_env tensor is required");
    return torchfx::limiter_forward_cuda(x, peak_env, threshold_lin, attack_coeff,
                                         release_coeff, state);
  }
#else
  TORCH_CHECK(!x.is_cuda(), "CUDA extension not compiled; move tensors to CPU");
#endif
  return limiter_forward_cpu(x, peak_env, threshold_lin, attack_coeff, release_coeff,
                             state, lookahead_samples);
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
  const torch::Tensor scratch = scratch_opt.has_value() ? *scratch_opt : torch::Tensor();
  const torch::Tensor fstore = fstore_opt.has_value() ? *fstore_opt : torch::Tensor();
  const torch::Tensor idx = idx_opt.has_value() ? *idx_opt : torch::Tensor();
#ifdef WITH_CUDA
  if (x.is_cuda()) {
    return torchfx::reverb_forward_cuda(x, fs, feedback, damp, input_gain, allpass_fb,
                                        wet, dry, scratch, fstore, idx);
  }
#else
  TORCH_CHECK(!x.is_cuda(), "CUDA extension not compiled; move tensors to CPU");
#endif
  return reverb_forward_cpu(x, fs, feedback, damp, input_gain, allpass_fb, wet, dry,
                            scratch, fstore, idx);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("biquad_forward", &biquad_forward,
        "DF2T biquad filter forward (CUDA/CPU); returns (y, new_state)",
        py::arg("x"), py::arg("b"), py::arg("a1"), py::arg("a2"),
        py::arg("state"), py::arg("threshold") = 2048);
  m.def("sos_forward", &sos_forward,
        "DF2T SOS cascade forward (CUDA/CPU); returns (y, new_state)",
        py::arg("x"), py::arg("sos"), py::arg("sos_cpu"),
        py::arg("state"), py::arg("threshold") = 2048);
  m.def("delay_line_forward", &delay_line_forward,
        "Delay line forward (CUDA/CPU)",
        py::arg("x"), py::arg("delay_samples"),
        py::arg("decay"), py::arg("mix"));
  m.def("compressor_forward", &compressor_forward,
        "Compressor forward (CUDA/CPU); returns (y, state)",
        py::arg("x"), py::arg("threshold"), py::arg("inv_ratio"), py::arg("knee"),
        py::arg("makeup_db"), py::arg("attack_coeff"), py::arg("release_coeff"),
        py::arg("rms_coeff"), py::arg("detector"), py::arg("state") = py::none());
  m.def("expander_forward", &expander_forward,
        "Expander / gate forward (CUDA/CPU); returns (y, state)",
        py::arg("x"), py::arg("threshold"), py::arg("slope"), py::arg("knee"),
        py::arg("floor_db"), py::arg("attack_coeff"), py::arg("release_coeff"),
        py::arg("rms_coeff"), py::arg("detector"), py::arg("state") = py::none());
  m.def("limiter_forward", &limiter_forward,
        "Look-ahead brick-wall limiter forward (CUDA/CPU); returns (y, state)",
        py::arg("x"), py::arg("peak_env"), py::arg("threshold_lin"),
        py::arg("attack_coeff"), py::arg("release_coeff"),
        py::arg("state") = py::none(), py::arg("lookahead_samples") = 0);
  m.def("reverb_forward", &reverb_forward,
        "Freeverb-style reverb forward (CUDA/CPU); returns (y, scratch, fstore, idx)",
        py::arg("x"), py::arg("fs"), py::arg("feedback"), py::arg("damp"),
        py::arg("input_gain"), py::arg("allpass_fb"), py::arg("wet"), py::arg("dry"),
        py::arg("scratch") = py::none(), py::arg("fstore") = py::none(),
        py::arg("idx") = py::none());
}
