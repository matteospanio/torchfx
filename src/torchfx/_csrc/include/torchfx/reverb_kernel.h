#pragma once

#include <torch/types.h>
#include <algorithm>
#include <cmath>
#include <tuple>

namespace torchfx {

// Freeverb-style algorithmic reverb: per channel, 8 parallel low-pass-feedback comb
// filters summed, then fed through 4 series all-pass diffusers, mixed wet/dry.
//
// Comb (i):  out = buf[idx]; store = out*(1-damp) + store*damp;
//            buf[idx] = in*input_gain + store*feedback;  acc += out
// Allpass(j): bo = buf[idx]; buf[idx] = acc + bo*allpass_fb;  acc = bo - acc
// y[n] = x[n]*dry + acc*wet

constexpr int kReverbNumCombs = 8;
constexpr int kReverbNumAllpass = 4;
constexpr int kReverbCombTuning[kReverbNumCombs] = {1116, 1188, 1277, 1356,
                                                    1422, 1491, 1557, 1617};
constexpr int kReverbAllpassTuning[kReverbNumAllpass] = {556, 441, 341, 225};
constexpr double kReverbTuningFs = 44100.0;

struct ReverbDims {
  int comb_len[kReverbNumCombs];
  int comb_off[kReverbNumCombs];
  int ap_len[kReverbNumAllpass];
  int ap_off[kReverbNumAllpass];
  int comb_total;
  int total;
};

// Shared comb/all-pass buffer layout using double arithmetic to avoid 32-bit int
// overflow at very high sample rates (e.g. DSD64 = 2.8224 MHz).
inline ReverbDims compute_reverb_dims(int fs) {
  ReverbDims dims{};
  dims.comb_total = 0;
  for (int i = 0; i < kReverbNumCombs; ++i) {
    const double scaled = static_cast<double>(kReverbCombTuning[i]) * static_cast<double>(fs) / kReverbTuningFs;
    const int len = std::max<int>(1, static_cast<int>(std::lround(scaled)));
    dims.comb_len[i] = len;
    dims.comb_off[i] = dims.comb_total;
    dims.comb_total += len;
  }
  int ap_total = 0;
  for (int j = 0; j < kReverbNumAllpass; ++j) {
    const double scaled = static_cast<double>(kReverbAllpassTuning[j]) * static_cast<double>(fs) / kReverbTuningFs;
    const int len = std::max<int>(1, static_cast<int>(std::lround(scaled)));
    dims.ap_len[j] = len;
    dims.ap_off[j] = ap_total;
    ap_total += len;
  }
  dims.total = dims.comb_total + ap_total;
  return dims;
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
    const torch::Tensor& scratch = torch::Tensor(),
    const torch::Tensor& fstore = torch::Tensor(),
    const torch::Tensor& idx = torch::Tensor());

}  // namespace torchfx
