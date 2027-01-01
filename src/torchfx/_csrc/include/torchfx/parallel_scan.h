#pragma once

#include <torch/types.h>
#include <tuple>

namespace torchfx {

// Parallel prefix scan for second-order IIR (biquad) filtering in Direct Form II
// Transposed (DF2T).
//
// Recurrence:
//   y[n]  = b0*x[n] + s1[n-1]
//   s1[n] = (b1 - a1*b0)*x[n] - a1*s1[n-1] + s2[n-1]
//   s2[n] = (b2 - a2*b0)*x[n] - a2*s1[n-1]
//
// In reduced 3x3 matrix form s[n] = M[n] * s[n-1] with s = [s1, s2, 1]^T:
//   M[n] = [-a1, 1, c1*x[n]; -a2, 0, c2*x[n]; 0, 0, 1]
// where c1 = b1 - a1*b0, c2 = b2 - a2*b0. M[n] depends ONLY on x[n], requiring
// no cross-tile input lookback and only 2 state scalars per (section, channel).

// Fused all-K-sections sequential DF2T kernel (T <= threshold): 1 kernel launch
// for the entire cascade, updating `state` [K, C, 2] in place.
void fused_sos_sequential_into(
    const torch::Tensor& x,       // [C, T]
    const torch::Tensor& sos_dev, // [K, 5] normalized {b0, b1, b2, a1, a2} on device
    torch::Tensor& state,         // [K, C, 2] in/out
    torch::Tensor& y_out);        // [C, T]

// Single-pass decoupled-look-back DF2T scan for one section (T > threshold).
// Writes filtered output into `y_out` [C, T] and the final section state into
// `next_state_s` [C, 2] (distinct from `state_s` to avoid cross-block races).
void fused_sos_scan_df2t_into(
    const torch::Tensor& x,          // [C, T]
    double b0, double b1, double b2,
    double a1, double a2,
    const torch::Tensor& state_s,    // [C, 2] initial {s1, s2}
    torch::Tensor& y_out,            // [C, T]
    torch::Tensor& next_state_s,     // [C, 2] final {s1, s2}
    torch::Tensor& status,           // [C * num_blocks] int32 epoch-tagged
    torch::Tensor& aggregate,        // [C * num_blocks * 6]
    torch::Tensor& prefix,           // [C * num_blocks * 6]
    torch::Tensor& tile_counter,     // [C] int32 dispenser for this section
    int epoch);

// Legacy 3-phase Blelloch DF2T scan oracle (TORCHFX_FUSED_SCAN=0).
void oracle_sos_scan_df2t_into(
    const torch::Tensor& x,          // [C, T]
    double b0, double b1, double b2,
    double a1, double a2,
    const torch::Tensor& state_s,    // [C, 2]
    torch::Tensor& y_out,            // [C, T]
    torch::Tensor& next_state_s,     // [C, 2]
    torch::Tensor& block_agg);       // [C * num_blocks * 6]

}  // namespace torchfx
