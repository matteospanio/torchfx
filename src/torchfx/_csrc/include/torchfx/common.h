#pragma once

#include <torch/torch.h>
#include <cstdint>

// MSVC spells the restrict qualifier `__restrict` (no trailing underscores);
// GCC, Clang, and AppleClang accept `__restrict__`.
#if defined(_MSC_VER)
#define TORCHFX_RESTRICT __restrict
#else
#define TORCHFX_RESTRICT __restrict__
#endif

// Minimum total samples (C * T) to justify dispatching to the ATen thread pool.
// Below this threshold (e.g. tiny realtime callbacks C=2, T=64..512), running
// serially on the caller thread avoids wakeup/synchronisation overhead.
namespace torchfx {

constexpr int64_t kCpuParallelMinWork = 16384;

// RAII guard enabling Flush-To-Zero (FTZ) and Denormals-Are-Zero (DAZ) on the
// calling CPU thread, restoring the previous floating-point control register on
// scope exit. Prevents 10-100x slowdowns when decaying IIR/reverb/dynamics tails
// hit IEEE-754 subnormals.
#if defined(__SSE__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#include <xmmintrin.h>
#if defined(__SSE3__) || defined(_M_X64)
#include <pmmintrin.h>
#endif

class ScopedFTZ {
 public:
  ScopedFTZ() : saved_(_mm_getcsr()) {
    unsigned int csr = saved_ | 0x8000u;  // FTZ (bit 15)
    csr |= 0x0040u;                       // DAZ (bit 6, SSE2/SSE3+)
    _mm_setcsr(csr);
  }
  ~ScopedFTZ() { _mm_setcsr(saved_); }
  ScopedFTZ(const ScopedFTZ&) = delete;
  ScopedFTZ& operator=(const ScopedFTZ&) = delete;

 private:
  unsigned int saved_;
};
#elif defined(__aarch64__) || defined(_M_ARM64)
class ScopedFTZ {
 public:
  ScopedFTZ() {
#if defined(__GNUC__) || defined(__clang__)
    uint64_t fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    saved_ = fpcr;
    fpcr |= (uint64_t{1} << 24);  // FZ bit
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
#endif
  }
  ~ScopedFTZ() {
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("msr fpcr, %0" : : "r"(saved_));
#endif
  }
  ScopedFTZ(const ScopedFTZ&) = delete;
  ScopedFTZ& operator=(const ScopedFTZ&) = delete;

 private:
  uint64_t saved_ = 0;
};
#else
class ScopedFTZ {
 public:
  ScopedFTZ() = default;
  ~ScopedFTZ() = default;
};
#endif

}  // namespace torchfx
