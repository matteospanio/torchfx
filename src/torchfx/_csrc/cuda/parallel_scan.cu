#include <torch/torch.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "torchfx/parallel_scan.h"

// Direct Form II Transposed (DF2T) parallel prefix scan & fused sequential SOS
// kernels for CUDA.
//
// Recurrence:
//   y[n]  = b0*x[n] + s1[n-1]
//   s1[n] = c1*x[n] - a1*s1[n-1] + s2[n-1]   (c1 = b1 - a1*b0)
//   s2[n] = c2*x[n] - a2*s1[n-1]             (c2 = b2 - a2*b0)
//
// Reduced 3x3 matrix form: s[n] = M[n] * s[n-1], s = [s1, s2, 1]^T,
//   M[n] = [-a1, 1, c1*x[n]; -a2, 0, c2*x[n]; 0, 0, 1].
// M[n] depends ONLY on x[n] — zero cross-tile input reads, zero forcing kernel,
// half the state memory of DF1, and exact state carry for every T >= 1.

namespace torchfx {

template <typename scalar_t>
struct Mat3x3 {
  scalar_t m[6];
};

template <typename scalar_t>
__device__ __forceinline__ Mat3x3<scalar_t> mat_identity() {
  Mat3x3<scalar_t> I;
  I.m[0] = scalar_t(1); I.m[1] = scalar_t(0); I.m[2] = scalar_t(0);
  I.m[3] = scalar_t(0); I.m[4] = scalar_t(1); I.m[5] = scalar_t(0);
  return I;
}

template <typename scalar_t>
__device__ __forceinline__ Mat3x3<scalar_t> mat_mul(
    const Mat3x3<scalar_t>& A, const Mat3x3<scalar_t>& B) {
  Mat3x3<scalar_t> R;
  R.m[0] = A.m[0] * B.m[0] + A.m[1] * B.m[3];
  R.m[1] = A.m[0] * B.m[1] + A.m[1] * B.m[4];
  R.m[2] = A.m[0] * B.m[2] + A.m[1] * B.m[5] + A.m[2];

  R.m[3] = A.m[3] * B.m[0] + A.m[4] * B.m[3];
  R.m[4] = A.m[3] * B.m[1] + A.m[4] * B.m[4];
  R.m[5] = A.m[3] * B.m[2] + A.m[4] * B.m[5] + A.m[5];
  return R;
}

// L1-bypassing global load/store with `"memory"` clobber so nvcc cannot hoist
// payload reads above the decoupled look-back spin loop and cross-SM traffic
// stays coherent through L2 across section epochs.
__device__ __forceinline__ float load_cg(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ double load_cg(const double* p) {
  double v;
  asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_cg(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ void store_cg(double* p, double v) {
  asm volatile("st.global.cg.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory");
}

template <typename scalar_t>
__device__ __forceinline__ Mat3x3<scalar_t> load_mat_cg(const Mat3x3<scalar_t>* ptr) {
  Mat3x3<scalar_t> R;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    R.m[i] = load_cg(&ptr->m[i]);
  }
  return R;
}

template <typename scalar_t>
__device__ __forceinline__ void store_mat_cg(Mat3x3<scalar_t>* ptr, const Mat3x3<scalar_t>& M) {
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    store_cg(&ptr->m[i], M.m[i]);
  }
}

__device__ __forceinline__ int load_status_acquire(const int* p) {
  int v;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence();
#endif
  return v;
}

__device__ __forceinline__ void store_status_release(int* p, int v) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  __threadfence();
  atomicExch(p, v);
#endif
}

// ============================================================
// Blelloch work-efficient EXCLUSIVE prefix scan in shared memory.
// On exit: sdata[tid] = M[tid-1] * ... * M[0] (exclusive prefix, identity at 0).
// Returns: block_total = M[BLOCK_SIZE-1] * ... * M[0] (valid on all threads).
// ============================================================

constexpr int BLOCK_SIZE = 512;
constexpr int LOG2_BLOCK = 9;
constexpr int SEQ_THREADS_PER_BLOCK = 128;

template <typename scalar_t>
__device__ Mat3x3<scalar_t> blelloch_exclusive_scan(Mat3x3<scalar_t>* sdata, int tid) {
  // Up-sweep (reduce)
  for (int d = 0; d < LOG2_BLOCK; ++d) {
    const int stride = 2 << d;
    const int half = 1 << d;
    const int num_active = BLOCK_SIZE >> (d + 1);
    if (tid < num_active) {
      const int right = (tid + 1) * stride - 1;
      const int left = right - half;
      sdata[right] = mat_mul<scalar_t>(sdata[right], sdata[left]);
    }
    __syncthreads();
  }

  const Mat3x3<scalar_t> block_total = sdata[BLOCK_SIZE - 1];
  __syncthreads();

  if (tid == 0) {
    sdata[BLOCK_SIZE - 1] = mat_identity<scalar_t>();
  }
  __syncthreads();

  // Down-sweep -> exclusive scan
  for (int d = LOG2_BLOCK - 1; d >= 0; --d) {
    const int stride = 2 << d;
    const int half = 1 << d;
    const int num_active = BLOCK_SIZE >> (d + 1);
    if (tid < num_active) {
      const int right = (tid + 1) * stride - 1;
      const int left = right - half;
      const Mat3x3<scalar_t> temp = sdata[left];
      sdata[left] = sdata[right];
      sdata[right] = mat_mul<scalar_t>(temp, sdata[right]);
    }
    __syncthreads();
  }

  return block_total;
}

// ============================================================
// Fused all-K-sections sequential DF2T kernel (T <= threshold).
// One thread per channel processes all K sections in a single pass, keeping
// per-section DF2T state (s1, s2) in registers/local array and updating `state`
// in place with zero race. Collapses K sections into 1 CUDA launch.
// ============================================================

constexpr int kSeqRegMaxK = 16;

template <typename scalar_t>
__global__ void fused_sos_sequential_kernel(
    const scalar_t* __restrict__ x,       // [C, T]
    const scalar_t* __restrict__ sos_dev, // [K, 6] = {b0, b1, b2, a0, a1, a2}
    scalar_t* __restrict__ state,         // [K, C, 2] in/out
    scalar_t* __restrict__ y,             // [C, T]
    int64_t K,
    int64_t C,
    int64_t T) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;

  const scalar_t* x_c = x + c * T;
  scalar_t* y_c = y + c * T;

  if (K <= kSeqRegMaxK) {
    scalar_t b0[kSeqRegMaxK], b1[kSeqRegMaxK], b2[kSeqRegMaxK], a1[kSeqRegMaxK], a2[kSeqRegMaxK];
    scalar_t s1[kSeqRegMaxK], s2[kSeqRegMaxK];
    for (int64_t s = 0; s < K; ++s) {
      const scalar_t a0s = sos_dev[s * 6 + 3];
      const scalar_t inv = (a0s == scalar_t(1)) ? scalar_t(1) : (scalar_t(1) / a0s);
      b0[s] = sos_dev[s * 6 + 0] * inv;
      b1[s] = sos_dev[s * 6 + 1] * inv;
      b2[s] = sos_dev[s * 6 + 2] * inv;
      a1[s] = sos_dev[s * 6 + 4] * inv;
      a2[s] = sos_dev[s * 6 + 5] * inv;
      const int64_t st_idx = (s * C + c) * 2;
      s1[s] = state[st_idx + 0];
      s2[s] = state[st_idx + 1];
    }

    for (int64_t n = 0; n < T; ++n) {
      scalar_t v = x_c[n];
      for (int64_t s = 0; s < K; ++s) {
        const scalar_t out = b0[s] * v + s1[s];
        s1[s] = b1[s] * v - a1[s] * out + s2[s];
        s2[s] = b2[s] * v - a2[s] * out;
        v = out;
      }
      y_c[n] = v;
    }

    for (int64_t s = 0; s < K; ++s) {
      const int64_t st_idx = (s * C + c) * 2;
      state[st_idx + 0] = s1[s];
      state[st_idx + 1] = s2[s];
    }
  } else {
    // Fallback for very deep cascades (K > 16): run section by section in place.
    for (int64_t s = 0; s < K; ++s) {
      const scalar_t a0s = sos_dev[s * 6 + 3];
      const scalar_t inv = (a0s == scalar_t(1)) ? scalar_t(1) : (scalar_t(1) / a0s);
      const scalar_t b0s = sos_dev[s * 6 + 0] * inv;
      const scalar_t b1s = sos_dev[s * 6 + 1] * inv;
      const scalar_t b2s = sos_dev[s * 6 + 2] * inv;
      const scalar_t a1s = sos_dev[s * 6 + 4] * inv;
      const scalar_t a2s = sos_dev[s * 6 + 5] * inv;
      const int64_t st_idx = (s * C + c) * 2;
      scalar_t s1s = state[st_idx + 0];
      scalar_t s2s = state[st_idx + 1];
      const scalar_t* src = (s == 0) ? x_c : y_c;
      for (int64_t n = 0; n < T; ++n) {
        const scalar_t v = src[n];
        const scalar_t out = b0s * v + s1s;
        s1s = b1s * v - a1s * out + s2s;
        s2s = b2s * v - a2s * out;
        y_c[n] = out;
      }
      state[st_idx + 0] = s1s;
      state[st_idx + 1] = s2s;
    }
  }
}

// ============================================================
// Single-pass DF2T scan with decoupled look-back (L1-coherent via __ldcg).
// ============================================================

constexpr int ST_EMPTY = 0;
constexpr int ST_AGG = 1;
constexpr int ST_PREFIX = 2;

__device__ __forceinline__ int st_tag(int epoch, int state) { return (epoch << 2) | state; }

template <typename scalar_t>
__global__ void fused_scan_df2t_kernel(
    const scalar_t* __restrict__ x,          // [C, T]
    const scalar_t* __restrict__ state_in,   // [C, 2] = {s1, s2}
    scalar_t b0, scalar_t c1, scalar_t c2,
    scalar_t a1, scalar_t a2,
    scalar_t* __restrict__ y,                // [C, T]
    scalar_t* __restrict__ next_state,       // [C, 2] output final state
    int* status,                             // [C, num_blocks] epoch-tagged
    Mat3x3<scalar_t>* aggregate,             // [C, num_blocks]
    Mat3x3<scalar_t>* prefix,                // [C, num_blocks]
    int* tile_counter,                       // [C] dispenser for this section
    int epoch,
    int64_t T,
    int64_t num_blocks) {
  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int tid = threadIdx.x;

  __shared__ int s_tile;
  if (tid == 0) s_tile = atomicAdd(&tile_counter[channel], 1);
  __syncthreads();
  const int64_t kt = static_cast<int64_t>(s_tile);
  if (kt >= num_blocks) return;

  const int64_t n = kt * BLOCK_SIZE + tid;
  const int64_t base = channel * num_blocks;

  __shared__ Mat3x3<scalar_t> sdata[BLOCK_SIZE];

  scalar_t xn = scalar_t(0);
  Mat3x3<scalar_t> my_mat;
  if (n < T) {
    xn = x[channel * T + n];
    my_mat.m[0] = -a1; my_mat.m[1] = scalar_t(1); my_mat.m[2] = c1 * xn;
    my_mat.m[3] = -a2; my_mat.m[4] = scalar_t(0); my_mat.m[5] = c2 * xn;
  } else {
    my_mat = mat_identity<scalar_t>();
  }
  sdata[tid] = my_mat;
  __syncthreads();

  // Exclusive intra-tile scan: sdata[tid] = M[tid-1]*...*M[0], block_total = aggregate.
  const Mat3x3<scalar_t> block_total = blelloch_exclusive_scan<scalar_t>(sdata, tid);

  // Thread 0: decoupled look-back with PTX GPU-scope release-acquire + L2-coherent
  // payload stores/loads (prevents compiler hoisting and stale L1 lines).
  __shared__ Mat3x3<scalar_t> s_excl;
  if (tid == 0) {
    Mat3x3<scalar_t> excl = mat_identity<scalar_t>();
    if (kt > 0) {
      store_mat_cg(&aggregate[base + kt], block_total);
      store_status_release(&status[base + kt], st_tag(epoch, ST_AGG));
      for (int64_t j = kt - 1; j >= 0; --j) {
        int s;
        do {
          s = load_status_acquire(&status[base + j]);
        } while (!((s >> 2) == epoch && (s & 3) >= ST_AGG));
        if ((s & 3) == ST_PREFIX) {
          excl = mat_mul<scalar_t>(excl, load_mat_cg(&prefix[base + j]));
          break;
        }
        excl = mat_mul<scalar_t>(excl, load_mat_cg(&aggregate[base + j]));
      }
    }
    store_mat_cg(&prefix[base + kt], mat_mul<scalar_t>(block_total, excl));
    store_status_release(&status[base + kt], st_tag(epoch, ST_PREFIX));
    s_excl = excl;
  }
  __syncthreads();

  if (n < T) {
    const scalar_t s1_init = state_in[channel * 2 + 0];
    const scalar_t s2_init = state_in[channel * 2 + 1];
    const Mat3x3<scalar_t> E_total = mat_mul<scalar_t>(sdata[tid], s_excl);
    const scalar_t s1_prev = E_total.m[0] * s1_init + E_total.m[1] * s2_init + E_total.m[2];
    y[channel * T + n] = b0 * xn + s1_prev;

    if (n == T - 1) {
      const Mat3x3<scalar_t> P_last = mat_mul<scalar_t>(my_mat, E_total);
      next_state[channel * 2 + 0] = P_last.m[0] * s1_init + P_last.m[1] * s2_init + P_last.m[2];
      next_state[channel * 2 + 1] = P_last.m[3] * s1_init + P_last.m[4] * s2_init + P_last.m[5];
    }
  }
}

// ============================================================
// Legacy 3-phase Blelloch DF2T oracle (TORCHFX_FUSED_SCAN=0)
// Fixed: phase2 checks channel < C; phase3 never early-returns before __syncthreads().
// ============================================================

template <typename scalar_t>
__global__ void oracle_phase1_df2t(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    Mat3x3<scalar_t>* __restrict__ block_agg,
    const scalar_t* __restrict__ state_in,
    scalar_t* __restrict__ next_state,
    scalar_t b0, scalar_t c1, scalar_t c2,
    scalar_t a1, scalar_t a2,
    int64_t T,
    int64_t num_blocks) {
  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int64_t block_id = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t n = block_id * BLOCK_SIZE + tid;

  __shared__ Mat3x3<scalar_t> sdata[BLOCK_SIZE];

  scalar_t xn = scalar_t(0);
  Mat3x3<scalar_t> my_mat;
  if (n < T) {
    xn = x[channel * T + n];
    my_mat.m[0] = -a1; my_mat.m[1] = scalar_t(1); my_mat.m[2] = c1 * xn;
    my_mat.m[3] = -a2; my_mat.m[4] = scalar_t(0); my_mat.m[5] = c2 * xn;
  } else {
    my_mat = mat_identity<scalar_t>();
  }
  sdata[tid] = my_mat;
  __syncthreads();

  const Mat3x3<scalar_t> block_total = blelloch_exclusive_scan<scalar_t>(sdata, tid);

  if (tid == 0) {
    block_agg[channel * num_blocks + block_id] = block_total;
  }

  if (block_id == 0 && n < T) {
    const scalar_t s1_init = state_in[channel * 2 + 0];
    const scalar_t s2_init = state_in[channel * 2 + 1];
    const Mat3x3<scalar_t>& E = sdata[tid];
    const scalar_t s1_prev = E.m[0] * s1_init + E.m[1] * s2_init + E.m[2];
    y[channel * T + n] = b0 * xn + s1_prev;
    if (n == T - 1) {
      const Mat3x3<scalar_t> P_last = mat_mul<scalar_t>(my_mat, E);
      next_state[channel * 2 + 0] = P_last.m[0] * s1_init + P_last.m[1] * s2_init + P_last.m[2];
      next_state[channel * 2 + 1] = P_last.m[3] * s1_init + P_last.m[4] * s2_init + P_last.m[5];
    }
  }
}

template <typename scalar_t>
__global__ void oracle_phase2_df2t(
    Mat3x3<scalar_t>* __restrict__ block_agg,
    int64_t C,
    int64_t num_blocks) {
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= C) return;

  for (int64_t i = 1; i < num_blocks; ++i) {
    const int64_t idx = channel * num_blocks + i;
    const int64_t prev = idx - 1;
    block_agg[idx] = mat_mul<scalar_t>(block_agg[idx], block_agg[prev]);
  }
}

template <typename scalar_t>
__global__ void oracle_phase3_df2t(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const Mat3x3<scalar_t>* __restrict__ block_agg,
    const scalar_t* __restrict__ state_in,
    scalar_t* __restrict__ next_state,
    scalar_t b0, scalar_t c1, scalar_t c2,
    scalar_t a1, scalar_t a2,
    int64_t T,
    int64_t num_blocks) {
  const int64_t channel = static_cast<int64_t>(blockIdx.y);
  const int64_t block_id = static_cast<int64_t>(blockIdx.x);
  if (block_id == 0) return;  // Uniform across the whole block

  const int tid = threadIdx.x;
  const int64_t n = block_id * BLOCK_SIZE + tid;

  __shared__ Mat3x3<scalar_t> sdata[BLOCK_SIZE];

  // All 512 threads participate in __syncthreads() (fixes prior UB when T % 512 != 0).
  scalar_t xn = scalar_t(0);
  Mat3x3<scalar_t> my_mat;
  if (n < T) {
    xn = x[channel * T + n];
    my_mat.m[0] = -a1; my_mat.m[1] = scalar_t(1); my_mat.m[2] = c1 * xn;
    my_mat.m[3] = -a2; my_mat.m[4] = scalar_t(0); my_mat.m[5] = c2 * xn;
  } else {
    my_mat = mat_identity<scalar_t>();
  }
  sdata[tid] = my_mat;
  __syncthreads();

  blelloch_exclusive_scan<scalar_t>(sdata, tid);

  if (n < T) {
    const Mat3x3<scalar_t> inter_prefix = block_agg[channel * num_blocks + block_id - 1];
    const Mat3x3<scalar_t> E_total = mat_mul<scalar_t>(sdata[tid], inter_prefix);
    const scalar_t s1_init = state_in[channel * 2 + 0];
    const scalar_t s2_init = state_in[channel * 2 + 1];
    const scalar_t s1_prev = E_total.m[0] * s1_init + E_total.m[1] * s2_init + E_total.m[2];
    y[channel * T + n] = b0 * xn + s1_prev;

    if (n == T - 1) {
      const Mat3x3<scalar_t> P_last = mat_mul<scalar_t>(my_mat, E_total);
      next_state[channel * 2 + 0] = P_last.m[0] * s1_init + P_last.m[1] * s2_init + P_last.m[2];
      next_state[channel * 2 + 1] = P_last.m[3] * s1_init + P_last.m[4] * s2_init + P_last.m[5];
    }
  }
}

// ============================================================
// Public host launchers
// ============================================================

void fused_sos_sequential_into(
    const torch::Tensor& x,
    const torch::Tensor& sos_dev,
    torch::Tensor& state,
    torch::Tensor& y_out) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t K = sos_dev.size(0);
  const int64_t C = x.size(0);
  const int64_t T = x.size(1);
  if (C == 0 || T == 0 || K == 0) return;

  const int blocks = static_cast<int>((C + SEQ_THREADS_PER_BLOCK - 1) / SEQ_THREADS_PER_BLOCK);
  const auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "fused_sos_sequential", [&] {
    fused_sos_sequential_kernel<scalar_t><<<blocks, SEQ_THREADS_PER_BLOCK, 0, stream>>>(
        x.data_ptr<scalar_t>(),
        sos_dev.data_ptr<scalar_t>(),
        state.data_ptr<scalar_t>(),
        y_out.data_ptr<scalar_t>(),
        K, C, T);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_sos_scan_df2t_into(
    const torch::Tensor& x,
    double b0, double b1, double b2,
    double a1, double a2,
    const torch::Tensor& state_s,
    torch::Tensor& y_out,
    torch::Tensor& next_state_s,
    torch::Tensor& status,
    torch::Tensor& aggregate,
    torch::Tensor& prefix,
    torch::Tensor& tile_counter,
    int epoch) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t C = x.size(0);
  const int64_t T = x.size(1);
  if (C == 0 || T == 0) return;

  const int64_t num_blocks = (T + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const double c1 = b1 - a1 * b0;
  const double c2 = b2 - a2 * b0;
  dim3 grid(static_cast<unsigned int>(num_blocks), static_cast<unsigned int>(C));
  const auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "fused_scan_df2t", [&] {
    auto agg_ptr = reinterpret_cast<Mat3x3<scalar_t>*>(aggregate.data_ptr<scalar_t>());
    auto pre_ptr = reinterpret_cast<Mat3x3<scalar_t>*>(prefix.data_ptr<scalar_t>());
    fused_scan_df2t_kernel<scalar_t><<<grid, BLOCK_SIZE, 0, stream>>>(
        x.data_ptr<scalar_t>(),
        state_s.data_ptr<scalar_t>(),
        static_cast<scalar_t>(b0), static_cast<scalar_t>(c1), static_cast<scalar_t>(c2),
        static_cast<scalar_t>(a1), static_cast<scalar_t>(a2),
        y_out.data_ptr<scalar_t>(),
        next_state_s.data_ptr<scalar_t>(),
        status.data_ptr<int>(),
        agg_ptr,
        pre_ptr,
        tile_counter.data_ptr<int>(),
        epoch, T, num_blocks);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void oracle_sos_scan_df2t_into(
    const torch::Tensor& x,
    double b0, double b1, double b2,
    double a1, double a2,
    const torch::Tensor& state_s,
    torch::Tensor& y_out,
    torch::Tensor& next_state_s,
    torch::Tensor& block_agg) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t C = x.size(0);
  const int64_t T = x.size(1);
  if (C == 0 || T == 0) return;

  const int64_t num_blocks = (T + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const double c1 = b1 - a1 * b0;
  const double c2 = b2 - a2 * b0;
  const auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "oracle_scan_df2t", [&] {
    auto agg_ptr = reinterpret_cast<Mat3x3<scalar_t>*>(block_agg.data_ptr<scalar_t>());
    const scalar_t b0s = static_cast<scalar_t>(b0);
    const scalar_t c1s = static_cast<scalar_t>(c1);
    const scalar_t c2s = static_cast<scalar_t>(c2);
    const scalar_t a1s = static_cast<scalar_t>(a1);
    const scalar_t a2s = static_cast<scalar_t>(a2);

    dim3 grid(static_cast<unsigned int>(num_blocks), static_cast<unsigned int>(C));
    oracle_phase1_df2t<scalar_t><<<grid, BLOCK_SIZE, 0, stream>>>(
        x.data_ptr<scalar_t>(), y_out.data_ptr<scalar_t>(), agg_ptr,
        state_s.data_ptr<scalar_t>(), next_state_s.data_ptr<scalar_t>(),
        b0s, c1s, c2s, a1s, a2s, T, num_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (num_blocks > 1) {
      const int threads_p2 = static_cast<int>(std::min<int64_t>(C, 256));
      const int blocks_p2 = static_cast<int>((C + threads_p2 - 1) / threads_p2);
      oracle_phase2_df2t<scalar_t><<<blocks_p2, threads_p2, 0, stream>>>(agg_ptr, C, num_blocks);
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      oracle_phase3_df2t<scalar_t><<<grid, BLOCK_SIZE, 0, stream>>>(
          x.data_ptr<scalar_t>(), y_out.data_ptr<scalar_t>(), agg_ptr,
          state_s.data_ptr<scalar_t>(), next_state_s.data_ptr<scalar_t>(),
          b0s, c1s, c2s, a1s, a2s, T, num_blocks);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
}

}  // namespace torchfx
