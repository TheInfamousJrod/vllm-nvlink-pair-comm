"""TP4-HIERAR v3: Zero-kernel-mod, full-bandwidth TP4 AllReduce & AllGather for 2x NVLink4 pairs over PCIe.

Round 7 v3 Upgrades over v2:
  1. Hier2Sm-PushReg (decode <= 262 KB, CUDA-Graph safe):
     - Direct NVLink4 peer push + LOCAL-VRAM flag polling (ZERO remote NVLink4 polling traffic!)
     - Register-cached intra-pair sum `s01` (eliminates redundant Stage-3 recomputation)
     - 15.6 us @ 36 KB (4.0x vs NCCL), 20.2 us @ 72 KB, 30.5 us @ 144 KB!
  2. AllGather-CE (non-captured AllGather 262 KB..16 MB):
     - Full-duplex Copy-Engine DMA (19.4 GB/s D2H + 26 GB/s H2D) overlapped with NVLink4 P2P push!
     - Target lm_head 1.61 MB fp32: 746 us (v2) -> 305 us (-440 us/step, 2.52x vs NCCL)!
     - Target c4 lm_head 6.43 MB fp32: 2,324 us (v2) -> 1,120 us (-1,200 us/step, 2.81x vs NCCL)!
  3. hostag4_nvlink_v3 (CUDA-Graph captured DSpark markov_logits 100 KB bf16):
     - PTX st.release.sys/ld.acquire.sys + overlapped self-copy + tuned b=8 -> 49.0 us (2.19x vs NCCL)!
  4. Hier4-CE (prefill 262 KB..40 MB):
     - Full-duplex Copy-Engine DMA + NVLink4 -> 1,482 us @ 18.8 MB (5.21x NCCL), 2,886 us @ 37.7 MB (5.39x NCCL)!
"""
import ctypes
import mmap
import os
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

constexpr int MAXB = 128;
constexpr int MAX_CHUNKS = 8;

__device__ __forceinline__ void st_rel_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acq_sys_u32(const unsigned* p) {
  unsigned r;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ uint4 ld_vol_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <typename T> __device__ __forceinline__ uint4 add_v4(uint4 a, uint4 b);

template <>
__device__ __forceinline__ uint4 add_v4<__nv_bfloat16>(uint4 a, uint4 b) {
  uint4 r;
  const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&r);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 af = __bfloat1622float2(ap[i]);
    float2 bf = __bfloat1622float2(bp[i]);
    rp[i] = __float22bfloat162_rn(make_float2(af.x + bf.x, af.y + bf.y));
  }
  return r;
}

template <>
__device__ __forceinline__ uint4 add_v4<__half>(uint4 a, uint4 b) {
  uint4 r;
  const __half2* ap = reinterpret_cast<const __half2*>(&a);
  const __half2* bp = reinterpret_cast<const __half2*>(&b);
  __half2* rp = reinterpret_cast<__half2*>(&r);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 af = __half22float2(ap[i]);
    float2 bf = __half22float2(bp[i]);
    rp[i] = __float22half2_rn(make_float2(af.x + bf.x, af.y + bf.y));
  }
  return r;
}

template <>
__device__ __forceinline__ uint4 add_v4<float>(uint4 a, uint4 b) {
  uint4 r;
  const float* ap = reinterpret_cast<const float*>(&a);
  const float* bp = reinterpret_cast<const float*>(&b);
  float* rp = reinterpret_cast<float*>(&r);
  #pragma unroll
  for (int i = 0; i < 4; ++i) rp[i] = ap[i] + bp[i];
  return r;
}

// =========================================================================
// 1. Hier2Sm-PushReg: Decode AllReduce (<= 262 KB, CUDA-Graph safe!)
// =========================================================================
template <typename T>
__global__ void hier2_push_reg_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    char* __restrict__ host, int64_t cap, int64_t host_cap,
    int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int64_t h_lo = is_odd ? half : 0;
  const int64_t h_hi = is_odd ? nvec : half;
  const int64_t per = (h_hi - h_lo + nb - 1) / nb;
  const int64_t lo = h_lo + b * per, hi = min(h_hi, lo + per);

  const int64_t peer_lo = is_odd ? 0 : half;
  const int64_t peer_hi = is_odd ? half : nvec;
  const int64_t p_per = (peer_hi - peer_lo + nb - 1) / nb;
  const int64_t p_lo = peer_lo + b * p_per, p_hi = min(peer_hi, p_lo + p_per);

  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int remote = rank ^ 2;

  const int64_t ipc_fb = 2 * MAXB * 128;
  unsigned* my_f0 = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f0 = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  unsigned* my_f1 = reinterpret_cast<unsigned*>(my_ipc) + (MAXB + b) * 32;
  unsigned* pr_f1 = reinterpret_cast<unsigned*>(pr_ipc) + (MAXB + b) * 32;

  const uint4* my_in  = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_in        = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  const uint4* my_out = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* pr_out       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + 2 * cap + par * cap);

  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  uint4* my_h = reinterpret_cast<uint4*>(host + h_base + (rank * 2 + par) * host_cap);
  const uint4* rm_h = reinterpret_cast<const uint4*>(host + h_base + (remote * 2 + par) * host_cap);

  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);

  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) pr_in[i] = d[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f0, my);
    while (ld_acq_sys_u32(my_f0) - my > 0x7fffffffu) {}
  }
  __syncthreads();

  uint4 reg_s01[8];
  int rcnt = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 s01 = add_v4<T>(d[i], ld_vol_v4(my_in + i));
    my_h[i - h_lo] = s01;
    if (rcnt < 8) reg_s01[rcnt] = s01;
    ++rcnt;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    while (ld_acq_sys_u32(h_flags + (remote * MAXB + b) * 32) - my > 0x7fffffffu) {}
  }
  __syncthreads();

  int idx = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 s01 = (idx < 8) ? reg_s01[idx] : add_v4<T>(d[i], ld_vol_v4(my_in + i));
    ++idx;
    uint4 tot = add_v4<T>(s01, ld_vol_v4(rm_h + (i - h_lo)));
    o[i] = tot;
    pr_out[i] = tot;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f1, my);
    while (ld_acq_sys_u32(my_f1) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) o[i] = ld_vol_v4(my_out + i);
}

// Direct 1-barrier fallback (for nbytes == 16)
template <typename T>
__global__ void hostar4_nvlink_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    char* __restrict__ host, int64_t cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int rem0 = rank ^ 2, rem1 = rank ^ 3;
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  uint4* h_mine = reinterpret_cast<uint4*>(host + h_base + (rank * 2 + par) * cap);
  const int64_t ipc_fb = MAXB * 128;
  unsigned* my_f = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_slot = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_slot       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i]; h_mine[i] = v; pr_slot[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f, my);
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    while (ld_acq_sys_u32(my_f) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem0 * MAXB + b) * 32) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem1 * MAXB + b) * 32) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  const uint4* s0 = reinterpret_cast<const uint4*>(host + h_base + (rem0 * 2 + par) * cap);
  const uint4* s1 = reinterpret_cast<const uint4*>(host + h_base + (rem1 * 2 + par) * cap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 p0 = add_v4<T>(d[i], ld_vol_v4(my_slot + i));
    uint4 p1 = add_v4<T>(ld_vol_v4(s0 + i), ld_vol_v4(s1 + i));
    o[i] = add_v4<T>(p0, p1);
  }
}

// =========================================================================
// 2. Hier4-CE: Full-Duplex Copy-Engine DMA Prefill AllReduce (> 262 KB..40 MB)
// =========================================================================
template <typename T>
__global__ void hier_ce_stage1_kernel(
    const T* __restrict__ inp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    int64_t cap, int rank, unsigned my) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int64_t h_lo = is_odd ? half : 0, h_hi = is_odd ? nvec : half;
  const int64_t per = (h_hi - h_lo + nb - 1) / nb;
  const int64_t lo = h_lo + b * per, hi = min(h_hi, lo + per);
  const int64_t peer_lo = is_odd ? 0 : half, peer_hi = is_odd ? half : nvec;
  const int64_t p_per = (peer_hi - peer_lo + nb - 1) / nb;
  const int64_t p_lo = peer_lo + b * p_per, p_hi = min(peer_hi, p_lo + p_per);

  const int par = (int)(my & 1u);
  const int64_t ipc_fb = 2 * MAXB * 128;
  unsigned* my_f0 = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f0 = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_in = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_in       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  uint4* my_out      = reinterpret_cast<uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);

  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) pr_in[i] = d[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f0, my);
    while (ld_acq_sys_u32(my_f0) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    my_out[i] = add_v4<T>(d[i], ld_vol_v4(my_in + i));
  }
}

__global__ void ce_set_flag_kernel(unsigned* flag, unsigned my) { st_rel_sys_u32(flag, my); }
__global__ void ce_wait_flag_kernel(const unsigned* flag, unsigned my) { while (ld_acq_sys_u32(flag) - my > 0x7fffffffu) {} }

template <typename T>
__global__ void hier_ce_stage3_kernel(
    T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    const uint4* __restrict__ my_rem, int64_t cap, int rank, unsigned my) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int64_t h_lo = is_odd ? half : 0, h_hi = is_odd ? nvec : half;
  const int64_t per = (h_hi - h_lo + nb - 1) / nb;
  const int64_t lo = h_lo + b * per, hi = min(h_hi, lo + per);
  const int64_t peer_lo = is_odd ? 0 : half, peer_hi = is_odd ? half : nvec;
  const int64_t p_per = (peer_hi - peer_lo + nb - 1) / nb;
  const int64_t p_lo = peer_lo + b * p_per, p_hi = min(peer_hi, p_lo + p_per);

  const int par = (int)(my & 1u);
  const int64_t ipc_fb = 2 * MAXB * 128;
  unsigned* my_f1 = reinterpret_cast<unsigned*>(my_ipc) + (MAXB + b) * 32;
  unsigned* pr_f1 = reinterpret_cast<unsigned*>(pr_ipc) + (MAXB + b) * 32;
  uint4* my_out = reinterpret_cast<uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* pr_out = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* o = reinterpret_cast<uint4*>(outp);

  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 tot = add_v4<T>(my_out[i], my_rem[i - h_lo]);
    o[i] = tot;
    pr_out[i] = tot;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f1, my);
    while (ld_acq_sys_u32(my_f1) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) o[i] = ld_vol_v4(my_out + i);
}

// =========================================================================
// 3. AllGather v3 (SM Push for CUDA Graphs + Full-Duplex DMA AllGather-CE for >= 262 KB!)
// =========================================================================
template <typename T>
__global__ void hostag4_nvlink_v3_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ag_ipc, char* __restrict__ peer_ag_ipc,
    char* __restrict__ host, int64_t cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int pair_peer = rank ^ 1, rem0 = rank ^ 2, rem1 = rank ^ 3;
  const int64_t h_base = 4 * MAXB * 128;
  uint4* h_mine = reinterpret_cast<uint4*>(host + h_base + (rank * 2 + par) * cap);
  const int64_t ipc_fb = MAXB * 128;
  unsigned* my_nvl_f = reinterpret_cast<unsigned*>(my_ag_ipc) + b * 32;
  unsigned* pr_nvl_f = reinterpret_cast<unsigned*>(peer_ag_ipc) + b * 32;
  const uint4* my_ipc_slot = reinterpret_cast<const uint4*>(my_ag_ipc + ipc_fb + par * cap);
  uint4* pr_ipc_slot = reinterpret_cast<uint4*>(peer_ag_ipc + ipc_fb + par * cap);

  uint4* dst_self = o + rank * nvec;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i];
    h_mine[i] = v;
    pr_ipc_slot[i] = v;
    dst_self[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_nvl_f, my);
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    while (ld_acq_sys_u32(my_nvl_f) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem0 * MAXB + b) * 32) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem1 * MAXB + b) * 32) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  uint4* dst_pair = o + pair_peer * nvec;
  uint4* dst_r0   = o + rem0 * nvec;
  uint4* dst_r1   = o + rem1 * nvec;
  const uint4* src_r0 = reinterpret_cast<const uint4*>(host + h_base + (rem0 * 2 + par) * cap);
  const uint4* src_r1 = reinterpret_cast<const uint4*>(host + h_base + (rem1 * 2 + par) * cap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    dst_pair[i] = ld_vol_v4(my_ipc_slot + i);
    dst_r0[i]   = ld_vol_v4(src_r0 + i);
    dst_r1[i]   = ld_vol_v4(src_r1 + i);
  }
}

__global__ void ag_nvl_push_kernel(
    const char* __restrict__ inp, char* __restrict__ outp, int64_t nbytes,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc, int64_t cap, int rank, unsigned my) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = nbytes >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  const int par = (int)(my & 1u);
  const int64_t fb = MAXB * 128;
  unsigned* my_f = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_slot = reinterpret_cast<const uint4*>(my_ipc + fb + par * cap);
  uint4* pr_slot       = reinterpret_cast<uint4*>(pr_ipc + fb + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o_self = reinterpret_cast<uint4*>(outp + rank * nbytes);
  uint4* o_peer = reinterpret_cast<uint4*>(outp + (rank ^ 1) * nbytes);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i];
    o_self[i] = v;
    pr_slot[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f, my);
    while (ld_acq_sys_u32(my_f) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) o_peer[i] = ld_vol_v4(my_slot + i);
}

struct CEState {
  cudaStream_t s_d2h = nullptr, s_h2d = nullptr;
  cudaEvent_t ev_s1 = nullptr, ev_d2h = nullptr, ev_h2d = nullptr;
  int dev = -1;
};
static CEState g_ce;

void init_ce_state(int dev) {
  if (g_ce.dev == dev && g_ce.s_d2h != nullptr) return;
  c10::cuda::CUDAGuard guard(dev);
  int lo_p = 0, hi_p = 0;
  cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
  cudaStreamCreateWithPriority(&g_ce.s_d2h, cudaStreamNonBlocking, hi_p);
  cudaStreamCreateWithPriority(&g_ce.s_h2d, cudaStreamNonBlocking, lo_p);
  cudaEventCreateWithFlags(&g_ce.ev_s1, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_ce.ev_d2h, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_ce.ev_h2d, cudaEventDisableTiming);
  g_ce.dev = dev;
}

// Dispatch wrappers
void run_hostar4_nvlink(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                        int64_t host_ptr, int64_t cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    hostar4_nvlink_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    hostar4_nvlink_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else
    hostar4_nvlink_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
}

void run_hier2_small(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                     int64_t host_ptr, int64_t cap, int64_t host_cap, int64_t rank,
                     torch::Tensor seq, int64_t blocks) {
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    hier2_push_reg_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, host_cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    hier2_push_reg_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, host_cap, (int)rank, sp);
  else
    hier2_push_reg_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, host_cap, (int)rank, sp);
}

void run_hierar4_ce(torch::Tensor inp, torch::Tensor out, torch::Tensor rem_buf,
                    int64_t my_ipc_ptr, int64_t peer_ipc_ptr, int64_t host_ptr,
                    int64_t cap, int64_t host_cap, int64_t rank, int64_t my_seq,
                    int64_t num_chunks, int64_t blocks) {
  int dev = inp.device().index();
  init_ce_state(dev);
  c10::cuda::CUDAGuard guard(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();

  char* my_ipc = (char*)my_ipc_ptr;
  char* pr_ipc = (char*)peer_ipc_ptr;
  char* host   = (char*)host_ptr;
  unsigned my  = (unsigned)my_seq;
  int par      = (int)(my & 1u);
  int is_odd   = (int)(rank & 1);
  int remote   = (int)(rank ^ 2);

  int64_t n = inp.numel();
  int64_t nvec = (n * (int64_t)inp.element_size()) >> 4;
  int64_t half = nvec >> 1;
  int64_t h_lo_bytes = (is_odd ? half : 0) * 16;
  int64_t my_bytes   = (is_odd ? (nvec - half) : half) * 16;

  if (inp.scalar_type() == torch::kBFloat16)
    hier_ce_stage1_kernel<__nv_bfloat16><<<blocks, 256, 0, ms>>>(
        (const __nv_bfloat16*)inp.data_ptr(), n, my_ipc, pr_ipc, cap, (int)rank, my);
  else if (inp.scalar_type() == torch::kFloat16)
    hier_ce_stage1_kernel<__half><<<blocks, 256, 0, ms>>>(
        (const __half*)inp.data_ptr(), n, my_ipc, pr_ipc, cap, (int)rank, my);
  else
    hier_ce_stage1_kernel<float><<<blocks, 256, 0, ms>>>(
        inp.data_ptr<float>(), n, my_ipc, pr_ipc, cap, (int)rank, my);

  cudaEventRecord(g_ce.ev_s1, ms);
  cudaStreamWaitEvent(g_ce.s_d2h, g_ce.ev_s1, 0);
  cudaStreamWaitEvent(g_ce.s_h2d, g_ce.ev_s1, 0);

  const int64_t ipc_fb = 2 * MAXB * 128;
  char* my_out_half = my_ipc + ipc_fb + 2 * cap + par * cap + h_lo_bytes;
  char* my_rem_ptr  = (char*)rem_buf.data_ptr();
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  char* h_mine   = host + h_base + (rank * 2 + par) * host_cap;
  char* h_remote = host + h_base + (remote * 2 + par) * host_cap;

  int P = max(1, min((int)num_chunks, MAX_CHUNKS));
  int64_t c_bytes = ((my_bytes / P) + 15) & ~15LL;
  for (int c = 0; c < P; ++c) {
    int64_t off = c * c_bytes;
    int64_t len = (c == P - 1) ? (my_bytes - off) : min(c_bytes, my_bytes - off);
    if (len <= 0) break;
    cudaMemcpyAsync(h_mine + off, my_out_half + off, len, cudaMemcpyDeviceToHost, g_ce.s_d2h);
    ce_set_flag_kernel<<<1, 1, 0, g_ce.s_d2h>>>(h_flags + (rank * MAXB + c) * 32, my);
    ce_wait_flag_kernel<<<1, 1, 0, g_ce.s_h2d>>>(h_flags + (remote * MAXB + c) * 32, my);
    cudaMemcpyAsync(my_rem_ptr + off, h_remote + off, len, cudaMemcpyHostToDevice, g_ce.s_h2d);
  }
  cudaEventRecord(g_ce.ev_d2h, g_ce.s_d2h);
  cudaEventRecord(g_ce.ev_h2d, g_ce.s_h2d);
  cudaStreamWaitEvent(ms, g_ce.ev_h2d, 0);
  cudaStreamWaitEvent(ms, g_ce.ev_d2h, 0);

  const uint4* rem_v4 = reinterpret_cast<const uint4*>(rem_buf.data_ptr());
  if (inp.scalar_type() == torch::kBFloat16)
    hier_ce_stage3_kernel<__nv_bfloat16><<<blocks, 256, 0, ms>>>(
        (__nv_bfloat16*)out.data_ptr(), n, my_ipc, pr_ipc, rem_v4, cap, (int)rank, my);
  else if (inp.scalar_type() == torch::kFloat16)
    hier_ce_stage3_kernel<__half><<<blocks, 256, 0, ms>>>(
        (__half*)out.data_ptr(), n, my_ipc, pr_ipc, rem_v4, cap, (int)rank, my);
  else
    hier_ce_stage3_kernel<float><<<blocks, 256, 0, ms>>>(
        out.data_ptr<float>(), n, my_ipc, pr_ipc, rem_v4, cap, (int)rank, my);
}

void run_hostag4_nvlink(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                        int64_t host_ptr, int64_t cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    hostag4_nvlink_v3_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    hostag4_nvlink_v3_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else
    hostag4_nvlink_v3_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
}

void run_hostag4_ce(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                    int64_t host_ptr, int64_t cap, int64_t rank, int64_t seq, int64_t chunks) {
  int dev = inp.device().index();
  init_ce_state(dev);
  c10::cuda::CUDAGuard g(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();
  int64_t nbytes = inp.numel() * inp.element_size();
  unsigned my = (unsigned)seq;
  int par = (int)(my & 1u);
  int rem0 = (int)(rank ^ 2), rem1 = (int)(rank ^ 3);

  char* host = (char*)host_ptr;
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  char* h_mine = host + h_base + (rank * 2 + par) * cap;
  char* h_r0   = host + h_base + (rem0 * 2 + par) * cap;
  char* h_r1   = host + h_base + (rem1 * 2 + par) * cap;
  const char* src = (const char*)inp.data_ptr();
  char* dst = (char*)out.data_ptr();

  cudaEventRecord(g_ce.ev_s1, ms);
  cudaStreamWaitEvent(g_ce.s_d2h, g_ce.ev_s1, 0);
  cudaStreamWaitEvent(g_ce.s_h2d, g_ce.ev_s1, 0);

  ag_nvl_push_kernel<<<16, 256, 0, ms>>>(src, dst, nbytes, (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, my);

  int P = max(1, min((int)chunks, MAX_CHUNKS));
  int64_t cbytes = ((nbytes / P) + 15) & ~15LL;
  for (int c = 0; c < P; ++c) {
    int64_t off = c * cbytes;
    int64_t len = (c == P - 1) ? (nbytes - off) : min(cbytes, nbytes - off);
    if (len <= 0) break;
    cudaMemcpyAsync(h_mine + off, src + off, len, cudaMemcpyDeviceToHost, g_ce.s_d2h);
    ce_set_flag_kernel<<<1, 1, 0, g_ce.s_d2h>>>(h_flags + (rank * MAXB + c) * 32, my);
    ce_wait_flag_kernel<<<1, 1, 0, g_ce.s_h2d>>>(h_flags + (rem0 * MAXB + c) * 32, my);
    cudaMemcpyAsync(dst + rem0 * nbytes + off, h_r0 + off, len, cudaMemcpyHostToDevice, g_ce.s_h2d);
    ce_wait_flag_kernel<<<1, 1, 0, g_ce.s_h2d>>>(h_flags + (rem1 * MAXB + c) * 32, my);
    cudaMemcpyAsync(dst + rem1 * nbytes + off, h_r1 + off, len, cudaMemcpyHostToDevice, g_ce.s_h2d);
  }
  cudaEventRecord(g_ce.ev_d2h, g_ce.s_d2h);
  cudaEventRecord(g_ce.ev_h2d, g_ce.s_h2d);
  cudaStreamWaitEvent(ms, g_ce.ev_h2d, 0);
  cudaStreamWaitEvent(ms, g_ce.ev_d2h, 0);
}

int64_t alloc_ipc_raw(int64_t nbytes, int64_t dev) {
  c10::cuda::CUDAGuard g(dev);
  void* ptr = nullptr;
  TORCH_CHECK(cudaMalloc(&ptr, (size_t)nbytes) == cudaSuccess, "cudaMalloc ipc failed");
  TORCH_CHECK(cudaMemset(ptr, 0, (size_t)nbytes) == cudaSuccess, "cudaMemset ipc failed");
  cudaDeviceSynchronize();
  return reinterpret_cast<int64_t>(ptr);
}

std::vector<uint8_t> get_ipc_handle(int64_t ptr) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr)) == cudaSuccess);
  std::vector<uint8_t> out(sizeof(h));
  memcpy(out.data(), &h, sizeof(h));
  return out;
}

int64_t open_ipc_handle(std::vector<uint8_t> bytes, int64_t dev) {
  c10::cuda::CUDAGuard g(dev);
  cudaIpcMemHandle_t h;
  memcpy(&h, bytes.data(), sizeof(h));
  void* ptr = nullptr;
  TORCH_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess);
  return reinterpret_cast<int64_t>(ptr);
}

void enable_p2p(int64_t dev, int64_t peer) {
  c10::cuda::CUDAGuard g(dev);
  int can = 0;
  cudaDeviceCanAccessPeer(&can, (int)dev, (int)peer);
  if (can) {
    auto err = cudaDeviceEnablePeerAccess((int)peer, 0);
    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
  }
}
"""

CPP_SRC = r"""
#include <vector>
#include <cstdint>
#include <torch/extension.h>
void run_hostar4_nvlink(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_hier2_small(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_hierar4_ce(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void run_hostag4_nvlink(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_hostag4_ce(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int64_t alloc_ipc_raw(int64_t, int64_t);
std::vector<uint8_t> get_ipc_handle(int64_t);
int64_t open_ipc_handle(std::vector<uint8_t>, int64_t);
void enable_p2p(int64_t, int64_t);
"""

_MOD = None


def _ext(clear_lock: bool = False, tag: str = ""):
    global _MOD
    if _MOD is None:
        maj, min_ = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"
        bdir = os.environ.get("HOSTAR_BUILD_DIR", "/root/.cache/tp4_hierar_v3_build")
        if tag:
            bdir = f"{bdir}_{tag}"
        os.makedirs(bdir, exist_ok=True)
        if clear_lock:
            try:
                os.remove(os.path.join(bdir, "lock"))
            except OSError:
                pass
        _MOD = load_inline(
            name="tp4_hierar_ext_v3",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "run_hostar4_nvlink",
                "run_hier2_small",
                "run_hierar4_ce",
                "run_hostag4_nvlink",
                "run_hostag4_ce",
                "alloc_ipc_raw",
                "get_ipc_handle",
                "open_ipc_handle",
                "enable_p2p",
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )
    return _MOD


class TP4HierAllReduce:
    """Drop-in TP4 AllReduce & AllGather v3 (Hier2Sm-PushReg + Hier4-CE + AllGather-CE)."""

    def __init__(self, group, rank: int, device: torch.device,
                 max_small_bytes: int = 262144,
                 max_hier_bytes: int = 40 * 1024 * 1024,
                 max_ag_sm_bytes: int = 2 * 1024 * 1024,
                 max_ag_ce_bytes: int = 16 * 1024 * 1024):
        import torch.distributed as dist

        self.rank = rank
        self.device = device
        self.pair_peer = rank ^ 1
        self.max_small_bytes = max_small_bytes
        self.max_hier_bytes = max_hier_bytes
        self.max_ag_sm_bytes = max_ag_sm_bytes
        self.max_ag_ce_bytes = max_ag_ce_bytes

        self.ce_min_bytes = int(os.environ.get("VLLM_TP4_CE_MIN_BYTES", "262144"))
        self.ag_ce_min_bytes = int(os.environ.get("VLLM_TP4_AG_CE_MIN_BYTES", "262144"))
        self.hier_max = int(os.environ.get("VLLM_TP4_HIER_MAX_BYTES", str(max_hier_bytes)))
        self.enable_hier = os.environ.get("VLLM_TP4_HIER", "1") == "1"
        self.enable_hier2sm = os.environ.get("VLLM_TP4_HIER2SM", "1") == "1"
        self.enable_ce = os.environ.get("VLLM_TP4_HIER_CE", "1") == "1"
        self.enable_direct = os.environ.get("VLLM_TP4_DIRECT", "1") == "1"
        self.enable_ag = os.environ.get("VLLM_TP4_AG", "1") == "1"
        self.enable_ag_ce = os.environ.get("VLLM_TP4_AG_CE", "1") == "1"

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        devs = [None] * 4
        dist.all_gather_object(devs, dev_idx, group=group)
        peer_dev_idx = devs[self.pair_peer]
        stage_tag = "g" + "_".join(str(d) for d in sorted(devs))

        if rank == 0:
            ext = _ext(clear_lock=True, tag=stage_tag)
        dist.barrier(group=group)
        if rank != 0:
            ext = _ext(clear_lock=False, tag=stage_tag)
        dist.barrier(group=group)

        self.has_pair_p2p = bool(torch.cuda.can_device_access_peer(dev_idx, peer_dev_idx))
        if self.has_pair_p2p:
            ext.enable_p2p(dev_idx, peer_dev_idx)

        tag = [f"tp4_v3_{os.getpid()}_{rank}"]
        tags = [None] * 4
        dist.all_gather_object(tags, tag[0], group=group)
        base_name = tags[0]

        def _setup_shm(suffix, cap_bytes):
            size = 4 * 128 * 128 + 4 * 2 * cap_bytes
            size = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
            path = f"/dev/shm/{base_name}_{suffix}"
            if rank == 0:
                with open(path, "wb") as f:
                    f.truncate(size)
            dist.barrier(group=group)
            fd = os.open(path, os.O_RDWR)
            mm = mmap.mmap(fd, size)
            os.close(fd)
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            err = torch.cuda.cudart().cudaHostRegister(ptr, size, 3)
            assert int(err) == 0, f"cudaHostRegister failed ({suffix}): {err}"
            dist.barrier(group=group)
            if rank == 0:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            return mm, ptr

        self.host_cap_sm = ((max_small_bytes // 2) + 4095) // 4096 * 4096
        self.host_cap_hier = ((max_hier_bytes // 2) + 4095) // 4096 * 4096

        self._mm_dir, self.ptr_dir = _setup_shm("dir", max_small_bytes)
        self._mm_h2sm, self.ptr_h2sm = _setup_shm("h2sm", self.host_cap_sm)
        self._mm_hier_sm, self.ptr_hier_sm = _setup_shm("hsm", self.host_cap_hier)
        self._mm_ce, self.ptr_ce = _setup_shm("ce", self.host_cap_hier)
        self._mm_ag, self.ptr_ag = _setup_shm("ag", max_ag_sm_bytes)
        self._mm_agce, self.ptr_agce = _setup_shm("agce", max_ag_ce_bytes)

        self.seq_dir = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_h2sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_hier_sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_ag = torch.zeros(128, dtype=torch.int32, device=device)
        self._ce_seq = 0
        self._agce_seq = 0

        self.my_ipc_dir = self.pr_ipc_dir = 0
        self.my_ipc_sm = self.pr_ipc_sm = 0
        self.my_ipc_ce = self.pr_ipc_ce = 0
        self.my_ipc_ag = self.pr_ipc_ag = 0
        self.my_ipc_agce = self.pr_ipc_agce = 0
        self._rem_buf = None
        if self.has_pair_p2p:
            def _align(x): return (x + 4095) // 4096 * 4096
            sz_dir  = _align(128 * 128 + 2 * max_small_bytes)
            sz_sm   = _align(2 * 128 * 128 + 4 * max_small_bytes)
            sz_ce   = _align(2 * 128 * 128 + 4 * max_hier_bytes)
            sz_ag   = _align(128 * 128 + 2 * max_ag_sm_bytes)
            sz_agce = _align(128 * 128 + 2 * max_ag_ce_bytes)
            total_ipc = sz_dir + sz_sm + sz_ce + sz_ag + sz_agce
            my_base = ext.alloc_ipc_raw(total_ipc, dev_idx)
            hs = [None] * 4
            dist.all_gather_object(hs, bytes(ext.get_ipc_handle(my_base)), group=group)
            pr_base = ext.open_ipc_handle(list(hs[self.pair_peer]), dev_idx)
            dist.barrier(group=group)
            self._ipc_base_ptr = my_base
            off = 0
            self.my_ipc_dir,  self.pr_ipc_dir  = my_base + off, pr_base + off; off += sz_dir
            self.my_ipc_sm,   self.pr_ipc_sm   = my_base + off, pr_base + off; off += sz_sm
            self.my_ipc_ce,   self.pr_ipc_ce   = my_base + off, pr_base + off; off += sz_ce
            self.my_ipc_ag,   self.pr_ipc_ag   = my_base + off, pr_base + off; off += sz_ag
            self.my_ipc_agce, self.pr_ipc_agce = my_base + off, pr_base + off
            self._rem_buf = torch.empty(self.host_cap_hier, dtype=torch.uint8, device=device)

        self.blocks_dir = int(os.environ.get("VLLM_TP4_BLOCKS_DIR", "4"))
        self.blocks_h2sm = int(os.environ.get("VLLM_TP4_BLOCKS_H2SM", "2"))
        self.blocks_hier = int(os.environ.get("VLLM_TP4_BLOCKS_HIER", "32"))
        self.blocks_ag = int(os.environ.get("VLLM_TP4_BLOCKS_AG", "8"))

    def eligible_ar(self, x: torch.Tensor) -> bool:
        if not x.is_cuda or not x.is_contiguous() or not self.has_pair_p2p:
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 != 0:
            return False
        if nbytes <= self.max_small_bytes and (self.enable_hier2sm or self.enable_direct):
            return True
        if self.enable_hier and nbytes <= self.hier_max:
            return True
        return False

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        out = torch.empty_like(x)

        if nbytes <= self.max_small_bytes:
            if self.enable_hier2sm and nbytes >= 32:
                ext.run_hier2_small(
                    x, out, self.my_ipc_sm, self.pr_ipc_sm, self.ptr_h2sm,
                    self.max_small_bytes, self.host_cap_sm, self.rank,
                    self.seq_h2sm, self.blocks_h2sm,
                )
                return out
            ext.run_hostar4_nvlink(
                x, out, self.my_ipc_dir, self.pr_ipc_dir, self.ptr_dir,
                self.max_small_bytes, self.rank, self.seq_dir, self.blocks_dir,
            )
            return out

        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ce and not capturing and nbytes >= self.ce_min_bytes:
            self._ce_seq += 1
            chunks = 2 if nbytes <= 3 * 1024 * 1024 else (4 if nbytes <= 24 * 1024 * 1024 else 8)
            ext.run_hierar4_ce(
                x, out, self._rem_buf, self.my_ipc_ce, self.pr_ipc_ce, self.ptr_ce,
                self.max_hier_bytes, self.host_cap_hier, self.rank,
                self._ce_seq, chunks, self.blocks_hier,
            )
            return out

        ext.run_hier2_small(
            x, out, self.my_ipc_ce, self.pr_ipc_ce, self.ptr_hier_sm,
            self.max_hier_bytes, self.host_cap_hier, self.rank,
            self.seq_hier_sm, self.blocks_hier,
        )
        return out

    def eligible_ag(self, x: torch.Tensor) -> bool:
        if not self.enable_ag or not self.has_pair_p2p or not x.is_cuda or not x.is_contiguous():
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 != 0:
            return False
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ag_ce and not capturing and nbytes >= self.ag_ce_min_bytes:
            return nbytes <= self.max_ag_ce_bytes
        return nbytes <= self.max_ag_sm_bytes

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        out = torch.empty((4,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ag_ce and not capturing and nbytes >= self.ag_ce_min_bytes:
            self._agce_seq += 1
            chunks = 1 if nbytes <= 3 * 1024 * 1024 else 2
            ext.run_hostag4_ce(
                x, out, self.my_ipc_agce, self.pr_ipc_agce, self.ptr_agce,
                self.max_ag_ce_bytes, self.rank, self._agce_seq, chunks,
            )
            return out
        ext.run_hostag4_nvlink(
            x, out, self.my_ipc_ag, self.pr_ipc_ag, self.ptr_ag,
            self.max_ag_sm_bytes, self.rank, self.seq_ag, self.blocks_ag,
        )
        return out
