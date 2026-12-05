"""PCIe-CE v1: Pure user-space CUDA AllReduce & AllGather for NON-NVLink PCIe workstations (TP2 / TP4 / TP8).

Requires ZERO NVLink bridges, ZERO PCIe P2P, and ZERO out-of-tree kernel driver patches.
Works on any multi-GPU PCIe Linux rig (RTX 3090, 4090, 5090, A5000, A6000, L40S, etc.):
  1. Small AllReduce (<= ce_min_bytes, CUDA-Graph safe):
     - Direct SM writes to double-buffered pinned /dev/shm host RAM + per-block PTX
       st.release.sys / ld.acquire.sys sync + full-speed PCIe H2D read & strict rank-ordered
       FP32 accumulation (bit-exact across all ranks, 0 CPU proxy threads).
  2. Large AllReduce (> ce_min_bytes .. 40 MB, eager Copy-Engine DMA):
     - TP2: 1-stage chunk-pipelined full-duplex cudaMemcpyAsync (D2H + H2D overlapped on
       dedicated high/low priority non-blocking streams) + rank-ordered FP32 add.
     - TP4 / TP8: 2-stage chunk-pipelined full-duplex CE-DMA Reduce-Scatter + AllGather
       (40% less PCIe & host-RAM traffic than all-to-all; rotated peer schedule eliminates
       receiver contention; bit-exact across all ranks).
  3. Small AllGather (<= ag_ce_min_bytes, CUDA-Graph safe):
     - Direct SM write to /dev/shm overlapped with local VRAM copy + H2D peer read.
  4. Large AllGather (> ag_ce_min_bytes .. 16 MB, eager Copy-Engine DMA):
     - Chunk-pipelined full-duplex CE-DMA D2H + rotated H2D overlapped with local VRAM D2D copy.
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

constexpr int MAXW = 8;
constexpr int MAXB = 64;
constexpr int MAX_CHUNKS = 8;
constexpr int MAXF = 64;  // max per-rank flag slots in CE paths (up to 7 steps * 8 chunks = 56)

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

template <typename T>
struct VecAcc;

template <>
struct VecAcc<__nv_bfloat16> {
  float f[8];
  __device__ __forceinline__ void load(uint4 v) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __bfloat1622float2(p[i]);
      f[2 * i] = t.x;
      f[2 * i + 1] = t.y;
    }
  }
  __device__ __forceinline__ void add(uint4 v) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __bfloat1622float2(p[i]);
      f[2 * i] += t.x;
      f[2 * i + 1] += t.y;
    }
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = __float22bfloat162_rn(make_float2(f[2 * i], f[2 * i + 1]));
    }
    return r;
  }
};

template <>
struct VecAcc<__half> {
  float f[8];
  __device__ __forceinline__ void load(uint4 v) {
    const __half2* p = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __half22float2(p[i]);
      f[2 * i] = t.x;
      f[2 * i + 1] = t.y;
    }
  }
  __device__ __forceinline__ void add(uint4 v) {
    const __half2* p = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __half22float2(p[i]);
      f[2 * i] += t.x;
      f[2 * i + 1] += t.y;
    }
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r;
    __half2* p = reinterpret_cast<__half2*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = __float22half2_rn(make_float2(f[2 * i], f[2 * i + 1]));
    }
    return r;
  }
};

template <>
struct VecAcc<float> {
  float f[4];
  __device__ __forceinline__ void load(uint4 v) {
    const float* p = reinterpret_cast<const float*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = p[i];
  }
  __device__ __forceinline__ void add(uint4 v) {
    const float* p = reinterpret_cast<const float*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i] += p[i];
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r;
    float* p = reinterpret_cast<float*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = f[i];
    return r;
  }
};

// =========================================================================
// 1. Small Decode AllReduce (<= 262 KB, 100% CUDA-Graph Safe, Zero NVLink!)
// =========================================================================
template <typename T>
__global__ void pcie_ar_sm_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ host, int64_t cap, int rank, int world_size,
    unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);

  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);

  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = (int64_t)world_size * MAXB * 128;
  uint4* my_slot = reinterpret_cast<uint4*>(host + h_base + ((int64_t)rank * 2 + par) * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);

  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    my_slot[i] = d[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    for (int p = 0; p < world_size; ++p) {
      if (p != rank) {
        while (ld_acq_sys_u32(h_flags + (p * MAXB + b) * 32) - my > 0x7fffffffu) {}
      }
    }
  }
  __syncthreads();

  const uint4* slots[MAXW];
  #pragma unroll
  for (int p = 0; p < MAXW; ++p) {
    if (p < world_size) {
      slots[p] = reinterpret_cast<const uint4*>(host + h_base + ((int64_t)p * 2 + par) * cap);
    }
  }

  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    VecAcc<T> acc;
    uint4 v0 = (rank == 0) ? d[i] : ld_vol_v4(slots[0] + i);
    acc.load(v0);
    for (int p = 1; p < world_size; ++p) {
      uint4 vp = (p == rank) ? d[i] : ld_vol_v4(slots[p] + i);
      acc.add(vp);
    }
    o[i] = acc.pack();
  }
}

// =========================================================================
// 2. Small AllGather (CUDA-Graph Safe, Zero NVLink!)
// =========================================================================
template <typename T>
__global__ void pcie_ag_sm_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ host, int64_t cap, int rank, int world_size,
    unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);

  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);

  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = (int64_t)world_size * MAXB * 128;
  uint4* my_slot = reinterpret_cast<uint4*>(host + h_base + ((int64_t)rank * 2 + par) * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  uint4* o_self = o + (int64_t)rank * nvec;

  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i];
    my_slot[i] = v;
    o_self[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    for (int p = 0; p < world_size; ++p) {
      if (p != rank) {
        while (ld_acq_sys_u32(h_flags + (p * MAXB + b) * 32) - my > 0x7fffffffu) {}
      }
    }
  }
  __syncthreads();

  for (int step = 1; step < world_size; ++step) {
    int p = (rank + step) % world_size;
    const uint4* src_p = reinterpret_cast<const uint4*>(host + h_base + ((int64_t)p * 2 + par) * cap);
    uint4* dst_p = o + (int64_t)p * nvec;
    for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      dst_p[i] = ld_vol_v4(src_p + i);
    }
  }
}

// =========================================================================
// 3. Copy-Engine Sync & Reduction Helper Kernels
// =========================================================================
__global__ void pcie_ce_set_flag_kernel(unsigned* flag, unsigned val) {
  st_rel_sys_u32(flag, val);
}

__global__ void pcie_ce_wait_flag_kernel(const unsigned* flag, unsigned val) {
  while (ld_acq_sys_u32(flag) - val > 0x7fffffffu) {}
}

// Strict rank-ordered 2-way FP32 sum in VRAM (used by TP2 CE AllReduce)
template <typename T>
__global__ void pcie_add2_kernel(
    const T* __restrict__ inp, const uint4* __restrict__ rem,
    T* __restrict__ outp, int64_t nvec, int rank) {
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += stride) {
    VecAcc<T> acc;
    if (rank == 0) {
      acc.load(d[i]);
      acc.add(rem[i]);
    } else {
      acc.load(rem[i]);
      acc.add(d[i]);
    }
    o[i] = acc.pack();
  }
}

// Strict rank-ordered W-way FP32 shard reduction in VRAM (used by TP4/TP8 RS+AG CE AllReduce)
// rem_base holds (W - 1) contiguous peer shards of stride `peer_stride_vec` (uint4 count):
// slot idx for peer p != rank is (p < rank ? p : p - 1).
template <typename T>
__global__ void pcie_reduce_shard_kernel(
    const uint4* __restrict__ my_shard, const uint4* __restrict__ rem_base,
    uint4* __restrict__ out_shard, int64_t shard_nvec, int64_t peer_stride_vec,
    int rank, int world_size) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < shard_nvec; i += stride) {
    VecAcc<T> acc;
    uint4 v0 = (rank == 0) ? my_shard[i] : rem_base[0 * peer_stride_vec + i];
    acc.load(v0);
    for (int p = 1; p < world_size; ++p) {
      uint4 vp;
      if (p == rank) {
        vp = my_shard[i];
      } else {
        int slot = (p < rank) ? p : (p - 1);
        vp = rem_base[(int64_t)slot * peer_stride_vec + i];
      }
      acc.add(vp);
    }
    out_shard[i] = acc.pack();
  }
}

struct PCIeCEState {
  cudaStream_t s_d2h = nullptr, s_h2d = nullptr;
  cudaEvent_t ev_s1 = nullptr, ev_d2h = nullptr, ev_h2d = nullptr;
  int dev = -1;
};
static PCIeCEState g_pce;

void init_pce_state(int dev) {
  if (g_pce.dev == dev && g_pce.s_d2h != nullptr) return;
  c10::cuda::CUDAGuard guard(dev);
  int lo_p = 0, hi_p = 0;
  cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
  cudaStreamCreateWithPriority(&g_pce.s_d2h, cudaStreamNonBlocking, hi_p);
  cudaStreamCreateWithPriority(&g_pce.s_h2d, cudaStreamNonBlocking, lo_p);
  cudaEventCreateWithFlags(&g_pce.ev_s1, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_pce.ev_d2h, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_pce.ev_h2d, cudaEventDisableTiming);
  g_pce.dev = dev;
}

// =========================================================================
// 4. C++ Dispatch Wrappers
// =========================================================================
void run_pcie_ar_sm(torch::Tensor inp, torch::Tensor out, int64_t host_ptr,
                    int64_t cap, int64_t rank, int64_t world_size,
                    torch::Tensor seq, int64_t blocks) {
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    pcie_ar_sm_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    pcie_ar_sm_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else
    pcie_ar_sm_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
}

void run_pcie_ag_sm(torch::Tensor inp, torch::Tensor out, int64_t host_ptr,
                    int64_t cap, int64_t rank, int64_t world_size,
                    torch::Tensor seq, int64_t blocks) {
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    pcie_ag_sm_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    pcie_ag_sm_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else
    pcie_ag_sm_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
}

void run_pcie_ar_ce(torch::Tensor inp, torch::Tensor out, torch::Tensor rem_buf,
                    int64_t host_rs_ptr, int64_t host_ag_ptr,
                    int64_t cap_rs, int64_t cap_ag,
                    int64_t rank_i, int64_t world_size_i,
                    int64_t my_seq, int64_t num_chunks) {
  int dev = inp.device().index();
  init_pce_state(dev);
  c10::cuda::CUDAGuard guard(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();

  const int rank = (int)rank_i;
  const int W = (int)world_size_i;
  const unsigned my = (unsigned)my_seq;
  const int par = (int)(my & 1u);
  const int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  const int64_t nvec = nbytes >> 4;
  const char* src = (const char*)inp.data_ptr();
  char* dst = (char*)out.data_ptr();
  char* rem = (char*)rem_buf.data_ptr();

  char* h_rs = (char*)host_rs_ptr;
  unsigned* rs_flags = reinterpret_cast<unsigned*>(h_rs);
  const int64_t rs_base = (int64_t)W * MAXF * 128;

  // --- Fast 1-Stage Direct Full-Duplex CE-DMA for TP2 (W == 2) ---
  if (W == 2) {
    const int peer = rank ^ 1;
    char* h_mine = h_rs + rs_base + ((int64_t)rank * 2 + par) * cap_rs;
    char* h_peer = h_rs + rs_base + ((int64_t)peer * 2 + par) * cap_rs;

    cudaEventRecord(g_pce.ev_s1, ms);
    cudaStreamWaitEvent(g_pce.s_d2h, g_pce.ev_s1, 0);
    cudaStreamWaitEvent(g_pce.s_h2d, g_pce.ev_s1, 0);

    int P = max(1, min((int)num_chunks, MAX_CHUNKS));
    int64_t cbytes = ((nbytes / P) + 15) & ~15LL;
    for (int c = 0; c < P; ++c) {
      int64_t off = c * cbytes;
      int64_t len = (c == P - 1) ? (nbytes - off) : min(cbytes, nbytes - off);
      if (len <= 0) break;
      cudaMemcpyAsync(h_mine + off, src + off, len, cudaMemcpyDeviceToHost, g_pce.s_d2h);
      pcie_ce_set_flag_kernel<<<1, 1, 0, g_pce.s_d2h>>>(rs_flags + (rank * MAXF + c) * 32, my);
      pcie_ce_wait_flag_kernel<<<1, 1, 0, g_pce.s_h2d>>>(rs_flags + (peer * MAXF + c) * 32, my);
      cudaMemcpyAsync(rem + off, h_peer + off, len, cudaMemcpyHostToDevice, g_pce.s_h2d);
    }

    cudaEventRecord(g_pce.ev_d2h, g_pce.s_d2h);
    cudaEventRecord(g_pce.ev_h2d, g_pce.s_h2d);
    cudaStreamWaitEvent(ms, g_pce.ev_h2d, 0);
    cudaStreamWaitEvent(ms, g_pce.ev_d2h, 0);

    const uint4* rem_v4 = reinterpret_cast<const uint4*>(rem);
    if (inp.scalar_type() == torch::kBFloat16)
      pcie_add2_kernel<__nv_bfloat16><<<64, 256, 0, ms>>>(
          (const __nv_bfloat16*)src, rem_v4, (__nv_bfloat16*)dst, nvec, rank);
    else if (inp.scalar_type() == torch::kFloat16)
      pcie_add2_kernel<__half><<<64, 256, 0, ms>>>(
          (const __half*)src, rem_v4, (__half*)dst, nvec, rank);
    else
      pcie_add2_kernel<float><<<64, 256, 0, ms>>>(
          (const float*)src, rem_v4, (float*)dst, nvec, rank);
    return;
  }

  // --- General W >= 3 (TP4 / TP8): 2-Stage Chunk-Pipelined RS + AG Full-Duplex CE-DMA ---
  int64_t s_vec_off[MAXW], s_vec_len[MAXW];
  int64_t s_off[MAXW], s_len[MAXW];
  int64_t base_v = nvec / W, rem_v = nvec % W;
  int64_t cur_v = 0;
  for (int k = 0; k < W; ++k) {
    int64_t lv = base_v + (k < rem_v ? 1 : 0);
    s_vec_off[k] = cur_v;
    s_vec_len[k] = lv;
    s_off[k] = cur_v * 16;
    s_len[k] = lv * 16;
    cur_v += lv;
  }

  // Per-peer stride inside rem_buf (16-byte aligned)
  int64_t my_shard_vec = s_vec_len[rank];
  int64_t peer_stride_bytes = s_len[rank];

  // Stage 1: Reduce-Scatter (each rank sends its (W-1) non-owned shards in rotated order,
  // and simultaneously receives the (W-1) peer copies of its own shard `rank`).
  int C = max(1, min((int)num_chunks, MAXF / max(1, W - 1)));
  cudaEventRecord(g_pce.ev_s1, ms);
  cudaStreamWaitEvent(g_pce.s_d2h, g_pce.ev_s1, 0);
  cudaStreamWaitEvent(g_pce.s_h2d, g_pce.ev_s1, 0);

  char* h_rs_mine = h_rs + rs_base + ((int64_t)rank * 2 + par) * cap_rs;
  for (int step = 1; step < W; ++step) {
    int dst_peer = (rank + step) % W;       // shard owned by dst_peer that we push D2H
    int src_peer = (rank + W - step) % W;   // peer pushing our shard `rank` that we pull H2D
    int slot_idx = (src_peer < rank) ? src_peer : (src_peer - 1);

    int64_t d_base = s_off[dst_peer];
    int64_t d_tot  = s_len[dst_peer];
    int64_t d_cb   = ((d_tot / C) + 15) & ~15LL;

    int64_t r_base = s_off[rank];
    int64_t r_tot  = s_len[rank];
    int64_t r_cb   = ((r_tot / C) + 15) & ~15LL;
    char* h_rs_src = h_rs + rs_base + ((int64_t)src_peer * 2 + par) * cap_rs;
    char* rem_slot = rem + (int64_t)slot_idx * peer_stride_bytes;

    for (int c = 0; c < C; ++c) {
      int fidx = (step - 1) * C + c;
      int64_t doff = c * d_cb;
      int64_t dlen = (c == C - 1) ? (d_tot - doff) : min(d_cb, d_tot - doff);
      if (dlen > 0) {
        cudaMemcpyAsync(h_rs_mine + d_base + doff, src + d_base + doff, dlen,
                        cudaMemcpyDeviceToHost, g_pce.s_d2h);
      }
      pcie_ce_set_flag_kernel<<<1, 1, 0, g_pce.s_d2h>>>(rs_flags + (rank * MAXF + fidx) * 32, my);

      pcie_ce_wait_flag_kernel<<<1, 1, 0, g_pce.s_h2d>>>(rs_flags + (src_peer * MAXF + fidx) * 32, my);
      int64_t roff = c * r_cb;
      int64_t rlen = (c == C - 1) ? (r_tot - roff) : min(r_cb, r_tot - roff);
      if (rlen > 0) {
        cudaMemcpyAsync(rem_slot + roff, h_rs_src + r_base + roff, rlen,
                        cudaMemcpyHostToDevice, g_pce.s_h2d);
      }
    }
  }

  cudaEventRecord(g_pce.ev_d2h, g_pce.s_d2h);
  cudaEventRecord(g_pce.ev_h2d, g_pce.s_h2d);
  cudaStreamWaitEvent(ms, g_pce.ev_h2d, 0);
  cudaStreamWaitEvent(ms, g_pce.ev_d2h, 0);

  // Reduce owned shard in strict FP32 rank order 0..W-1 -> write directly to out[s_off[rank]]
  const uint4* my_shard_v4  = reinterpret_cast<const uint4*>(src + s_off[rank]);
  const uint4* rem_v4       = reinterpret_cast<const uint4*>(rem);
  uint4* out_shard_v4       = reinterpret_cast<uint4*>(dst + s_off[rank]);
  if (my_shard_vec > 0) {
    if (inp.scalar_type() == torch::kBFloat16)
      pcie_reduce_shard_kernel<__nv_bfloat16><<<64, 256, 0, ms>>>(
          my_shard_v4, rem_v4, out_shard_v4, my_shard_vec, my_shard_vec, rank, W);
    else if (inp.scalar_type() == torch::kFloat16)
      pcie_reduce_shard_kernel<__half><<<64, 256, 0, ms>>>(
          my_shard_v4, rem_v4, out_shard_v4, my_shard_vec, my_shard_vec, rank, W);
    else
      pcie_reduce_shard_kernel<float><<<64, 256, 0, ms>>>(
          my_shard_v4, rem_v4, out_shard_v4, my_shard_vec, my_shard_vec, rank, W);
  }

  // Stage 2: AllGather reduced shards (D2H our reduced shard + H2D peers' reduced shards into out)
  char* h_ag = (char*)host_ag_ptr;
  unsigned* ag_flags = reinterpret_cast<unsigned*>(h_ag);
  const int64_t ag_base = (int64_t)W * MAXF * 128;
  char* h_ag_mine = h_ag + ag_base + ((int64_t)rank * 2 + par) * cap_ag;

  int C2 = max(1, min((int)num_chunks, MAX_CHUNKS));
  cudaEventRecord(g_pce.ev_s1, ms);
  cudaStreamWaitEvent(g_pce.s_d2h, g_pce.ev_s1, 0);
  cudaStreamWaitEvent(g_pce.s_h2d, g_pce.ev_s1, 0);

  int64_t my_len = s_len[rank];
  int64_t my_cb  = ((my_len / C2) + 15) & ~15LL;
  for (int c = 0; c < C2; ++c) {
    int64_t off = c * my_cb;
    int64_t len = (c == C2 - 1) ? (my_len - off) : min(my_cb, my_len - off);
    if (len > 0) {
      cudaMemcpyAsync(h_ag_mine + off, dst + s_off[rank] + off, len,
                      cudaMemcpyDeviceToHost, g_pce.s_d2h);
    }
    pcie_ce_set_flag_kernel<<<1, 1, 0, g_pce.s_d2h>>>(ag_flags + (rank * MAXF + c) * 32, my);

    for (int step = 1; step < W; ++step) {
      int p = (rank + step) % W;
      pcie_ce_wait_flag_kernel<<<1, 1, 0, g_pce.s_h2d>>>(ag_flags + (p * MAXF + c) * 32, my);
      int64_t plen = s_len[p];
      int64_t pcb  = ((plen / C2) + 15) & ~15LL;
      int64_t poff = c * pcb;
      int64_t clen = (c == C2 - 1) ? (plen - poff) : min(pcb, plen - poff);
      if (clen > 0) {
        char* h_ag_p = h_ag + ag_base + ((int64_t)p * 2 + par) * cap_ag;
        cudaMemcpyAsync(dst + s_off[p] + poff, h_ag_p + poff, clen,
                        cudaMemcpyHostToDevice, g_pce.s_h2d);
      }
    }
  }

  cudaEventRecord(g_pce.ev_d2h, g_pce.s_d2h);
  cudaEventRecord(g_pce.ev_h2d, g_pce.s_h2d);
  cudaStreamWaitEvent(ms, g_pce.ev_h2d, 0);
  cudaStreamWaitEvent(ms, g_pce.ev_d2h, 0);
}

void run_pcie_ag_ce(torch::Tensor inp, torch::Tensor out, int64_t host_ptr,
                    int64_t cap, int64_t rank_i, int64_t world_size_i,
                    int64_t my_seq, int64_t num_chunks) {
  int dev = inp.device().index();
  init_pce_state(dev);
  c10::cuda::CUDAGuard guard(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();

  const int rank = (int)rank_i;
  const int W = (int)world_size_i;
  const unsigned my = (unsigned)my_seq;
  const int par = (int)(my & 1u);
  const int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  const char* src = (const char*)inp.data_ptr();
  char* dst = (char*)out.data_ptr();

  char* host = (char*)host_ptr;
  unsigned* flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = (int64_t)W * MAXF * 128;
  char* h_mine = host + h_base + ((int64_t)rank * 2 + par) * cap;

  cudaEventRecord(g_pce.ev_s1, ms);
  cudaStreamWaitEvent(g_pce.s_d2h, g_pce.ev_s1, 0);
  cudaStreamWaitEvent(g_pce.s_h2d, g_pce.ev_s1, 0);

  // Local VRAM copy runs concurrently on ms
  cudaMemcpyAsync(dst + (int64_t)rank * nbytes, src, nbytes, cudaMemcpyDeviceToDevice, ms);

  int P = max(1, min((int)num_chunks, MAX_CHUNKS));
  int64_t cbytes = ((nbytes / P) + 15) & ~15LL;
  for (int c = 0; c < P; ++c) {
    int64_t off = c * cbytes;
    int64_t len = (c == P - 1) ? (nbytes - off) : min(cbytes, nbytes - off);
    if (len <= 0) break;
    cudaMemcpyAsync(h_mine + off, src + off, len, cudaMemcpyDeviceToHost, g_pce.s_d2h);
    pcie_ce_set_flag_kernel<<<1, 1, 0, g_pce.s_d2h>>>(flags + (rank * MAXF + c) * 32, my);

    for (int step = 1; step < W; ++step) {
      int p = (rank + step) % W;
      pcie_ce_wait_flag_kernel<<<1, 1, 0, g_pce.s_h2d>>>(flags + (p * MAXF + c) * 32, my);
      char* h_p = host + h_base + ((int64_t)p * 2 + par) * cap;
      cudaMemcpyAsync(dst + (int64_t)p * nbytes + off, h_p + off, len,
                      cudaMemcpyHostToDevice, g_pce.s_h2d);
    }
  }

  cudaEventRecord(g_pce.ev_d2h, g_pce.s_d2h);
  cudaEventRecord(g_pce.ev_h2d, g_pce.s_h2d);
  cudaStreamWaitEvent(ms, g_pce.ev_h2d, 0);
  cudaStreamWaitEvent(ms, g_pce.ev_d2h, 0);
}
"""

CPP_SRC = r"""
#include <cstdint>
#include <torch/extension.h>
void run_pcie_ar_sm(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_pcie_ag_sm(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_pcie_ar_ce(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void run_pcie_ag_ce(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
"""

_MOD = None


def _ext(clear_lock: bool = False, tag: str = ""):
    global _MOD
    if _MOD is None:
        maj, min_ = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"
        bdir = os.environ.get("PCIECE_BUILD_DIR", "/root/.cache/pcie_ce_v1_build")
        if tag:
            bdir = f"{bdir}_{tag}"
        os.makedirs(bdir, exist_ok=True)
        if clear_lock:
            try:
                os.remove(os.path.join(bdir, "lock"))
            except OSError:
                pass
        _MOD = load_inline(
            name="pcie_ce_ext_v1",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "run_pcie_ar_sm",
                "run_pcie_ag_sm",
                "run_pcie_ar_ce",
                "run_pcie_ag_ce",
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )
    return _MOD


class PCIeCEComm:
    """Drop-in pure-PCIe (zero-NVLink, zero-P2P) AllReduce & AllGather for TP2 / TP4 / TP8."""

    def __init__(self, group, rank: int, world_size: int, device: torch.device,
                 max_small_bytes: int = 262144,
                 max_ar_bytes: int = 40 * 1024 * 1024,
                 max_ag_sm_bytes: int = 1024 * 1024,
                 max_ag_ce_bytes: int = 16 * 1024 * 1024):
        import torch.distributed as dist

        assert 2 <= world_size <= 8, f"PCIeCEComm supports world_size 2..8, got {world_size}"
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.max_small_bytes = max_small_bytes
        self.max_ar_bytes = max_ar_bytes
        self.max_ag_sm_bytes = max_ag_sm_bytes
        self.max_ag_ce_bytes = max_ag_ce_bytes

        default_ce_min = "262144" if world_size >= 4 else "196608"
        default_blocks_ar = "8" if world_size >= 4 else "4"
        self.ce_min_bytes = int(os.environ.get("VLLM_PCIE_CE_MIN_BYTES", default_ce_min))
        self.ag_ce_min_bytes = int(os.environ.get("VLLM_PCIE_AG_CE_MIN_BYTES", "131072"))
        self.enable_ar = os.environ.get("VLLM_PCIE_AR", "1") == "1"
        self.enable_ar_ce = os.environ.get("VLLM_PCIE_AR_CE", "1") == "1"
        self.enable_ag = os.environ.get("VLLM_PCIE_AG", "1") == "1"
        self.enable_ag_ce = os.environ.get("VLLM_PCIE_AG_CE", "1") == "1"
        self.blocks_ar_sm = int(os.environ.get("VLLM_PCIE_BLOCKS_AR_SM", default_blocks_ar))
        self.blocks_ag_sm = int(os.environ.get("VLLM_PCIE_BLOCKS_AG_SM", "8"))

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        devs = [None] * world_size
        dist.all_gather_object(devs, dev_idx, group=group)
        stage_tag = "g" + "_".join(str(d) for d in sorted(devs))

        if rank == 0:
            _ext(clear_lock=True, tag=stage_tag)
        dist.barrier(group=group)
        if rank != 0:
            _ext(clear_lock=False, tag=stage_tag)
        dist.barrier(group=group)

        tag = [f"pcie_ce_v1_{os.getpid()}_{rank}"]
        tags = [None] * world_size
        dist.all_gather_object(tags, tag[0], group=group)
        base_name = tags[0]

        def _setup_shm(suffix: str, flag_slots: int, cap_bytes: int):
            cap_aligned = (cap_bytes + 4095) // 4096 * 4096
            size = world_size * flag_slots * 128 + world_size * 2 * cap_aligned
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
            return mm, ptr, cap_aligned

        self._mm_ar_sm, self.ptr_ar_sm, self.cap_ar_sm = _setup_shm("ar_sm", 64, max_small_bytes)
        self._mm_ag_sm, self.ptr_ag_sm, self.cap_ag_sm = _setup_shm("ag_sm", 64, max_ag_sm_bytes)
        self._mm_ar_rs, self.ptr_ar_rs, self.cap_ar_rs = _setup_shm("ar_rs", 64, max_ar_bytes)
        max_shard = ((max_ar_bytes // world_size) + 4095) // 4096 * 4096
        if world_size > 2:
            self._mm_ar_ag, self.ptr_ar_ag, self.cap_ar_ag = _setup_shm("ar_ag", 64, max_shard)
            rem_bytes = (world_size - 1) * max_shard
        else:
            self._mm_ar_ag, self.ptr_ar_ag, self.cap_ar_ag = None, 0, 0
            rem_bytes = max_ar_bytes
        self._mm_ag_ce, self.ptr_ag_ce, self.cap_ag_ce = _setup_shm("ag_ce", 64, max_ag_ce_bytes)

        self.seq_ar_sm = torch.zeros(64, dtype=torch.int32, device=device)
        self.seq_ag_sm = torch.zeros(64, dtype=torch.int32, device=device)
        self._ce_ar_seq = 0
        self._ce_ag_seq = 0
        self._rem_buf = torch.empty(rem_bytes, dtype=torch.uint8, device=device)

    def eligible_ar(self, x: torch.Tensor) -> bool:
        if not self.enable_ar or not x.is_cuda or not x.is_contiguous():
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 != 0:
            return False
        if nbytes <= self.max_small_bytes:
            return True
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ar_ce and not capturing and nbytes <= self.max_ar_bytes:
            return True
        return False

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        out = torch.empty_like(x)

        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False

        if self.enable_ar_ce and not capturing and nbytes > self.ce_min_bytes:
            self._ce_ar_seq += 1
            if self.world_size == 2:
                chunks = 2 if nbytes <= 2 * 1024 * 1024 else (4 if nbytes <= 16 * 1024 * 1024 else 8)
            else:
                chunks = 1 if nbytes <= 1024 * 1024 else (2 if nbytes <= 12 * 1024 * 1024 else 4)
            ext.run_pcie_ar_ce(
                x, out, self._rem_buf,
                self.ptr_ar_rs, self.ptr_ar_ag,
                self.cap_ar_rs, self.cap_ar_ag,
                self.rank, self.world_size,
                self._ce_ar_seq, chunks,
            )
            return out

        ext.run_pcie_ar_sm(
            x, out, self.ptr_ar_sm, self.cap_ar_sm,
            self.rank, self.world_size, self.seq_ar_sm, self.blocks_ar_sm,
        )
        return out

    def eligible_ag(self, x: torch.Tensor) -> bool:
        if not self.enable_ag or not x.is_cuda or not x.is_contiguous():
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
        out = torch.empty((self.world_size,) + tuple(x.shape), dtype=x.dtype, device=x.device)

        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False

        if self.enable_ag_ce and not capturing and nbytes >= self.ag_ce_min_bytes:
            self._ce_ag_seq += 1
            chunks = 1 if nbytes <= 2 * 1024 * 1024 else (2 if nbytes <= 8 * 1024 * 1024 else 4)
            ext.run_pcie_ag_ce(
                x, out, self.ptr_ag_ce, self.cap_ag_ce,
                self.rank, self.world_size, self._ce_ag_seq, chunks,
            )
            return out

        ext.run_pcie_ag_sm(
            x, out, self.ptr_ag_sm, self.cap_ag_sm,
            self.rank, self.world_size, self.seq_ag_sm, self.blocks_ag_sm,
        )
        return out
