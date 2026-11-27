# vllm-nvlink-pair-comm

**Pure user-space CUDA AllReduce & AllGather for NVLink-paired PCIe workstations (`TP4` on 2× NVLink pairs & `TP2` on 1× NVLink pair) — up to `5.44×` faster than NCCL with ZERO kernel-driver patches.**

Works with **any vLLM model** (Llama, Qwen, DeepSeek, Mistral, Gemma, Inkling, etc.) on multi-GPU workstations where GPUs are bridged in NVLink pairs (e.g., `4× RTX 3090`, `4× RTX A6000`, `4× RTX A5000` on WRX80 / TRX40 / EPYC / Xeon motherboards, or `2×` NVLink-bridged cards).

---

## Why This Exists (The 3.6 GB/s Ampere PCIe Discovery)

On consumer/workstation platforms with two NVLink pairs `(GPU 0 ↔ GPU 1)` and `(GPU 2 ↔ GPU 3)` communicating across PCIe without PCIe P2P (`P2P=False` cross-pair):
1. Stock NCCL treats the 4-GPU topology conservatively over PCIe/SHM, taking **`~62 µs`** for a 36 KB decode AllReduce and **`15.6 ms`** for a 37.7 MB prefill AllReduce.
2. Installing out-of-tree `open-gpu-kernel-modules` P2P patches breaks easily on new Linux kernels (`6.12+` / `7.0+`) and conflicts with proprietary NVIDIA drivers or `gpu-unlock` setups.
3. Even worse, naive custom CUDA kernels that write to mapped host memory via SM zero-copy stores hit an Ampere GA102 hardware ceiling of **`3.6 GB/s` D2H** across *all* PTX store cache modes (`default`, `st.cs`, `st.wt`, write-combined), whereas Ampere's hardware **Copy Engines (`cudaMemcpyAsync`) run at `19.4 GB/s` D2H + `26.1 GB/s` H2D (`28.8 GB/s` full-duplex bidir per GPU!)** — over **5× faster**!

`vllm-nvlink-pair-comm` exploits the exact hardware physics of NVLink-paired workstations in **100% pure user-space CUDA**:

```text
TP4-HIERAR v3 Architecture:
┌───────────────────────────┐            ┌───────────────────────────┐
│   Pair A: GPU 0 ══NVLink══ GPU 1 │     │   Pair B: GPU 2 ══NVLink══ GPU 3 │
└──────────┬─────────────┬──┘            └──┬─────────────┬──────────┘
           │ PCIe Gen4   │ PCIe Gen4        │ PCIe Gen4   │ PCIe Gen4
           └──────┬──────┴──────────────────┴──────┬──────┘
                  ▼                                ▼
         [Pinned /dev/shm Host Memory — Separate Decode & CE Slots]

• Decode AR (≤ 262 KB, CUDA-Graph Safe) — Hier2Sm-PushReg:
  Stage 1: Direct NVLink push + LOCAL-VRAM flag poll (halves PCIe payload 36KB → 18KB!)
  Stage 2: Dual-link cross-pair /dev/shm exchange (GPU0↔GPU2, GPU1↔GPU3 in parallel!)
  Stage 3: Register-cached sum + direct NVLink push broadcast (4-rank bit-exact!)

• Prefill AR (> 262 KB .. 40 MB) — Hier4-CE:
  Stage 1: Intra-pair NVLink reduce-scatter (each GPU owns half the tensor)
  Stage 2: Chunk-pipelined Full-Duplex Copy-Engine DMA (s_d2h + s_h2d @ 28.8 GB/s bidir!)
  Stage 3: Intra-pair NVLink all-gather broadcast (5.39× faster than NCCL!)

• Logits AllGather (262 KB .. 16 MB) — AllGather-CE:
  Full-duplex DMA D2H+H2D overlapped simultaneously with intra-pair NVLink push!

• TP2-NVLink4 v1 (2× NVLink-bridged GPUs):
  Single-shot direct NVLink peer push + LOCAL-VRAM flag poll for BOTH AllReduce & AllGather
  (zero remote polling traffic, 2-rank bit-exact, 100% CUDA-Graph safe!).
```

> **Critical Implementation Detail:** All IPC buffers are carved from a **single raw `cudaMalloc`** (`alloc_ipc_raw`) at 4 KB-aligned offsets. This completely avoids PyTorch's caching-allocator `cudaIpcGetMemHandle` sub-allocation aliasing bug.

---

## Verified Benchmarks (RTX 3090 NVLink4 on ASUS WRX80E-SAGE, PCIe Gen4, `iommu=pt`)

### TP4 (`4× RTX 3090`, 2× NVLink4 pairs over PCIe)

| Collective & Payload | Stock NCCL | `TP4-HIERAR v3` | Speedup | Exactness & CG |
|---|---:|---:|---:|---|
| Decode AllReduce `36 KB` (`c1`) | `61.6 µs` | **`15.6–18.7 µs`** (`Hier2Sm-PushReg`) | **3.3–4.0×** | 4-rank bit-exact · 5/5 CG |
| Decode AllReduce `72 KB` (`c2`) | `61.9 µs` | **`20.2–21.7 µs`** (`Hier2Sm-PushReg`) | **2.9–3.1×** | 4-rank bit-exact · 5/5 CG |
| Decode AllReduce `144 KB` (`c4`) | `128.0 µs` | **`30.5–33.1 µs`** (`Hier2Sm-PushReg`) | **3.9–4.2×** | 4-rank bit-exact · 5/5 CG |
| Prefill AllReduce `18.8 MB` (`4K`) | `7,729 µs` | **`1,461 µs`** (`Hier4-CE` DMA) | **5.29×** | 4-rank bit-exact |
| Prefill AllReduce `37.7 MB` (`8K`) | `15,574 µs` | **`2,836 µs`** (`Hier4-CE` DMA) | **5.49×** | 4-rank bit-exact |
| AllGather `100 KB` bf16 (CUDA Graph) | `107.4 µs` | **`49.0 µs`** (`AG-SM-v3`) | **2.19×** | Bit-exact · CG safe |
| AllGather `1.61 MB` fp32 (`lm_head c1`) | `767.7 µs` | **`289.6 µs`** (`AllGather-CE` DMA) | **2.65×** | Bit-exact |
| AllGather `6.43 MB` fp32 (`lm_head c4`) | `3,151.5 µs` | **`1,092.7 µs`** (`AllGather-CE` DMA) | **2.88×** | Bit-exact |

### TP2 (`2× RTX 3090`, 1× NVLink4 pair)

| Collective & Payload | Stock NCCL | `TP2-NVLink4 v1` | Speedup | Exactness & CG |
|---|---:|---:|---:|---|
| Decode AllReduce `36 KB` (`c1`) | `37.4 µs` | **`6.9 µs`** (`TP2-Push b=8`) | **5.44×** | 2-rank bit-exact · 5/5 CG |
| Decode AllReduce `144 KB` (`c4`) | `37.3 µs` | **`9.3 µs`** (`TP2-Push b=16`) | **4.02×** | 2-rank bit-exact · 5/5 CG |
| Prefill AllReduce `18.8 MB` (`4K`) | `510.9 µs` | **`442.2 µs`** (`TP2-Push b=64`) | **1.16×** | 2-rank bit-exact |
| Prefill AllReduce `37.7 MB` (`8K`) | `973.9 µs` | **`870.5 µs`** (`TP2-Push b=64`) | **1.12×** | 2-rank bit-exact |
| AllGather `200 KB` bf16 | `36.6 µs` | **`9.7 µs`** (`TP2-AG b=32`) | **3.77×** | Bit-exact · CG safe |
| AllGather `3.22 MB` fp32 | `114.1 µs` | **`83.7 µs`** (`TP2-AG b=64`) | **1.36×** | Bit-exact |

---

## Hardware Requirements & Topology Rules

- **TP4 Mode (`VLLM_TP4_HIERAR=1`):** Order your `CUDA_VISIBLE_DEVICES` / Docker `--gpus` so that **ranks `(0, 1)` share an NVLink bridge** and **ranks `(2, 3)` share an NVLink bridge**. Check with `nvidia-smi topo -m` (`NV4` between pair members).
- **TP2 Mode (`VLLM_TP2_NVLINK=1`):** Ranks `(0, 1)` must have P2P access (`NV4` / `NVLink` or `PIX`/`PHB` P2P).
- **Host / Docker requirements:** `--ipc=host` and sufficient `/dev/shm` (`--shm-size 16g` recommended).
- **Optional Linux host boost:** Add `iommu=pt pcie_aspm=off` to GRUB kernel parameters to eliminate AMD-Vi/Intel-VTd IOTLB translation overhead on DMA transfers (+1.4% to +7.3% extra DMA speed).
- **CUDA Architectures:** Auto-detects compute capability via `torch.cuda.get_device_capability()` (compiles in ~20s once into `/root/.cache` and caches across restarts). Tested on SM86 (Ampere RTX 3090); works on SM80/SM86/SM89/SM90.

---

## Quickstart (3 Steps)

### 1. Verify your hardware & benchmark vs. NCCL
```bash
# TP4 (order GPUs as PairA_0,PairA_1,PairB_0,PairB_1):
CUDA_VISIBLE_DEVICES=0,5,7,8 python3 verify_comm.py --mode tp4

# TP2 (single NVLink pair):
CUDA_VISIBLE_DEVICES=1,6 python3 verify_comm.py --mode tp2
```

### 2. Patch your vLLM install or overlay (~15 lines in `cuda_communicator.py`, reversible)
```bash
python3 patch_vllm_comm.py --vllm-dir /path/to/vllm

# To cleanly revert at any time:
python3 patch_vllm_comm.py --vllm-dir /path/to/vllm --revert
```

### 3. Enable via Environment Variables in `vllm serve`

**For TP4 (2× NVLink pairs over PCIe):**
```bash
-e NCCL_IB_DISABLE=1 \
-e VLLM_TP4_HIERAR=1 \
-e VLLM_TP4_HIER=1 \
-e VLLM_TP4_HIER2SM=1 \
-e VLLM_TP4_BLOCKS_H2SM=2 \
-e VLLM_TP4_HIER_CE=1 \
-e VLLM_TP4_CE_MIN_BYTES=262144 \
-e VLLM_TP4_BLOCKS_HIER=32 \
-e VLLM_TP4_AG_CE=1 \
-e VLLM_TP4_AG_CE_MIN_BYTES=262144 \
-e VLLM_TP4_BLOCKS_AG=8
```

**For TP2 (single NVLink pair):**
```bash
-e VLLM_TP2_NVLINK=1
```

Confirm in startup logs:
- TP4: `Using ['TP4_HIERAR', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'`
- TP2: `Using ['TP2_NVLINK', 'CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'`

---

## Companion Toolkit
- Running `thinkingmachines/Inkling-2-Mini` on RTX 3090 / SM86? See the companion lossless tuning repo: [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning).

## License
Apache 2.0 (matches vLLM).
