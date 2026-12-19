# vllm-nvlink-pair-comm

**Pure user-space CUDA AllReduce & AllGather for NVLink-paired AND non-NVLink PCIe workstations (`TP2` / `TP4` / `TP8`, including multi-stage `TP x PP`) - up to `5.49×` faster than NCCL (with NVLink pairs) and up to `4.27×` faster than NCCL SHM (with ZERO NVLink) - with ZERO kernel-driver patches.**

Works with **any vLLM model** (Qwen, DeepSeek, Nemotron, Llama, Gemma, Mistral, GLM, Inkling, etc.) across two modes:
- **NVLink-Pair Mode (`TP4-HIERAR v3` & `TP2-NVLink4 v1`):** for `4× RTX 3090 / A6000 / A5000` wired as two NVLink pairs over PCIe, or `2×` NVLink-bridged GPUs.
- **Pure-PCIe Mode (`PCIe-CE v1`, ZERO NVLink / ZERO P2P required):** for bridgeless `2×`, `4×`, or `8×` **RTX 3090, RTX 4090, RTX 5090**, or any PCIe Linux workstation running stock proprietary NVIDIA drivers. Automatically engages as a fallback if NVLink P2P isn't present, or enable directly with `VLLM_PCIE_COMM=1`.

> **Full Interactive Benchmark Report:** [View end-to-end charts, 3.65 GB/s PCIe hardware discovery, and raw vLLM audit logs](https://theinfamousjrod.github.io/inkling2-sm86-lossless-tuning/)

---

## Why This Exists (The 3.65 GB/s Ampere PCIe Discovery)

On consumer/workstation platforms without full-mesh NVSwitch or PCIe P2P:
1. Stock NCCL falls back conservatively over PCIe/SHM, taking **`~36-62 µs`** for a 36 KB decode AllReduce and **`10.2-15.6 ms`** for a 37.7 MB prefill AllReduce.
2. Installing out-of-tree `open-gpu-kernel-modules` PCIe P2P patches breaks easily on newer Linux kernels (`6.12+` / `7.0+`) and conflicts with proprietary NVIDIA drivers or `gpu-unlock` setups.
3. Naive custom CUDA kernels that write to mapped host memory via SM zero-copy stores hit an Ampere GA102 hardware ceiling of **`3.65 GB/s` D2H** across *all* PTX store cache modes (`default`, `st.cs`, `st.wt`, write-combined), whereas Ampere's hardware **Copy Engines (`cudaMemcpyAsync`) run at `19.4 GB/s` D2H + `26.1 GB/s` H2D (`28.8 GB/s` full-duplex bidir per GPU!)**, over **5× faster**!

`vllm-nvlink-pair-comm` exploits these exact hardware physics in **100% pure user-space CUDA**:

```text
1) NVLink-Pair Mode (TP4-HIERAR v3 & TP2-NVLink4 v1):
┌───────────────────────────┐            ┌───────────────────────────┐
│   Pair A: GPU 0 ══NVLink══ GPU 1 │     │   Pair B: GPU 2 ══NVLink══ GPU 3 │
└──────────┬─────────────┬──┘            └──┬─────────────┬──────────┘
           │ PCIe Gen4   │ PCIe Gen4        │ PCIe Gen4   │ PCIe Gen4
           └──────┬──────┴──────────────────┴──────┬──────┘
                  ▼                                ▼
         [Pinned /dev/shm Host Memory - Separate Decode & CE Slots]

• Decode AR (≤ 262 KB, CUDA-Graph Safe) - Hier2Sm-PushReg:
  Stage 1: Direct NVLink push + LOCAL-VRAM flag poll (halves PCIe payload 36KB → 18KB!)
  Stage 2: Dual-link cross-pair /dev/shm exchange (GPU0↔GPU2, GPU1↔GPU3 in parallel!)
  Stage 3: Register-cached sum + direct NVLink push broadcast (4-rank bit-exact!)
• Prefill AR (> 262 KB .. 40 MB) - Hier4-CE:
  Intra-pair NVLink reduce-scatter → chunk-pipelined Full-Duplex Copy-Engine DMA → NVLink broadcast!
• Logits AllGather (262 KB .. 16 MB) - AllGather-CE:
  Full-duplex DMA D2H+H2D overlapped simultaneously with intra-pair NVLink push!
• TP2-NVLink4 v1:
  Single-shot direct NVLink peer push + LOCAL-VRAM flag poll for BOTH AllReduce & AllGather!
  PP-safe: discovers peer CUDA device IDs via all_gather_object and isolates per-stage JIT build dirs
  so TP=2 x PP=N (e.g. 6x RTX 3090 TP=2 x PP=3) runs with zero build-lock races.

2) Pure-PCIe Mode (PCIe-CE v1 - ZERO NVLink, ZERO P2P, TP2 / TP4 / TP8):
• Decode AR (≤ 192 KB TP2 / ≤ 262 KB TP4, CUDA-Graph Safe):
  Direct SM writes to double-buffered pinned /dev/shm + per-block PTX st.release.sys/ld.acquire.sys
  + full-speed PCIe H2D read & strict rank-ordered FP32 accumulation (bit-exact, 0 CPU proxy threads).
• Prefill AR (> threshold .. 40 MB) & Large AllGather (> 128 KB .. 16 MB):
  TP2: 1-stage chunk-pipelined full-duplex CE-DMA (hits ~95% of Gen4 x16 bidir line rate!).
  TP4/TP8: 2-stage rotated chunk-pipelined full-duplex CE-DMA Reduce-Scatter + AllGather
  (40% less PCIe & host-RAM traffic than all-to-all; strictly rank-ordered FP32 bit-exact).
```

> **Critical Implementation Detail:** All NVLink IPC buffers are carved from a **single raw `cudaMalloc`** (`alloc_ipc_raw`) at 4 KB-aligned offsets, completely avoiding PyTorch's caching-allocator `cudaIpcGetMemHandle` sub-allocation aliasing bug. Pure-PCIe mode uses zero IPC handles at all.

---

## Verified Benchmarks (RTX 3090 on ASUS WRX80E-SAGE, PCIe Gen4 x16, `iommu=pt`)

### 1. NVLink-Paired TP4 (`4× RTX 3090`, 2× NVLink4 pairs over PCIe)

| Collective & Payload | Stock NCCL | `TP4-HIERAR v3` | Speedup | Exactness & CG |
|---|---:|---:|---:|---|
| Decode AllReduce `36 KB` (`c1`) | `61.6 µs` | **`15.6-18.7 µs`** (`Hier2Sm-PushReg`) | **3.3-4.0×** | 4-rank bit-exact · 5/5 CG |
| Decode AllReduce `72 KB` (`c2`) | `61.9 µs` | **`20.2-21.7 µs`** (`Hier2Sm-PushReg`) | **2.9-3.1×** | 4-rank bit-exact · 5/5 CG |
| Decode AllReduce `144 KB` (`c4`) | `128.0 µs` | **`30.5-33.1 µs`** (`Hier2Sm-PushReg`) | **3.9-4.2×** | 4-rank bit-exact · 5/5 CG |
| Prefill AllReduce `18.8 MB` (`4K`) | `7,729 µs` | **`1,461 µs`** (`Hier4-CE` DMA) | **5.29×** | 4-rank bit-exact |
| Prefill AllReduce `37.7 MB` (`8K`) | `15,574 µs` | **`2,836 µs`** (`Hier4-CE` DMA) | **5.49×** | 4-rank bit-exact |
| AllGather `100 KB` bf16 (CUDA Graph) | `107.4 µs` | **`49.0 µs`** (`AG-SM-v3`) | **2.19×** | Bit-exact · CG safe |
| AllGather `1.61 MB` fp32 (`lm_head c1`) | `767.7 µs` | **`289.6 µs`** (`AllGather-CE` DMA) | **2.65×** | Bit-exact |
| AllGather `6.43 MB` fp32 (`lm_head c4`) | `3,151.5 µs` | **`1,092.7 µs`** (`AllGather-CE` DMA) | **2.88×** | Bit-exact |

### 2. NVLink-Paired TP2 (`2× RTX 3090`, 1× NVLink4 pair)

| Collective & Payload | Stock NCCL | `TP2-NVLink4 v1` | Speedup | Exactness & CG |
|---|---:|---:|---:|---|
| Decode AllReduce `36 KB` (`c1`) | `37.4 µs` | **`6.9 µs`** (`TP2-Push b=8`) | **5.44×** | 2-rank bit-exact · 5/5 CG |
| Decode AllReduce `144 KB` (`c4`) | `37.3 µs` | **`9.3 µs`** (`TP2-Push b=16`) | **4.02×** | 2-rank bit-exact · 5/5 CG |
| Prefill AllReduce `18.8 MB` (`4K`) | `510.9 µs` | **`442.2 µs`** (`TP2-Push b=64`) | **1.16×** | 2-rank bit-exact |
| Prefill AllReduce `37.7 MB` (`8K`) | `973.9 µs` | **`870.5 µs`** (`TP2-Push b=64`) | **1.12×** | 2-rank bit-exact |
| AllGather `200 KB` bf16 | `36.6 µs` | **`9.7 µs`** (`TP2-AG b=32`) | **3.77×** | Bit-exact · CG safe |
| AllGather `3.22 MB` fp32 | `114.1 µs` | **`83.7 µs`** (`TP2-AG b=64`) | **1.36×** | Bit-exact |

### 3. Pure-PCIe TP2 (`2× RTX 3090`, ZERO NVLink / ZERO P2P, vs. NCCL SHM)

| Collective & Payload | NCCL SHM (`P2P=0`) | `PCIe-CE v1` | Speedup | Exactness & CG |
|---|---:|---:|---:|---|
| Decode AllReduce `36 KB` (`c1`) | `35.9 µs` | **`18.9 µs`** (`SM b=4`) | **1.90×** | 2-rank bit-exact · 5/5 CG |
| Decode AllReduce `72 KB` (`c2`) | `39.0 µs` | **`30.7 µs`** (`SM b=4`) | **1.27×** | 2-rank bit-exact · 5/5 CG |
| Decode AllReduce `144 KB` (`c4`) | `69.9 µs` | **`53.1 µs`** (`SM b=4`) | **1.32×** | 2-rank bit-exact · 5/5 CG |
| Prefill AllReduce `512 KB` | `164.9 µs` | **`77.2 µs`** (`CE DMA`) | **2.14×** | 2-rank bit-exact |
| Prefill AllReduce `2.0 MB` | `575.7 µs` | **`215.8 µs`** (`CE DMA`) | **2.67×** | 2-rank bit-exact |
| Prefill AllReduce `18.8 MB` (`4K`) | `5,101.9 µs` | **`1,407.0 µs`** (`CE DMA`) | **3.63×** | 2-rank bit-exact |
| Prefill AllReduce `37.7 MB` (`8K`) | `10,164.5 µs` | **`2,714.0 µs`** (`CE DMA`) | **3.75×** | 2-rank bit-exact |
| AllGather `200 KB` bf16 | `81.9 µs` | **`37.6 µs`** (`AG-CE`) | **2.18×** | Bit-exact · CG safe |
| AllGather `3.22 MB` fp32 (`lm_head c1`) | `996.2 µs` | **`280.6 µs`** (`AG-CE`) | **3.55×** | Bit-exact |
| AllGather `12.9 MB` fp32 (`lm_head c4`) | `4,038.5 µs` | **`946.1 µs`** (`AG-CE`) | **4.27×** | Bit-exact |

### 4. Pure-PCIe TP4 (`4× RTX 3090`, ZERO NVLink / ZERO P2P, vs. NCCL SHM)

| Collective & Payload | NCCL SHM (`P2P=0`) | `PCIe-CE v1` | Speedup | Exactness & CG |
|---|---:|---:|---:|---|
| Decode AllReduce `36 KB` (`c1`) | `39.7 µs` | **`25.0 µs`** (`SM b=8`) | **1.59×** | 4-rank bit-exact · 5/5 CG |
| Decode AllReduce `72 KB` (`c2`) | `46.0 µs` | **`38.1 µs`** (`SM b=8`) | **1.21×** | 4-rank bit-exact · 5/5 CG |
| Decode AllReduce `144 KB` (`c4`) | `80.7 µs` | **`66.0 µs`** (`SM b=8`) | **1.22×** | 4-rank bit-exact · 5/5 CG |
| Prefill AllReduce `512 KB` | `241.9 µs` | **`156.5 µs`** (`RS+AG CE`) | **1.54×** | 4-rank bit-exact |
| Prefill AllReduce `2.0 MB` | `795.8 µs` | **`406.4 µs`** (`RS+AG CE`) | **1.96×** | 4-rank bit-exact |
| Prefill AllReduce `18.8 MB` (`4K`) | `7,688.9 µs` | **`2,737.9 µs`** (`RS+AG CE`) | **2.81×** | 4-rank bit-exact |
| Prefill AllReduce `37.7 MB` (`8K`) | `15,402.7 µs` | **`5,169.8 µs`** (`RS+AG CE`) | **2.98×** | 4-rank bit-exact |
| AllGather `100 KB` bf16 (CUDA Graph) | `112.5 µs` | **`53.5 µs`** (`AG-SM`) | **2.10×** | Bit-exact · CG safe |
| AllGather `1.61 MB` fp32 (`lm_head c1`) | `1,367.2 µs` | **`391.0 µs`** (`AG-CE`) | **3.50×** | Bit-exact |
| AllGather `6.43 MB` fp32 (`lm_head c4`) | `5,536.6 µs` | **`1,471.7 µs`** (`AG-CE`) | **3.76×** | Bit-exact |

*(Note on Pure-PCIe TP4+ scaling: large CE-DMA transfers saturate host DRAM bandwidth; 4-8 channel WRX80/EPYC/Xeon boards get the full ~3-4× speedup above, whereas dual-channel desktop boards will be capped by system RAM bandwidth on 4+ GPUs, though still faster than NCCL SHM and full speed on 2 GPUs.)*

### 5. Measured End-to-End vLLM Speedups (ZERO NVLink / ZERO P2P, `Inkling-2-Mini` on RTX 3090)

Full end-to-end `vllm serve` A/B benchmarks on `thinkingmachines/Inkling-2-Mini` (`100%` weight-lossless, full BF16 KV cache, physical NVLink bridges completely bypassed via `NCCL_P2P_DISABLE=1` and `--disable-custom-all-reduce`, verified `Using ['PYNCCL']` vs. `Using ['TP4_PCIE_CE', 'PYNCCL']` / `Using ['TP2_PCIE_CE', 'PYNCCL']`, combined with [`inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)):

| Workload (ZERO NVLink / ZERO P2P) | Vanilla NCCL SHM | `PCIe-CE v1` + Lossless SM86 | End-to-End Gain | *(Ref: NVLink4 Prod)* |
|---|---:|---:|---:|---:|
| **4× RTX 3090 (TP4, 1M Ctx, 300 W)** | | | | |
| 1k × 1 Decode / Stream (`ms/step`) | `231.9 tok/s` (`15.51 ms`) | **`290.5 tok/s`** (`12.31 ms`) | **+25.3%** (`-20.6%` step) | `327.9 tok/s` (`11.28 ms`) |
| 1k × 4 Aggregate Output | `354.4 tok/s` | **`451.8 tok/s`** | **+27.5%** | `527.6 tok/s` |
| 16K Cold Prefill (`TTFT`) | `4,116 tok/s` (`3.44 s`) | **`8,426 tok/s`** (`1.63 s`) | **2.05× (+104.7%)** | `10,903 tok/s` |
| 128K Cold Prefill (`TTFT`) | `3,671 tok/s` (`36.1 s`) | **`7,621 tok/s`** (`17.2 s`) | **2.08×** | `9,419 tok/s` |
| **1,008K (1M) Cold Prefill (`TTFT`)** | `1,884 tok/s` (`9m 12s`) | **`3,836 tok/s` (`4m 31s`)** | **2.04× (-4m 41s)** | `4,243 tok/s` (`4m 5s`) |
| Warm 66K 2-Stream Aggregate | `37.9 tok/s` | **`70.6 tok/s`** | **+86.3%** | `87.0 tok/s` |
| **2× RTX 3090 (TP2, 262K Ctx, 280 W)** | | | | |
| 1k × 1 Decode / Stream (`ms/step`) | `184.8 tok/s` (`18.06 ms`) | **`216.7 tok/s`** (`15.51 ms`) | **+17.3%** (`-14.1%` step) | `242.9 tok/s` (`13.84 ms`) |
| 1k × 2 Aggregate Output | `257.6 tok/s` | **`318.6 tok/s`** | **+23.7%** | `364.7 tok/s` |
| 16K Cold Prefill (`TTFT`) | `4,686 tok/s` (`3.02 s`) | **`8,336 tok/s`** (`1.68 s`) | **1.78× (+77.9%)** | `9,655 tok/s` |
| 240K Cold Prefill (`TTFT`) | `3,170 tok/s` (`77.7 s`) | **`5,341 tok/s`** (`46.5 s`) | **1.68× (-31.3 s)** | `5,808 tok/s` (`42.6 s`) |
| Warm 65K 2-Stream Aggregate | `40.3 tok/s` | **`62.6 tok/s`** | **+55.3%** | `71.9 tok/s` |

*(Quality gates 100% PASS on both zero-NVLink runs: `42/42` TP4 & `36/36` TP2 cold+warm recall up to 1M/240K, `14/14` goldens, `4/4` agentic checks. Inspect the raw HTML receipts: [TP4 Non-NVLink](https://theinfamousjrod.github.io/inkling2-sm86-lossless-tuning/tp4-non-nvlink-300w-bench-report.html) | [TP2 Non-NVLink](https://theinfamousjrod.github.io/inkling2-sm86-lossless-tuning/tp2-non-nvlink-280w-bench-report.html).)*

### 6. `TP4-HIERAR` vs. Native BAR1 PCIe P2P (`CustomAllReduce` & `PyNccl`) on `4x RTX 3090`

Even when full BAR1 PCIe P2P is unlocked across all GPUs via `32 GiB` OEM ReBAR VBIOSes and patched `595.112.07-p2p` open kernel modules (`nvidia-smi topo -p2p r/w` **`72/72 OK`**, `52.5 GB/s` uni / `96.8 GB/s` bi NVLink4 preserved inside pairs `(0<->5, 7<->8)`, `26.2 GB/s` uni / `39.6-46.6 GB/s` bi cross-root-complex BAR1-P2P, `27.50 GB/s` 4x / `27.33 GB/s` 6x PyTorch NCCL busbw), **`TP4-HIERAR` still outperforms forced native vLLM `CustomAllReduce` over BAR1-P2P** on a 2x-NVLink4-pair topology.

Matched A/B shootout on `4x RTX 3090` (`stock P0 9,751 MHz`, `330 W`, `NCCL_P2P_LEVEL=SYS`, `0` Xids, `out=1024`, Thinking ON):

| Model & Stack (`4x RTX 3090`, `1M` Context) | `TP4-HIERAR` (`R1 / C1 / C4`) | Forced Native `CustomAllReduce` (BAR1-P2P) | Pure `PyNccl` (`NCCL_P2P_LEVEL=SYS`) | `CustomAR` vs `TP4-HIERAR` Delta |
|---|---|---|---|---|
| `Qwen4-35B-A3B` NVFP4 (`Turbo v4`, `EP=4`, `incoai`) | **`382.7 / 381.2 / 1,037.2`** | `294.3 / 361.6 / 896.6` | - | **`-23.1% R1` / `-5.1% C1` / `-13.6% C4`** |
| `Qwen4-35B-A3B-FP8` Official (`dev840`, `EP=4`, `dari-ai`) | **`366.1 / 333.6 / 808.7`** | `302.0 / 305.5 / 782.6` | - | **`-17.5% R1` / `-8.4% C1` / `-3.2% C4`** |
| `Inkling-2-Mini-Prime v1.1` (`1M` BF16 KV, `incoai`) | **`298.3`** / `504.2` / **`1,077.2`** (`202.5 ms` C4 TTFT) | `287.7 / 508.8 / 991.7` (**`121.1 ms` C4 TTFT**) | `277.7 / 477.7 / 1,051.8` (`122.2 ms` C4 TTFT) | **`-3.6% R1` / `+0.9% C1` / `-7.9% C4`** |

**Why `TP4-HIERAR` and `NCCL_P2P_LEVEL=SYS` complement each other:**
- **Decode & `tp:0` AllReduce (`TP4-HIERAR` wins by `+3.6%` to `+23.1%` R1 and `+7.9%` to `+13.6%` C4):** Stock vLLM `CustomAllReduce` issues symmetric 4-way peer loads over PCIe BAR1 without exploiting the `96.8 GB/s` bidirectional NVLink4 pair bridges. `TP4-HIERAR` reduces inside each NVLink4 pair first, cutting cross-root-complex PCIe traffic in half.
- **Expert-Parallel (`EP=4`), Pipeline (`PP=3`), & Large Prefill (`NCCL_P2P_LEVEL=SYS` complements `TP4-HIERAR`):** Keep `NCCL_P2P_LEVEL=SYS` enabled on BAR1-P2P hosts alongside `--disable-custom-all-reduce` + `VLLM_TP4_HIERAR=1` so `ep:0` MoE all-to-all, `PP=3` stage transfers, and large NCCL collectives get full `26.2-46.6 GB/s` peer DMA (cutting multi-stream C4 prefill TTFT down to `121 ms` where pure NCCL/CustomAR handles prefill).

**Dec 15, 2026 Cross-Check (Symmetric Non-NVLink `2x RTX 5060 Ti` & `QEngine v2.4.0`):**
- **`2x RTX 5060 Ti 16 GB` (`PCIe Gen4 x8 PHB`, BAR1-P2P `14.05 GB/s` uni/bi, no NVLink):** On a symmetric 2-GPU non-NVLink pair sharing one root complex (`Inkling-2-Mini` Base `160K`, `RedHatAI` 3L `k=7`, `vLLM dev840`), leaving native `CustomAllReduce` enabled over BAR1-P2P beats `PyNCCL` (`NCCL_P2P_LEVEL=SYS`). Comparing the settled `iters=7` `CustomAR` run (`204.7 R1 / 217.2 C1`, `42.45% / 43.09%` accept) against `PyNCCL` (`178.0 R1 / 188.5 C1`, `iters=3`, `39.75% / 39.95%` accept) at matched acceptance yields **`+15.0% R1 / +15.2% C1`** at equal power (`192.4` vs `190.9 W`). (The `iters=3` `CustomAR` probe hit `252.8 R1` / `+42.0%` and `204.2 C1` / `+8.3%`, partly reflecting higher DFlash2 acceptance variance at `54.03%` vs `39.75%`.) Unlike a 4x NVLink-paired quad, there is no asymmetric fast pair for `CustomAllReduce` to ignore.
- **Independent confirmation in `QEngine v2.4.0` (`Qwen4-35B-A3B` `A-INT6`, RTX 3090):** On `2x 3090` direct NVLink4 (`48-52.5 GB/s` P2P), `QEngine` auto-selected P2P SM stores at **`5.89 ms/step`** (vs `7.13 ms/step` host-staged), hitting `507.5 R1 / 533.9 C1` (`1M` INT4 KV). On `4x 3090` (2x NVLink4 pairs + BAR1-P2P, full peer access `perf rank 0` intra-pair / `perf rank 1` cross-RC), `QEngine` lacks hierarchical NVLink4+PCIe collectives and auto-selected pinned host-memory collectives at **`9.68 ms/step`** (vs `11.14 ms/step` flat P2P), leaving `4x` `C1` (`501.4`) behind `2x` (`533.9`). Flat P2P does not replace hierarchical NVLink4+PCIe reduction on asymmetric 4x rigs.

**Dec 18, 2026 Cross-Check (Dense `hidden_size=6656`, `Muse-Glimmer-1.5-30B`):**
- **`4x RTX 3090` (`TP4-HIERAR` with CE-DMA disabled):** On dense 29.6B `Muse-Glimmer-1.5-30B` (`hidden_size=6656 >= 5120`), capping `VLLM_TP4_HIER_MAX_BYTES=65536` with `VLLM_TP4_HIER_CE=0 VLLM_TP4_AG_CE=0` beat `PyNCCL` on both `4x NVFP4` (`1M` + Vision: **`358.0 R1 / 282.5 C1`**) and `4x Full BF16` (`512K` + Vision: **`221.4 R1 / 136.3 C1`**).
- **`2x RTX 3090` NVLink4 & `2x RTX 5060 Ti 16 GB` BAR1-P2P (`PYNCCL` vs `CustomAllReduce`):** Unsetting `PYTORCH_CUDA_ALLOC_CONF` before launching `vLLM` prevents `custom_all_reduce.cuh:166` IPC failures and enables native `CustomAllReduce` cleanly, beating `PyNCCL` by **`+3.1%`** on `2x RTX 5060 Ti` (`PCIe Gen4 x8 PHB`, BAR1-P2P) and leading on `2x RTX 3090` NVLink4 (`345.4 R1 / 261.9 C1` NVFP4 `1M`, `259.7 / 186.1` FP8 `512K`).

---

## Hardware Requirements & Topology Rules

- **Tip for mixed-GPU hosts:** Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so `CUDA_VISIBLE_DEVICES` matches `nvidia-smi` numbering.
- **NVLink-Paired TP4 (`VLLM_TP4_HIERAR=1`):** Order `CUDA_VISIBLE_DEVICES` so ranks `(0, 1)` share an NVLink bridge and `(2, 3)` share an NVLink bridge (`NV4` in `nvidia-smi topo -m`). If pair P2P is absent, it automatically falls back to `PCIe-CE v1` (disable fallback with `VLLM_PCIE_FALLBACK=0`).
- **NVLink-Paired TP2 (`VLLM_TP2_NVLINK=1`):** Ranks `(0, 1)` within each TP group have NVLink or native P2P; automatically falls back to `PCIe-CE v1` if P2P is absent. Fully pipeline-parallel safe (`TP=2 x PP=N`, verified on `6x RTX 3090 TP=2 x PP=3` Qwen4-35B-A3B BF16): order `CUDA_VISIBLE_DEVICES` as `PairA_0,PairA_1,PairB_0,PairB_1,PairC_0,PairC_1`.
- **Non-NVLink Pure-PCIe (`VLLM_PCIE_COMM=1`):** Works on **any** `2`, `4`, or `8` GPUs over PCIe (RTX 3090 / 4090 / 5090 / A5000 / A6000 / L40S) with zero bridges and zero P2P drivers!
- **Host / Docker requirements:** `--ipc=host` and sufficient `/dev/shm` (`--shm-size 16g` recommended).
- **Optional Linux host boost:** Add `iommu=pt pcie_aspm=off` to GRUB kernel parameters to eliminate AMD-Vi/Intel-VTd IOTLB translation overhead on DMA transfers (+1.4% to +7.3% extra DMA speed).
- **CUDA Architectures:** Auto-detects compute capability via `torch.cuda.get_device_capability()` (compiles in ~20s once into `/root/.cache` and caches across restarts). Tested on SM86 (RTX 3090); works on SM80/SM86/SM89/SM90/SM120.

---

## Quickstart (3 Steps)

### 1. Verify your hardware & benchmark vs. NCCL
```bash
# NVLink-paired TP4 (order GPUs as PairA_0,PairA_1,PairB_0,PairB_1):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,7,8 python3 verify_comm.py --mode tp4

# NVLink-paired TP2:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,6 python3 verify_comm.py --mode tp2

# Non-NVLink Pure-PCIe TP2 or TP4 (RTX 3090 / 4090 / 5090, zero bridges):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 python3 verify_comm.py --mode tp2-pcie
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 python3 verify_comm.py --mode tp4-pcie
# (Add --force-no-p2p if testing pure-PCIe mode on a machine that physically has NVLink bridges installed)
```

### 2. Patch your vLLM install or overlay (reversible)
```bash
python3 patch_vllm_comm.py --vllm-dir /path/to/vllm

# To cleanly revert at any time:
python3 patch_vllm_comm.py --vllm-dir /path/to/vllm --revert
```

### 3. Enable via Environment Variables in `vllm serve`

**For non-NVLink Pure-PCIe rigs (`2×` / `4×` / `8×` RTX 3090, 4090, 5090):**
```bash
-e NCCL_IB_DISABLE=1 \
-e VLLM_PCIE_COMM=1
```

**For TP4 with 2× NVLink pairs over PCIe:**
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

> **Important note for wide hidden-size models (`hidden_size >= 5120`, e.g. `Qwen/Qwen3.8-27B`):** Set `VLLM_TP4_HIER_CE=0` and `VLLM_TP4_AG_CE=0` while keeping `VLLM_TP4_HIERAR=1`, `VLLM_TP4_HIER2SM=1`, and `VLLM_TP4_BLOCKS_H2SM=2`. On `H=5120`, concurrent decode batches (`c=4`) and prefills above `262 KB` hit a payload corruption bug in `Hier4-CE` / `AllGather-CE`; disabling CE-DMA keeps `Hier2Sm-PushReg` fast (`21.5 us/call`) and 100% lossless across concurrency and 228K+ context.

**For TP2 with 1× NVLink pair:**
```bash
-e VLLM_TP2_NVLINK=1
```

Confirm in startup logs:
- Pure-PCIe: `Using ['TP2_PCIE_CE', ...]` or `Using ['TP4_PCIE_CE', ...]`
- NVLink TP4: `Using ['TP4_HIERAR', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'`
- NVLink TP2: `Using ['TP2_NVLINK', 'CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'`

---

## Companion Toolkits & Mirrors
- **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/vllm-nvlink-pair-comm`](https://huggingface.co/datasets/ronburgundyswanson/vllm-nvlink-pair-comm) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
- **Qwen4-35B-A3B SM86 & SM120 tuning (`1x/2x/4x/6x RTX 3090` & `1x RTX 5090`):** [`TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning)
- **Muse-Glimmer-1.5-30B SM86 & SM120 tuning (`1x-6x RTX 3090` & `1x-2x RTX 5060 Ti 16 GB`):** [`TheInfamousJrod/muse-glimmer-1.5-30b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/muse-glimmer-1.5-30b-sm86-sm120-tuning)
- **Qwen3.8-27B on RTX 3090 / SM86 (4x BF16 & 2x FP8 up to 329.7 tok/s):** [`TheInfamousJrod/qwen38-27b-sm86-tuning`](https://github.com/TheInfamousJrod/qwen38-27b-sm86-tuning)
- **Inkling-2-Mini on RTX 3090 / SM86 (NVLink-agnostic):** [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)
- **DFlash2 vLLM fixes & benchmarks:** [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm)
- **End-to-end vLLM speed + quality benchmark suite (any GPU & model):** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)

## License
Apache 2.0 (matches vLLM).
