#!/usr/bin/env python3
"""Standalone correctness, CUDA-Graph replay, and latency benchmark vs NCCL for vllm-nvlink-pair-comm.

Usage:
  # On a 4-GPU 2xNVLink-pair node (pairs (0,1) and (2,3) in CUDA_VISIBLE_DEVICES order):
  CUDA_VISIBLE_DEVICES=0,5,7,8 python3 verify_comm.py --mode tp4

  # On a 2-GPU NVLink pair:
  CUDA_VISIBLE_DEVICES=1,6 python3 verify_comm.py --mode tp2
"""
import argparse
import os
import sys
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))


def bench(fn, iters=100, warmup=15):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    dist.barrier()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        out = fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters, out


def worker_tp4(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=4)
    g = dist.new_group([0, 1, 2, 3], backend="gloo")
    from vllm_nvlink_pair_comm import TP4HierAllReduce

    comm = TP4HierAllReduce(g, rank, torch.device(f"cuda:{rank}"))
    if rank == 0:
        print(f"TP4-HIERAR v3 initialized | intra-pair NVLink P2P={comm.has_pair_p2p}", flush=True)
    assert comm.has_pair_p2p, "Expected NVLink P2P between ranks (0<->1) and (2<->3). Reorder CUDA_VISIBLE_DEVICES!"

    if rank == 0:
        print("\n--- TP4 AllReduce (NCCL vs TP4-HIERAR v3) ---", flush=True)
    for lbl, shape, iters in [
        ("36KB", (8, 2304), 120),
        ("72KB", (16, 2304), 120),
        ("144KB", (32, 2304), 120),
        ("18.8MB", (4096, 2304), 25),
        ("37.7MB", (8192, 2304), 15),
    ]:
        torch.manual_seed(100 + rank)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
        ref = x.float().clone()
        dist.all_reduce(ref)
        nccl_t = x.clone()
        us_nccl, _ = bench(lambda: dist.all_reduce(nccl_t), iters=iters)
        us_ours, out = bench(lambda: comm.all_reduce(x), iters=iters)
        err = (out.float() - ref).abs().max().item()
        gs = [torch.empty_like(out) for _ in range(4)]
        dist.all_gather(gs, out)
        exact = all(torch.equal(gs[0], t) for t in gs[1:])
        assert exact and err <= 0.05, f"TP4 AR {lbl} failed: exact={exact}, err={err}"
        if rank == 0:
            print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> TP4-HIERAR={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | 4-rank bit-exact=OK", flush=True)

    # CUDA Graph 5/5 replay verification
    gx = torch.randn((8, 2304), dtype=torch.bfloat16, device="cuda") * 0.25
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    for _ in range(5):
        gx.copy_(torch.randn_like(gx) * 0.25)
        gr = gx.float().clone()
        dist.all_reduce(gr)
        cg.replay()
        torch.cuda.synchronize()
        assert (go.float() - gr).abs().max().item() <= 0.05
    if rank == 0:
        print("  CUDA Graph 5/5 replays: PASS", flush=True)
        print("\n--- TP4 AllGather (NCCL vs TP4-HIERAR v3) ---", flush=True)

    for lbl, shape, dt in [
        ("100KB_bf16", (1, 50256), torch.bfloat16),
        ("1.61MB_fp32", (8, 50256), torch.float32),
        ("6.43MB_fp32", (32, 50256), torch.float32),
    ]:
        torch.manual_seed(300 + rank)
        x = torch.randn(shape, dtype=dt, device="cuda")
        rl = [torch.empty_like(x) for _ in range(4)]
        dist.all_gather(rl, x)
        ref = torch.stack(rl, dim=0)
        nccl_out = torch.empty((4 * shape[0], shape[1]), dtype=dt, device="cuda")
        us_nccl, _ = bench(lambda: dist.all_gather_into_tensor(nccl_out, x), iters=50)
        us_ours, out = bench(lambda: comm.all_gather(x), iters=50)
        assert torch.equal(out, ref), f"TP4 AG {lbl} mismatch!"
        if rank == 0:
            print(f"  [{lbl:11s}] NCCL={us_nccl:7.1f} us -> TP4-HIERAR={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | bit-exact=OK", flush=True)

    if rank == 0:
        print("\nTP4-HIERAR v3 VERIFICATION: ALL PASS!", flush=True)
    dist.destroy_process_group()


def worker_tp2(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2)
    g = dist.new_group([0, 1], backend="gloo")
    from vllm_nvlink_pair_comm import TP2NVLinkComm

    comm = TP2NVLinkComm(g, rank, torch.device(f"cuda:{rank}"))
    if rank == 0:
        print(f"TP2-NVLink4 v1 initialized | NVLink P2P={comm.has_p2p}", flush=True)
    assert comm.has_p2p, "Expected NVLink P2P between ranks 0 and 1!"

    if rank == 0:
        print("\n--- TP2 AllReduce (NCCL vs TP2-NVLink4 v1) ---", flush=True)
    for lbl, shape, iters in [
        ("36KB", (8, 2304), 150),
        ("144KB", (32, 2304), 150),
        ("18.8MB", (4096, 2304), 30),
        ("37.7MB", (8192, 2304), 20),
    ]:
        torch.manual_seed(10 + rank)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
        ref = x.float().clone()
        dist.all_reduce(ref)
        nccl_t = x.clone()
        us_nccl, _ = bench(lambda: dist.all_reduce(nccl_t), iters=iters)
        us_ours, out = bench(lambda: comm.all_reduce(x), iters=iters)
        err = (out.float() - ref).abs().max().item()
        gs = [torch.empty_like(out) for _ in range(2)]
        dist.all_gather(gs, out)
        assert torch.equal(gs[0], gs[1]) and err <= 0.05
        if rank == 0:
            print(f"  [{lbl:6s}] NCCL={us_nccl:7.1f} us -> TP2-NVLink={us_ours:6.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | 2-rank bit-exact=OK", flush=True)

    gx = torch.randn((8, 2304), dtype=torch.bfloat16, device="cuda") * 0.25
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    for _ in range(5):
        gx.copy_(torch.randn_like(gx) * 0.25)
        gr = gx.float().clone()
        dist.all_reduce(gr)
        cg.replay()
        torch.cuda.synchronize()
        assert (go.float() - gr).abs().max().item() <= 0.05
    if rank == 0:
        print("  CUDA Graph 5/5 replays: PASS", flush=True)
        print("\n--- TP2 AllGather (NCCL vs TP2-NVLink4 v1) ---", flush=True)

    for lbl, shape, dt in [
        ("200KB_bf16", (1, 100512), torch.bfloat16),
        ("3.22MB_fp32", (8, 100512), torch.float32),
    ]:
        torch.manual_seed(50 + rank)
        x = torch.randn(shape, dtype=dt, device="cuda")
        rl = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(rl, x)
        ref = torch.stack(rl, dim=0)
        nccl_out = torch.empty((2 * shape[0], shape[1]), dtype=dt, device="cuda")
        us_nccl, _ = bench(lambda: dist.all_gather_into_tensor(nccl_out, x), iters=80)
        us_ours, out = bench(lambda: comm.all_gather(x), iters=80)
        assert torch.equal(out, ref)
        if rank == 0:
            print(f"  [{lbl:11s}] NCCL={us_nccl:7.1f} us -> TP2-NVLink={us_ours:6.1f} us ({us_nccl/us_ours:4.2f}x) | bit-exact=OK", flush=True)

    if rank == 0:
        print("\nTP2-NVLINK v1 VERIFICATION: ALL PASS!", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tp4", "tp2"], required=True)
    ap.add_argument("--port", type=int, default=29690)
    args = ap.parse_args()
    if args.mode == "tp4":
        mp.spawn(worker_tp4, args=(args.port,), nprocs=4)
    else:
        mp.spawn(worker_tp2, args=(args.port,), nprocs=2)
