#!/usr/bin/env python3
"""Clean, reversible hook installer for vllm-nvlink-pair-comm into any vLLM installation or overlay.

Usage:
  python3 patch_vllm_comm.py --vllm-dir /path/to/vllm
  python3 patch_vllm_comm.py --vllm-dir /path/to/vllm --revert
"""
import argparse
import py_compile
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE / "vllm_nvlink_pair_comm"

MARKER_BEGIN = "# >>> vllm-nvlink-pair-comm"
MARKER_END = "# <<< vllm-nvlink-pair-comm"


def patch_vllm(vllm_dir: Path, revert: bool = False) -> None:
    comm_dir = vllm_dir / "distributed" / "device_communicators"
    cc_path = comm_dir / "cuda_communicator.py"
    bak_path = comm_dir / "cuda_communicator.py.nvlink_pair_orig"

    if not cc_path.exists():
        raise FileNotFoundError(f"Could not find {cc_path}")

    if revert:
        if bak_path.exists():
            shutil.copy2(bak_path, cc_path)
            bak_path.unlink()
        for f in ("tp4_hierar.py", "tp2_nvlink.py"):
            p = comm_dir / f
            if p.exists():
                p.unlink()
        print(f"Reverted {cc_path} and removed custom communicator modules.")
        return

    if not bak_path.exists():
        shutil.copy2(cc_path, bak_path)

    shutil.copy2(PKG / "tp4_hierar.py", comm_dir / "tp4_hierar.py")
    shutil.copy2(PKG / "tp2_nvlink.py", comm_dir / "tp2_nvlink.py")

    txt = bak_path.read_text()

    # 1. Init hook inside CudaCommunicator.__init__
    old_init = '        logger.info_once(\n            "Using %s all-reduce backends'
    new_init = f"""        {MARKER_BEGIN} init
        self.tp4_hier = None
        self.tp2_nvl = None
        import os as _os_nvlp
        if (
            self.world_size == 4
            and _os_nvlp.environ.get("VLLM_TP4_HIERAR", "0") == "1"
            and (self.unique_name or "").startswith("tp")
        ):
            from .tp4_hierar import TP4HierAllReduce
            self.tp4_hier = TP4HierAllReduce(self.cpu_group, self.rank, self.device)
            enabled_ar_backends.insert(0, "TP4_HIERAR")
        elif (
            self.world_size == 2
            and _os_nvlp.environ.get("VLLM_TP2_NVLINK", "0") == "1"
            and (self.unique_name or "").startswith("tp")
        ):
            from .tp2_nvlink import TP2NVLinkComm
            self.tp2_nvl = TP2NVLinkComm(self.cpu_group, self.rank, self.device)
            enabled_ar_backends.insert(0, "TP2_NVLINK")
        {MARKER_END}
        logger.info_once(
            "Using %s all-reduce backends"""
    if old_init not in txt:
        raise RuntimeError("Could not locate CudaCommunicator backend log line in cuda_communicator.py")
    txt = txt.replace(old_init, new_init, 1)

    # 2. AllReduce hook
    old_ar = "    def all_reduce(self, input_):"
    new_ar = f"""    def all_reduce(self, input_):
        {MARKER_BEGIN} all_reduce
        tp4_h = getattr(self, "tp4_hier", None)
        if tp4_h is not None and tp4_h.eligible_ar(input_):
            return tp4_h.all_reduce(input_)
        tp2_n = getattr(self, "tp2_nvl", None)
        if tp2_n is not None and tp2_n.eligible_ar(input_):
            return tp2_n.all_reduce(input_)
        {MARKER_END}"""
    if old_ar not in txt:
        raise RuntimeError("Could not locate CudaCommunicator.all_reduce")
    txt = txt.replace(old_ar, new_ar, 1)

    # 3. AllGather hook
    old_ag = "        if dim == 0 and should_nccl_symm_mem_ag_rs():"
    new_ag = f"""        {MARKER_BEGIN} all_gather
        tp4_h = getattr(self, "tp4_hier", None)
        if tp4_h is not None and tp4_h.eligible_ag(input_.contiguous()):
            inp_c = input_.contiguous()
            isz = inp_c.size()
            d = dim if dim >= 0 else dim + inp_c.ndim
            out = tp4_h.all_gather(inp_c).movedim(0, d)
            return out.reshape(isz[:d] + (self.world_size * isz[d],) + isz[d + 1:])
        tp2_n = getattr(self, "tp2_nvl", None)
        if tp2_n is not None and tp2_n.eligible_ag(input_.contiguous()):
            inp_c = input_.contiguous()
            isz = inp_c.size()
            d = dim if dim >= 0 else dim + inp_c.ndim
            out = tp2_n.all_gather(inp_c).movedim(0, d)
            return out.reshape(isz[:d] + (self.world_size * isz[d],) + isz[d + 1:])
        {MARKER_END}
        if dim == 0 and should_nccl_symm_mem_ag_rs():"""
    if old_ag not in txt:
        raise RuntimeError("Could not locate CudaCommunicator.all_gather dispatch line")
    txt = txt.replace(old_ag, new_ag, 1)

    cc_path.write_text(txt)
    for p in (comm_dir / "tp4_hierar.py", comm_dir / "tp2_nvlink.py", cc_path):
        py_compile.compile(str(p), doraise=True)
    print(f"Successfully patched {cc_path} and installed tp4_hierar.py + tp2_nvlink.py!")


def main():
    ap = argparse.ArgumentParser(description="Install or revert vllm-nvlink-pair-comm hooks.")
    ap.add_argument("--vllm-dir", required=True, type=Path, help="Path to vllm package directory (contains distributed/)")
    ap.add_argument("--revert", action="store_true", help="Revert patch and remove installed communicator files")
    args = ap.parse_args()
    patch_vllm(args.vllm_dir, revert=args.revert)


if __name__ == "__main__":
    main()
