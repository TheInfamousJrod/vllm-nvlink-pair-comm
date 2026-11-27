"""vllm-nvlink-pair-comm: Pure user-space CUDA AllReduce & AllGather for NVLink-paired PCIe workstations."""
from .tp4_hierar import TP4HierAllReduce
from .tp2_nvlink import TP2NVLinkComm

__all__ = ["TP4HierAllReduce", "TP2NVLinkComm"]
