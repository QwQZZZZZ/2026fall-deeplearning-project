"""Distributed-data-parallel helpers (optional).

The paper trains with batch size 1 on a single GPU.  The code still supports
``torchrun --nproc_per_node=N`` so that a multi-GPU server can iterate over the
24 views per object faster; each rank processes a disjoint shard of objects.
"""
from __future__ import annotations

import os
from typing import Optional

import torch
import torch.distributed as dist


def env_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def env_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def env_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def wants_distributed(mode: str) -> bool:
    if mode == "ddp":
        return True
    if mode == "none":
        return False
    raise ValueError(f"run.dist must be 'none' or 'ddp', got {mode!r}")


def init_distributed(mode: str = "ddp", backend: Optional[str] = None) -> bool:
    """Initialise the default process group when launched under torchrun."""
    if not wants_distributed(mode):
        return False
    if env_world_size() <= 1:
        return False
    if dist.is_available() and dist.is_initialized():
        return True
    if backend is None:
        use_nccl = torch.cuda.is_available() and dist.is_nccl_available()
        backend = "nccl" if use_nccl else "gloo"
    dist.init_process_group(backend=backend)
    if torch.cuda.is_available() and backend == "nccl":
        torch.cuda.set_device(env_local_rank())
    return True


def is_main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_reduce_mean(value: float, device: torch.device) -> float:
    """Average a python float across ranks (no-op outside DDP)."""
    if not (dist.is_available() and dist.is_initialized()):
        return value
    tensor = torch.tensor([float(value)], device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item() / get_world_size())


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
