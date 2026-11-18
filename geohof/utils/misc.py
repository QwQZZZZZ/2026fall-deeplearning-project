"""Small utilities shared across the codebase."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch (all devices)."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - older torch
            pass
    else:
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker an independent (but reproducible) seed."""
    seed = torch.initial_seed() % (2**32 - 1)
    np.random.seed((seed + worker_id) % (2**32 - 1))
    random.seed(seed + worker_id)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    return sum(
        p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only)
    )


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


class AverageMeter:
    """Running mean of a scalar (kept on CPU in float64)."""

    __slots__ = ("total", "count")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        if value is None or not np.isfinite(value):
            return
        self.total += float(value) * n
        self.count += n

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else float("nan")

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.mean:.6f}"


def human_time(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class Timer:
    """Context manager measuring wall-clock time."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info) -> None:
        self.elapsed = time.perf_counter() - self._start

    @property
    def seconds(self) -> float:
        return self.elapsed


def as_list(value: Optional[Iterable[int]]) -> Optional[list]:
    if value is None:
        return None
    return list(value)


def str_to_dtype(name: str) -> torch.dtype:
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    try:
        return mapping[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown dtype {name!r}; expected one of {sorted(mapping)}") from exc


def stable_seed_from_string(text: str) -> int:
    """Deterministic seed from an arbitrary string, stable across processes.

    ``hash()`` is salted per process, so the CRC32 of the UTF-8 bytes is used.
    """
    import zlib

    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def use_batch_norm_stats(module: torch.nn.Module) -> int:
    """Make every BatchNorm layer normalise with batch statistics in eval mode.

    With batch size 1, training uses each image's own spatial statistics while
    evaluation uses running averages.  Switching ``track_running_stats`` off (and
    dropping the running buffers) makes train and eval consistent, which can
    rescue a checkpoint trained with batch size 1 whose evaluation statistics
    drifted.  Returns the number of modified layers.
    """
    count = 0
    for submodule in module.modules():
        if isinstance(submodule, torch.nn.modules.batchnorm._BatchNorm):
            submodule.track_running_stats = False
            submodule.running_mean = None
            submodule.running_var = None
            submodule.num_batches_tracked = None
            count += 1
    return count
