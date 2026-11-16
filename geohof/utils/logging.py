"""Rank-aware logging to stdout and a file, with optional TensorBoard."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional


class _TqdmSafeStream:
    """Write plain lines to stdout without interfering with tqdm bars."""

    def write(self, message: str) -> int:  # pragma: no cover - trivial
        if message.strip():
            sys.stdout.write(message if message.endswith("\n") else message + "\n")
            sys.stdout.flush()
        return len(message)

    def flush(self) -> None:  # pragma: no cover - trivial
        sys.stdout.flush()


def setup_logger(
    name: str = "geohof",
    log_file: Optional[str | Path] = None,
    rank: int = 0,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create a logger.  Non-zero ranks log warnings+ only to stdout."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(_TqdmSafeStream())
    stream.setFormatter(fmt)
    stream.setLevel(level if rank == 0 else logging.WARNING)
    logger.addHandler(stream)

    if log_file is not None and rank == 0:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s"))
        file_handler.setLevel(level)
        logger.addHandler(file_handler)
    return logger


class TensorBoardLogger:
    """Lazy TensorBoard writer; disabled gracefully if tensorboard is absent."""

    def __init__(self, log_dir: str | Path, enabled: bool = True):
        self.writer = None
        if not enabled:
            return
        try:  # pragma: no cover - depends on environment
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(log_dir))
        except Exception:
            self.writer = None

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def add_histogram(self, tag: str, values, step: int) -> None:  # pragma: no cover
        if self.writer is not None:
            self.writer.add_histogram(tag, values, step)

    def flush(self) -> None:  # pragma: no cover
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:  # pragma: no cover
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def __bool__(self) -> bool:
        return self.writer is not None


def is_tensorboard_available() -> bool:  # pragma: no cover
    try:
        import tensorboard  # noqa: F401

        return True
    except Exception:
        return False
