"""Train Geodesic-HOF.

Single GPU (the paper's setting)::

    python -m geohof.train --config configs/paper.yaml

Multi-GPU (DDP, one process per GPU; objects are sharded across ranks)::

    torchrun --nproc_per_node=4 -m geohof.train --config configs/paper.yaml

Any config value can be overridden on the command line::

    python -m geohof.train --config configs/paper.yaml train.epochs=1 data.name=synthetic
"""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import torch

from .config import Config, load_config, set_by_path
from .data import build_dataloader
from .engine import Trainer
from .models import build_model
from .utils.dist import (
    cleanup,
    env_local_rank,
    get_rank,
    get_world_size,
    init_distributed,
)
from .utils.logging import TensorBoardLogger, setup_logger
from .utils.misc import count_parameters, set_seed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Geodesic-HOF")
    parser.add_argument("--config", "-c", default=None, help="YAML config file")
    parser.add_argument("--run-dir", default=None, help="explicit output directory")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "overrides",
        nargs="*",
        help="config overrides in key.path=value form",
    )
    return parser.parse_args(argv)


def make_run_dir(config: Config, resume: Optional[str] = None, explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit)
    if config.get("run.dir"):
        return Path(config.run.dir)
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        run_dir = checkpoint.get("run_dir")
        if run_dir:
            return Path(run_dir)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return Path(config.run.out_dir) / f"{config.run.name}_{stamp}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config, args.overrides)
    if args.seed is not None:
        data = config.to_dict()
        set_by_path(data, "run.seed", int(args.seed))
        config = Config(data)

    device = torch.device(args.device) if args.device != "auto" else (
        torch.device("cuda", env_local_rank()) if torch.cuda.is_available() else torch.device("cpu")
    )
    distributed = init_distributed(
        str(config.run.dist),
        backend="nccl" if (device.type == "cuda" and torch.distributed.is_nccl_available()) else "gloo",
    )
    rank = get_rank()
    world_size = get_world_size()
    if distributed and device.type == "cuda":
        torch.cuda.set_device(device)
    set_seed(int(config.run.seed) + rank, bool(config.run.deterministic))

    run_dir = make_run_dir(config, args.resume, args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = config.to_dict()
    set_by_path(data, "run.dir", str(run_dir))
    config = Config(data)
    logger = setup_logger("geohof.train", run_dir / "train.log", rank=rank)
    if rank == 0:
        config.save(run_dir / "config.yaml")
        logger.info("run directory: %s", run_dir)
        logger.info("torch %s | cuda %s | devices %s",
                    torch.__version__, torch.version.cuda, torch.cuda.device_count())
        logger.info("distributed=%s rank=%d world_size=%d device=%s",
                    distributed, rank, world_size, device)

    # ------------------------------------------------------------------ data
    num_workers = int(config.data.num_workers)
    train_loader = build_dataloader(
        config, "train", rank=rank, world_size=world_size, num_workers=num_workers
    )
    val_loader = None
    if rank == 0:
        val_workers = max(0, min(num_workers, 4))
        # shuffle=True is important: manifests are ordered by category, so an
        # unshuffled prefix would validate on a single category only.  The
        # sampler epoch is never advanced for validation, so every epoch uses
        # the same random subset and the numbers stay comparable.
        val_loader = build_dataloader(
            config, "val", rank=0, world_size=1, num_workers=val_workers, shuffle=True
        )
    if rank == 0:
        logger.info(
            "train objects=%d views=%d (%d steps/epoch) | val objects=%s",
            getattr(train_loader.dataset, "num_objects", -1),
            len(getattr(train_loader.dataset, "views")),
            len(train_loader),
            min(int(config.train.val_objects), getattr(val_loader.dataset, "num_objects", 0)),
        )

    # ----------------------------------------------------------------- model
    model = build_model(config).to(device)
    if rank == 0:
        summary = model.parameter_summary()
        logger.info(
            "parameters: encoder=%.2fM hof=%.2fM theta=%.1fk total_trainable=%.2fM",
            summary["encoder"] / 1e6,
            summary["hof"] / 1e6,
            summary["theta_dim"] / 1e3,
            summary["total_trainable"] / 1e6,
        )
        missing = [name for name, _ in model.named_parameters()]
        if count_parameters(model) == 0:  # pragma: no cover - defensive
            raise RuntimeError("model has no trainable parameters")
        del missing
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[env_local_rank()] if device.type == "cuda" else None
        )

    trainer = Trainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        run_dir=run_dir,
        distributed=distributed,
        rank=rank,
        tb_logger=TensorBoardLogger(run_dir, enabled=rank == 0),
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)
    if rank == 0:
        logger.info(
            "precision: amp=%s | mapping=%s | batch/rank=%d | world_size=%d | effective batch=%d",
            trainer.amp_description,
            config.model.mapping.get("precision", "fp32"),
            int(config.train.batch_size),
            world_size,
            int(config.train.batch_size) * world_size,
        )
        if world_size > 1:
            logger.warning(
                "DDP with world_size=%d shards objects across ranks: each epoch has "
                "%dx fewer optimizer steps than the paper (single GPU). Use one GPU "
                "for a faithful comparison, or scale lr/epochs accordingly.",
                world_size,
                world_size,
            )

    def _signal_handler(signum, frame):  # pragma: no cover - interactive
        logger.warning("received signal %s; saving checkpoint and exiting", signum)
        if rank == 0:
            trainer.save_checkpoint("interrupted.pt")
        cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    try:
        trainer.fit()
    finally:
        if distributed:
            cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
