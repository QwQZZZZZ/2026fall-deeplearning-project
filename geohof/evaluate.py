"""Evaluate a trained Geodesic-HOF checkpoint (paper Tables 1-2).

Example::

    python -m geohof.evaluate --checkpoint runs/geohof/best.pt --split test
    python -m geohof.evaluate --checkpoint runs/geohof/best.pt --split test \
        --num-points 20000 --max-objects 200 eval.normals.space=both
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import torch

from .config import Config, load_config, set_by_path
from .data import build_dataloader
from .data.manifest import load_manifest
from .engine import Evaluator
from .models import build_model
from .utils.logging import setup_logger
from .utils.misc import resolve_device, set_seed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Geodesic-HOF")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", "-c", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-points", type=int, default=None)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output", default=None, help="JSON file for the metrics")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--shard", type=int, default=0,
                        help="index of this evaluation shard (0..num-shards-1)")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="split the object list across this many processes")
    parser.add_argument("--bn-batch-stats", action="store_true",
                        help="use batch statistics in BatchNorm at inference (batch-size-1 fix)")
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.split == "train":
        raise ValueError("use val or test for single-view reporting; train split uses training sampling")
    if args.max_objects is not None and args.max_objects < 1:
        raise ValueError("max-objects must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    stored = checkpoint.get("config")
    if stored is None:
        raise ValueError(f"{args.checkpoint} does not contain a config")
    config = load_config(args.config, args.overrides, defaults=stored)
    if args.num_points is not None:
        data = config.to_dict()
        set_by_path(data, "eval.num_points", int(args.num_points))
        config = Config(data)
    if args.batch_size != 1:
        data = config.to_dict()
        set_by_path(data, "eval.batch_size", int(args.batch_size))
        config = Config(data)
    if args.num_workers is not None:
        data = config.to_dict()
        set_by_path(data, "data.num_workers", int(args.num_workers))
        config = Config(data)

    device = resolve_device(args.device)
    set_seed(int(config.run.seed))
    logger = setup_logger("geohof.evaluate", None, rank=0)

    model = build_model(config).to(device)
    state = checkpoint["model"]
    model.load_state_dict(state, strict=True)
    if args.bn_batch_stats:
        from .utils.misc import use_batch_norm_stats

        layers = use_batch_norm_stats(model)
        logger.info("BatchNorm: using batch statistics at inference (%d layers)", layers)
    model.eval()

    loader = build_dataloader(
        config,
        args.split,
        rank=0,
        world_size=1,
        num_workers=config.data.num_workers,
        shard=args.shard,
        num_shards=args.num_shards,
    )
    dataset = loader.dataset
    # Fingerprint the complete source list, not only this shard's records.
    data_config = config.to_dict()["data"]
    source = data_config
    if str(config.data.name).lower() == "manifest":
        manifest_path = Path(config.data.manifest_dir).expanduser() / config.data.splits[args.split]
        if not manifest_path.is_file() and not Path(config.data.manifest_dir).is_absolute():
            manifest_path = Path(config.data.root).expanduser() / manifest_path
        source = load_manifest(manifest_path)
    source_digest = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    checkpoint_digest = hashlib.sha256()
    with open(args.checkpoint, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checkpoint_digest.update(block)
    code_digest = hashlib.sha256()
    package_root = Path(__file__).resolve().parent
    for source_file in sorted(package_root.rglob("*.py")):
        code_digest.update(str(source_file.relative_to(package_root)).encode())
        code_digest.update(source_file.read_bytes())
    eval_config = config.to_dict()["eval"]
    protocol = {
        "version": 1, "split": args.split, "seed": int(config.run.seed),
        "code_sha256": code_digest.hexdigest(),
        "checkpoint_sha256": checkpoint_digest.hexdigest(),
        "dataset_sha256": source_digest, "data": data_config,
        "eval": {k: v for k, v in eval_config.items() if k != "batch_size"},
        "model": config.to_dict()["model"],
        "sampling": "per-object-view-seed-v1", "normal_symmetric": True,
    }
    # Worker count affects throughput only.
    protocol["data"] = {k: v for k, v in data_config.items()
                        if k not in ("num_workers", "persistent_workers", "prefetch_factor", "pin_memory")}
    evaluator = Evaluator(config, model, device, logger)
    metrics = evaluator.run(
        loader,
        num_points=int(config.eval.num_points),
        max_objects=args.max_objects if args.max_objects is not None else config.eval.max_objects,
        compute_normals=True,
        log_every=50,
    )
    metrics.update(
        {
            "protocol": protocol,
            "expected_num_objects": len(dataset),
            "split": args.split,
            "checkpoint": str(args.checkpoint),
            "num_points": int(config.eval.num_points),
            "shard": int(args.shard),
            "num_shards": int(args.num_shards),
        }
    )

    overall = metrics.get("overall", {})
    per_category = metrics.get("per_category", {})
    # The paper's "mean" row is the unweighted mean of the 13 category means.
    if per_category and overall:
        keys = sorted(overall)
        metrics["category_mean"] = {
            key: float(
                sum(values.get(key, float("nan")) for values in per_category.values())
                / len(per_category)
            )
            for key in keys
        }
    logger.info("--- %s (%d objects) ---", args.split, metrics.get("num_objects", 0))
    for key, value in sorted(overall.items()):
        logger.info("%-16s %.6f", key, value)
    if metrics.get("category_mean"):
        for key, value in sorted(metrics["category_mean"].items()):
            logger.info("mean-of-classes %-16s %.6f", key, value)
    logger.info("elapsed: %.1f s", metrics.get("seconds", 0.0))

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        csv_path = output.with_suffix(".csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["category", *sorted(overall.keys())])
            writer.writerow(["object_mean", *[f"{overall[key]:.6f}" for key in sorted(overall)]])
            writer.writerow(["mean", *[f"{metrics['category_mean'][key]:.6f}" for key in sorted(overall)]])
            for category, values in sorted(metrics.get("per_category", {}).items()):
                writer.writerow(
                    [category, *[f"{values.get(key, float('nan')):.6f}" for key in sorted(overall)]]
                )
        logger.info("wrote %s and %s", output, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
