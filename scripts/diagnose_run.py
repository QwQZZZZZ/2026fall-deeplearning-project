"""Diagnose a trained checkpoint on the server (why do some predictions explode?).

The script answers three questions in a few minutes:

1. **Train/eval inconsistency**: are predictions much larger in ``model.eval()``
   (BatchNorm running statistics) than in ``model.train()`` (batch statistics)?
   With batch size 1 this mismatch is expected and the hypernetwork can amplify
   it (theta controls the mapping weights).
2. **Which objects fail**: per-object Chamfer (paper units) and the largest
   predicted coordinate; objects with ``max|x|`` far above the ~0.5 object scale
   are the ones dragging the validation mean up.
3. **Does BatchNorm recalibration fix it?** ``--recalibrate-bn N`` re-estimates
   the running statistics from N training images and re-evaluates.

Example::

    python scripts/diagnose_run.py --checkpoint runs/geohof/last.pt \
        --split val --num-objects 16 \
        data.root=/root/autodl-tmp/data/ShapeNet \
        data.manifest_dir=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
        --recalibrate-bn 64
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geohof.config import load_config  # noqa: E402
from geohof.data import build_dataset  # noqa: E402
from geohof.metrics.chamfer import ChamferMetric  # noqa: E402
from geohof.models import build_model  # noqa: E402
from geohof.utils.misc import resolve_device, set_seed  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--num-objects", type=int, default=16)
    parser.add_argument("--num-points", type=int, default=10000)
    parser.add_argument("--recalibrate-bn", type=int, default=0,
                        help="re-estimate BN running stats from N training images")
    parser.add_argument("--use-batch-stats", action="store_true",
                        help="switch BN to batch statistics at inference (batch-size-1 fix)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args(argv)


@torch.no_grad()
def predict(model, image: torch.Tensor, num_points: int, seed: int, training: bool) -> torch.Tensor:
    model.train(training)
    generator = torch.Generator(device=image.device).manual_seed(seed)
    embeddings = model.predict(image, num_points=num_points, chunk_size=8192, generator=generator)
    return embeddings[0].float()


@torch.no_grad()
def recalibrate_bn(model, dataset, device: torch.device, steps: int) -> None:
    """Reset BN running statistics and re-estimate them with batch statistics."""
    batchnorms = [module for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    if not batchnorms:
        print("no BatchNorm layers; nothing to recalibrate")
        return
    if not all(module.track_running_stats for module in batchnorms):
        print("BN uses batch statistics (track_running_stats=False); recalibration not needed")
        return
    for module in batchnorms:
        module.reset_running_stats()
        module.momentum = None  # cumulative moving average
    model.train()
    indices = np.linspace(0, len(dataset) - 1, num=min(steps, len(dataset))).astype(int)
    for index in indices:
        image = dataset[int(index)]["image"].unsqueeze(0).to(device)
        model.encoder(image)
    model.eval()
    print(f"recalibrated {len(batchnorms)} BN layers from {len(indices)} images")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    set_seed(0)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = load_config(None, args.overrides, defaults=checkpoint["config"])
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=False)
    if args.use_batch_stats:
        from geohof.utils.misc import use_batch_norm_stats

        layers = use_batch_norm_stats(model)
        print(f"switched {layers} BatchNorm layers to batch statistics at inference")
    model.eval()

    dataset = build_dataset(config, args.split, need_geodesic=False, need_normals=False)
    metric = ChamferMetric(mode="l1", scale=float(config.eval.chamfer.scale))
    num_points = int(args.num_points)
    count = min(args.num_objects, len(dataset))
    print(
        f"checkpoint={args.checkpoint}\nsplit={args.split} objects={count} "
        f"points={num_points} amp_at_train={config.optim.amp} "
        f"bn_track_stats={bool(config.model.encoder.get('bn_track_stats', True))}"
    )
    print(f"{'id':32s} {'chamfer_eval':>12s} {'chamfer_train':>13s} "
          f"{'max|x|_eval':>11s} {'max|x|_train':>12s}")

    rows = []
    for index in range(count):
        item = dataset[index]
        image = item["image"].unsqueeze(0).to(device)
        gt_points = item["points"]
        z_eval = predict(model, image, num_points, seed=index, training=False)
        z_train = predict(model, image, num_points, seed=index, training=True)
        chamfer_eval = metric(z_eval[:, :3], gt_points)["scaled"]
        chamfer_train = metric(z_train[:, :3], gt_points)["scaled"]
        max_eval = float(z_eval[:, :3].abs().max())
        max_train = float(z_train[:, :3].abs().max())
        rows.append((str(item.get("id", index)), chamfer_eval, chamfer_train, max_eval, max_train))
        print(f"{rows[-1][0]:32s} {chamfer_eval:12.3f} {chamfer_train:13.3f} "
              f"{max_eval:11.2f} {max_train:12.2f}")

    model.eval()
    chamfers_eval = np.array([row[1] for row in rows])
    chamfers_train = np.array([row[2] for row in rows])
    exploded = [row for row in rows if row[3] > 2.0]
    print(
        f"\nmean chamfer eval={chamfers_eval.mean():.3f} train={chamfers_train.mean():.3f} | "
        f"objects with max|x|>2: {len(exploded)}/{len(rows)}"
    )
    if exploded:
        print("worst objects:", ", ".join(f"{row[0]} ({row[3]:.1f})" for row in exploded[:8]))
    print(
        "interpretation: eval >> train and max|x|_eval >> max|x|_train -> BN train/eval mismatch; "
        "both large -> the mapping itself extrapolates (encoder/generalisation), not just BN"
    )

    if args.recalibrate_bn > 0:
        train_dataset = build_dataset(config, "train", need_geodesic=False, need_normals=False)
        recalibrate_bn(model, train_dataset, device, args.recalibrate_bn)
        after = []
        for index in range(count):
            item = dataset[index]
            image = item["image"].unsqueeze(0).to(device)
            z = predict(model, image, num_points, seed=index, training=False)
            after.append(metric(z[:, :3], item["points"])["scaled"])
        print(f"after BN recalibration: mean chamfer={np.mean(after):.3f} (was {chamfers_eval.mean():.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
