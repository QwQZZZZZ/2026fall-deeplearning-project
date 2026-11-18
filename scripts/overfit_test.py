"""One-object overfit diagnostic ("is my training loop sane?").

Fits Geodesic-HOF to a single sphere with **exact analytic geodesics**
(``D = r * angle``), so both losses have a known optimum.  A healthy training
loop should drive the Chamfer distance down by an order of magnitude within a
few hundred steps.  If it does not, the bug is in the code/config, not in the
dataset or the schedule.

Usage on the server (takes ~10-20 s)::

    python scripts/overfit_test.py --amp auto
    python scripts/overfit_test.py --amp off          # paper precision
    python scripts/overfit_test.py --amp bf16 --steps 500

Exit code 0 means the loss dropped as expected; 1 means it did not.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geohof.config import Config, load_config  # noqa: E402
from geohof.engine.common import amp_settings  # noqa: E402
from geohof.losses import GeodesicLoss, chamfer_distance  # noqa: E402
from geohof.metrics.chamfer import ChamferMetric  # noqa: E402
from geohof.models import build_model  # noqa: E402
from geohof.models.domain import sample_domain  # noqa: E402
from geohof.utils.misc import resolve_device, set_seed  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--radius", type=float, default=0.45)
    parser.add_argument("--gt-points", type=int, default=3000)
    parser.add_argument("--num-points", type=int, default=1000)
    parser.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args(argv)


def sphere_ground_truth(num_points: int, radius: float, device: torch.device, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    directions = torch.randn(num_points, 3, generator=generator)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    points = (directions * radius).to(device)
    cosines = directions @ directions.T
    angles = torch.acos(cosines.clamp(-1.0, 1.0))
    distances = (angles * radius).to(device)
    return points, distances


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    set_seed(args.seed)
    config = load_config(None, [f"optim.amp={args.amp}"])
    model = build_model(config).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr))

    enabled, dtype, use_scaler = amp_settings(config, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None
    print(
        f"device={device} amp={'off' if not enabled else str(dtype).replace('torch.', '')} "
        f"steps={args.steps} lr={args.lr} params={model.parameter_summary()['total_trainable']:,}"
    )

    gt_points, geo_dist = sphere_ground_truth(args.gt_points, args.radius, device)
    geo_points = gt_points
    geodesic_loss = GeodesicLoss(knn=3, chunk_size=256)
    image = torch.randn(1, 3, 224, 224, device=device)
    metric = ChamferMetric(mode="l1", scale=10.0)

    def forward_loss(points: torch.Tensor):
        if enabled:
            with torch.autocast(device_type="cuda", dtype=dtype):
                embeddings = model(image, points=points)
        else:
            embeddings = model(image, points=points)
        embeddings = embeddings.float()
        chamfer = chamfer_distance(embeddings[0, :, :3], gt_points, mode="l2")
        geodesic = geodesic_loss(embeddings[0], geo_points, geo_dist)
        return chamfer + 0.1 * geodesic, chamfer, geodesic

    initial = None
    history = []
    for step in range(1, args.steps + 1):
        points = sample_domain(
            "sphere_volume", args.num_points, 1, device,
            torch.Generator(device=device).manual_seed(step),
        )
        loss, chamfer, geodesic = forward_loss(points)
        if initial is None:
            initial = float(chamfer.detach())
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % args.log_every == 0 or step == 1:
            with torch.no_grad():
                eval_points = sample_domain(
                    "sphere_volume", args.num_points, 1, device,
                    torch.Generator(device=device).manual_seed(10_000),
                )
                embeddings = model(image, points=eval_points).float()
                chamfer_l1 = metric(embeddings[0, :, :3], gt_points)["scaled"]
            history.append((step, float(chamfer.detach()), float(geodesic.detach()), chamfer_l1))
            print(
                f"step {step:4d}  loss={float(loss.detach()):.5f} "
                f"chamfer_l2={float(chamfer.detach()):.5f} "
                f"geodesic={float(geodesic.detach()):.5f}  chamfer_L1x10={chamfer_l1:.4f}"
            )

    final = history[-1][3]
    first = history[0][3]
    ratio = final / max(first, 1e-9)
    print(f"\nChamfer-L1x10: {first:.4f} -> {final:.4f}  (ratio {ratio:.3f})")
    ok = np.isfinite(final) and ratio < 0.5
    print("PASS" if ok else "FAIL: the loss did not drop enough; check the training loop/config")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
