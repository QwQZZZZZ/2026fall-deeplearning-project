"""Pairwise distance error vs. ground-truth geodesic distance (paper Figure 6).

For one object, this compares the distance predicted by the embedding,
``||z_i - z_j||``, against the ground-truth soft geodesic distance ``g(x_i, x_j)``
(Eq. 7), and reports the mean absolute error as a function of the true distance.
Running it with a Geodesic-HOF checkpoint and with a regular-HOF checkpoint
(``configs/hof_ablation.yaml``) reproduces the ablation of Figure 6.

CLI::

    python -m geohof.apps.geodesic_error \
        --checkpoints runs/hof/best.pt,runs/geohof/best.pt \
        --labels HOF,Geo-HOF --split test --object 0 --output outputs/fig6.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import load_config
from ..data import build_dataset
from ..losses.geodesic import soft_geodesic_distances
from ..models import build_model
from ..utils.misc import resolve_device, set_seed


def distance_error_curve(
    embeddings: torch.Tensor,
    geo_points: torch.Tensor,
    geo_dist: torch.Tensor,
    knn: int = 3,
    sigma: float = 1.0,
    num_bins: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(bin_centres, mean_abs_error, counts)`` sorted by GT distance."""
    embeddings = embeddings.float()
    targets = soft_geodesic_distances(
        embeddings[:, :3], geo_points.float(), geo_dist.float(), knn=knn, sigma=sigma
    )
    predicted = torch.cdist(embeddings, embeddings)
    error = (predicted - targets).abs()

    upper = torch.triu_indices(targets.shape[0], targets.shape[1], offset=1)
    true_values = targets[upper].cpu().numpy()
    error_values = error[upper].cpu().numpy()

    edges = np.quantile(true_values, np.linspace(0.0, 1.0, num_bins + 1))
    centres, means, counts = [], [], []
    for index in range(num_bins):
        low, high = edges[index], edges[index + 1]
        mask = (true_values >= low) & (true_values <= high)
        if not np.any(mask):
            continue
        centres.append(0.5 * (low + high))
        means.append(float(error_values[mask].mean()))
        counts.append(int(mask.sum()))
    return np.asarray(centres), np.asarray(means), np.asarray(counts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Geodesic distance error curve (Figure 6)")
    parser.add_argument("--checkpoints", required=True, help="comma-separated checkpoint paths")
    parser.add_argument("--labels", default=None, help="comma-separated curve labels")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--object", type=int, default=0)
    parser.add_argument("--num-points", type=int, default=2000)
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--output", default="outputs/fig6.png")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    set_seed(0)
    checkpoints = [item.strip() for item in args.checkpoints.split(",") if item.strip()]
    labels = (
        [item.strip() for item in args.labels.split(",")]
        if args.labels
        else [Path(path).parent.name for path in checkpoints]
    )
    if len(labels) != len(checkpoints):
        raise ValueError("--labels must have one entry per checkpoint")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(6.4, 4.8))
    axis = figure.add_subplot(1, 1, 1)
    curves = []
    for checkpoint_path, label in zip(checkpoints, labels):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = load_config(None, [], defaults=checkpoint["config"])
        model = build_model(config).to(device)
        model.load_state_dict(checkpoint["model"], strict=False)
        model.eval()

        dataset = build_dataset(config, args.split, need_geodesic=True, need_normals=False)
        item = dataset[args.object]
        image = item["image"].unsqueeze(0).to(device)
        generator = torch.Generator(device=device).manual_seed(0)
        with torch.no_grad():
            embeddings = model.predict(
                image, num_points=args.num_points, chunk_size=8192, generator=generator
            )[0].cpu()
        centres, means, counts = distance_error_curve(
            embeddings,
            item["geo_points"],
            item["geo_dist"],
            knn=int(config.loss.geodesic.knn),
            sigma=float(config.loss.geodesic.sigma),
            num_bins=args.bins,
        )
        curves.append(
            {
                "label": label,
                "checkpoint": checkpoint_path,
                "centres": centres.tolist(),
                "mean_abs_error": means.tolist(),
                "counts": counts.tolist(),
            }
        )
        axis.plot(centres, means, label=label, linewidth=2)
        print(f"{label}: error {means.mean():.4f} over {len(centres)} bins")

    axis.set_xlabel("ground-truth geodesic distance")
    axis.set_ylabel("mean |predicted - ground truth|")
    axis.set_title("Pairwise distance error (Figure 6)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)

    with open(output.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump({"object": str(item.get("id", args.object)), "curves": curves}, handle, indent=2)
    with open(output.with_suffix(".csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "distance", "mean_abs_error", "count"])
        for curve in curves:
            for centre, error, count in zip(curve["centres"], curve["mean_abs_error"], curve["counts"]):
                writer.writerow([curve["label"], f"{centre:.6f}", f"{error:.6f}", count])
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
