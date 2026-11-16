"""Chart decomposition of the learned geodesic embedding (paper Figure 5).

The K geodesic lifting coordinates ``w`` group the surface into low-curvature
charts.  We cluster ``w`` with k-means (the paper uses K-means with K=6 for the
figure and 20 charts for mesh reconstruction) and compare against clustering the
raw 3D coordinates ``x``.

CLI::

    python -m geohof.apps.charts --checkpoint runs/geohof/best.pt \
        --split test --object 12 --k 6 --output outputs/charts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from ..config import load_config
from ..data import build_dataset
from ..models import build_model
from ..utils.misc import resolve_device, set_seed


def load_model_and_config(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = load_config(None, [], defaults=checkpoint["config"])
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()
    return model, config


@torch.no_grad()
def embed_object(model, dataset, index: int, num_points: int = 20000, chunk_size: int = 8192):
    item = dataset[index]
    image = item["image"].unsqueeze(0)
    device = next(model.parameters()).device
    embeddings = model.predict(image.to(device), num_points=num_points, chunk_size=chunk_size)[0]
    return embeddings.cpu(), item.get("id", str(index)), item.get("category", "")


def decompose(
    embeddings: torch.Tensor,
    k: int = 6,
    seed: int = 0,
    use_lifting: bool = True,
    lifting_dim: int = 9,
) -> np.ndarray:
    from sklearn.cluster import KMeans

    features = embeddings[:, 3:3 + lifting_dim] if use_lifting else embeddings[:, :3]
    features = features.detach().cpu().numpy()
    kmeans = KMeans(n_clusters=int(k), random_state=int(seed), n_init=10)
    return kmeans.fit_predict(features)


def plot_decomposition(
    points: np.ndarray,
    labels: np.ndarray,
    output: Path,
    title: str,
    tsne_points: Optional[np.ndarray] = None,
    tsne_labels: Optional[np.ndarray] = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_tsne = tsne_points is not None and tsne_labels is not None
    columns = 2 if has_tsne else 1
    figure = plt.figure(figsize=(6 * columns, 5.5))
    axis = figure.add_subplot(1, columns, 1, projection="3d")
    axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=labels, cmap="tab20", s=2)
    axis.set_title(title)
    axis.set_axis_off()
    if has_tsne:
        axis2 = figure.add_subplot(1, columns, 2)
        axis2.scatter(tsne_points[:, 0], tsne_points[:, 1], c=tsne_labels, cmap="tab20", s=3)
        axis2.set_title("t-SNE of geodesic lifting coordinates")
        axis2.set_axis_off()
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chart decomposition with Geodesic-HOF")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--object", type=int, default=0, help="dataset item index")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--num-points", type=int, default=20000)
    parser.add_argument("--output", default="outputs/charts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tsne", action="store_true")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    set_seed(0)
    model, config = load_model_and_config(args.checkpoint, device)
    dataset = build_dataset(config, args.split, need_geodesic=False, need_normals=False)

    embeddings, object_id, category = embed_object(
        model, dataset, args.object, num_points=args.num_points
    )
    lifting_dim = model.lifting_dim
    print(f"object {object_id} ({category}): embeddings {tuple(embeddings.shape)}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    points = embeddings[:, :3].numpy()
    for mode, use_lifting in (("lifting", True), ("euclid", False)):
        labels = decompose(embeddings, k=args.k, seed=0, use_lifting=use_lifting,
                           lifting_dim=lifting_dim)
        tsne_points = tsne_labels = None
        if args.tsne:
            from sklearn.manifold import TSNE

            features = (embeddings[:, 3:3 + lifting_dim] if use_lifting else embeddings[:, :3]).numpy()
            tsne_points = TSNE(n_components=2, random_state=0, init="pca").fit_transform(features)
            tsne_labels = labels
        plot_decomposition(
            points,
            labels,
            output / f"{mode}_k{args.k}.png",
            f"{mode} clustering (k={args.k})",
            tsne_points,
            tsne_labels,
        )
        np.savez_compressed(
            output / f"{mode}_k{args.k}.npz",
            points=points,
            labels=labels,
            embeddings=embeddings.numpy(),
            object_id=str(object_id),
            category=str(category),
        )
        print(f"wrote {output / f'{mode}_k{args.k}.png'}")

    summary = {
        "object": str(object_id),
        "category": str(category),
        "k": args.k,
        "num_points": int(args.num_points),
        "lifting_dim": int(lifting_dim),
    }
    with open(output / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
