"""Report figures from the OccNet ShapeNet subset and runs/geohof/last.pt.

The no-GPU container has a 2 GB memory limit, so this is three stages:

    python scripts/make_report_figures.py photos
    python scripts/make_report_figures.py infer
    python scripts/make_report_figures.py plot

``infer`` reads only the model weights (optimizer state is dropped) and writes
``outputs/figures/cache.npz``. Prediction panels use batch-norm batch statistics,
the same inference setting as the full test evaluation. 8k samples are for the
picture, not the 100k-point table metric.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/root/autodl-tmp/data/ShapeNet")
MANIFEST = DATA / "geohof_meta/manifest/test.json"
SLIM = Path("/tmp/geohof_model_only.pt")
OUT = ROOT / "outputs/figures"

NAMES = {
    "02691156": "airplane",
    "02828884": "bench",
    "02933112": "cabinet",
    "02958343": "car",
    "03001627": "chair",
    "03211117": "display",
    "03636649": "lamp",
    "03691459": "speaker",
    "04090263": "rifle",
    "04256520": "sofa",
    "04379243": "table",
    "04401088": "telephone",
    "04530566": "vessel",
}
SHOW = ("02691156", "02958343", "03001627", "03636649")


def records_by_category():
    records = json.loads(MANIFEST.read_text())
    chosen = {}
    for record in records:
        chosen.setdefault(record["category"], record)
    missing = [key for key in NAMES if key not in chosen]
    if missing:
        raise RuntimeError(f"missing categories: {missing}")
    return [chosen[key] for key in NAMES]


def photos() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    picked = records_by_category()

    figure, axes = plt.subplots(3, 5, figsize=(12, 7.2))
    for ax in axes.flat:
        ax.axis("off")
    for ax, record in zip(axes.flat, picked):
        with Image.open(DATA / record["images"][0]) as handle:
            image = handle.convert("RGB")
        ax.imshow(image)
        ax.set_title(f"{NAMES[record['category']]}\n{record['category']}", fontsize=8)
        ax.axis("off")
    figure.suptitle("ShapeNet test, view 0, one object per category", fontsize=12)
    path = OUT / "dataset_categories.png"
    figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("wrote", path, flush=True)

    airplane = picked[0]
    figure, axes = plt.subplots(4, 6, figsize=(12, 8))
    for view, ax in enumerate(axes.flat):
        with Image.open(DATA / airplane["images"][view]) as handle:
            image = handle.convert("RGB")
        ax.imshow(image)
        ax.set_title(f"view {view}", fontsize=8)
        ax.axis("off")
    figure.suptitle(f"24 views  {airplane['id']}", fontsize=12)
    path = OUT / "airplane_views.png"
    figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("wrote", path, flush=True)


def infer() -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT))
    from geohof.config import load_config
    from geohof.data.transforms import ImageTransform, load_image
    from geohof.models import build_model
    from geohof.utils.misc import use_batch_norm_stats

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if not SLIM.is_file():
        print("building slim weight file", flush=True)
        checkpoint = torch.load(
            ROOT / "runs/geohof/last.pt", map_location="cpu", mmap=True, weights_only=False
        )
        state = {key: value.detach().contiguous().clone() for key, value in checkpoint["model"].items()}
        del checkpoint
        gc.collect()
        torch.save(state, SLIM)
        del state
        gc.collect()

    config = load_config(ROOT / "runs/geohof/config.yaml")
    state = torch.load(SLIM, map_location="cpu", weights_only=True)
    model = build_model(config).cpu()
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    print("batch-norm layers", use_batch_norm_stats(model), flush=True)
    model.eval()
    transform = ImageTransform(
        size=int(config.data.image_size),
        mean=config.data.image_mean,
        std=config.data.image_std,
    )
    captured = {}

    def hook(_module, _inputs, output):
        captured["map"] = output.detach()

    handle = model.encoder.layer4.register_forward_hook(hook)
    picked = records_by_category()
    features = []
    maps = {}
    predictions = {}
    for record in picked:
        image = load_image(DATA / record["images"][0])
        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            feature = model.encoder(tensor)
        vector = feature[0].float().numpy()
        features.append(vector)
        name = NAMES[record["category"]]
        print(name, "feature", vector.shape, flush=True)
        if record["category"] in SHOW:
            activation = captured["map"][0].float()
            maps[name] = activation.mean(dim=0).numpy().astype(np.float32)
            generator = torch.Generator().manual_seed(0)
            with torch.no_grad():
                predicted = model.predict(tensor, num_points=8000, chunk_size=2000, generator=generator)
            predictions[name] = predicted[0, :, :3].float().numpy().astype(np.float32)
            print(name, "pred absmax", float(np.abs(predictions[name]).max()), flush=True)
            del predicted
            gc.collect()
    handle.remove()
    payload = {"features": np.stack(features).astype(np.float32)}
    for name, values in maps.items():
        payload[f"map_{name}"] = values
    for name, values in predictions.items():
        payload[f"pred_{name}"] = values
    np.savez_compressed(OUT / "cache.npz", **payload)
    chosen = [
        {"category": record["category"], "name": NAMES[record["category"]], "id": record["id"]}
        for record in picked
    ]
    (OUT / "manifest.json").write_text(json.dumps({
        "checkpoint": "runs/geohof/last.pt",
        "split": "test",
        "view": 0,
        "bn_batch_stats": True,
        "prediction_points": 8000,
        "objects": chosen,
    }, indent=2))
    print("wrote", OUT / "cache.npz", flush=True)


def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    picked = records_by_category()
    by_name = {NAMES[record["category"]]: record for record in picked}
    cache = np.load(OUT / "cache.npz")
    features = cache["features"]
    norms = np.linalg.norm(features, axis=1, keepdims=True).clip(min=1e-8)
    similarity = (features / norms) @ (features / norms).T

    shown = [NAMES[key] for key in SHOW]
    figure, axes = plt.subplots(len(shown), 3, figsize=(10, 2.4 * len(shown)))
    for row, name in enumerate(shown):
        record = by_name[name]
        with Image.open(DATA / record["images"][0]) as handle:
            image = handle.convert("RGB")
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(name, fontsize=9)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(cache[f"map_{name}"], cmap="magma")
        axes[row, 1].set_title("layer4 mean feature map", fontsize=8)
        axes[row, 1].axis("off")
        vector = features[list(NAMES).index(record["category"])]
        centered = vector - vector.mean()
        limit = np.percentile(np.abs(centered), 99)
        axes[row, 2].imshow(centered.reshape(16, 32), cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
        axes[row, 2].set_title("512-d minus its mean, 16×32", fontsize=8)
        axes[row, 2].axis("off")
    figure.suptitle("Encoder features from last.pt, view 0, batch-norm batch stats", fontsize=11)
    path = OUT / "encoder_features.png"
    figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("wrote", path, flush=True)

    figure, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(similarity, vmin=0.90, vmax=1.0, cmap="coolwarm")
    labels = [NAMES[record["category"]] for record in picked]
    ax.set_xticks(range(13), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(13), labels, fontsize=8)
    ax.set_title("Cosine similarity of 512-d features (scale 0.90–1.00)")
    figure.colorbar(image, ax=ax, fraction=0.046)
    path = OUT / "feature_similarity.png"
    figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("wrote", path, flush=True)

    def scatter(ax, points, title):
        sample = points[:: max(1, len(points) // 8000)]
        ax.scatter(sample[:, 0], sample[:, 2], c=sample[:, 1], s=1, cmap="viridis", linewidths=0)
        limit = float(np.percentile(np.abs(sample), 99))
        limit = max(0.6, min(limit * 1.05, 3.0))
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x")
        ax.set_ylabel("z")

    figure, axes = plt.subplots(len(shown), 3, figsize=(10, 3.1 * len(shown)))
    for row, name in enumerate(shown):
        record = by_name[name]
        with Image.open(DATA / record["images"][0]) as handle:
            photo = handle.convert("RGB")
        gt = np.load(DATA / record["gt"])["points"].astype(np.float32)
        pred = cache[f"pred_{name}"]
        axes[row, 0].imshow(photo)
        axes[row, 0].set_title(f"{name} view 0", fontsize=9)
        axes[row, 0].axis("off")
        scatter(axes[row, 1], gt, f"GT  |x|max={np.abs(gt).max():.2f}")
        scatter(axes[row, 2], pred, f"pred 8k  |x|max={np.abs(pred).max():.2f}")
    figure.suptitle(
        "Input, ground truth, and last.pt (object coordinates; 8k samples, not the 100k metric)",
        fontsize=11,
    )
    path = OUT / "prediction_vs_gt.png"
    figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "photos"
    {"photos": photos, "infer": infer, "plot": plot}[stage]()
