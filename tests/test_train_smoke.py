"""End-to-end smoke test: train a few steps, checkpoint, then evaluate."""
from __future__ import annotations

from pathlib import Path

import torch

from geohof.config import load_config
from geohof.evaluate import main as evaluate_main
from geohof.train import main as train_main

ROOT = Path(__file__).resolve().parents[1]


def test_train_and_evaluate(tmp_path: Path):
    run_dir = tmp_path / "run"
    argv = [
        "--config",
        str(ROOT / "configs" / "smoke.yaml"),
        "--run-dir",
        str(run_dir),
        "train.epochs=1",
        "train.max_steps=3",
        "train.num_points=32",
        "train.val_objects=1",
        "train.val_points=64",
        "data.synthetic.num_objects=2",
        "data.synthetic.views=2",
        "data.num_views=2",
        "data.num_workers=0",
        "data.image_size=32",
        "data.gt_points=128",
        "data.geo_points=64",
        "data.geo_knn=6",
        "eval.num_points=64",
        "eval.num_gt_points=128",
        "eval.chunk=32",
        "eval.normals.knn=6",
        "model.encoder.out_dim=64",
        "optim.amp=off",
    ]
    assert train_main(argv) == 0
    checkpoint = run_dir / "last.pt"
    assert checkpoint.is_file(), "training did not write a checkpoint"

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["global_step"] >= 1
    assert torch.isfinite(torch.tensor(state["best_metric"])) or state["best_metric"] == float("inf")

    metrics_path = tmp_path / "metrics.json"
    evaluate_main(
        [
            "--checkpoint",
            str(checkpoint),
            "--split",
            "val",
            "--max-objects",
            "1",
            "--num-points",
            "64",
            "--output",
            str(metrics_path),
            "eval.chunk=32",
            "eval.normals.knn=6",
        ]
    )
    assert metrics_path.is_file()
    import json

    metrics = json.loads(metrics_path.read_text())
    assert metrics["num_objects"] == 1
    assert 0.0 <= metrics["overall"]["chamfer"] < 100.0
    assert 0.0 <= metrics["overall"]["normal"] <= 1.0
