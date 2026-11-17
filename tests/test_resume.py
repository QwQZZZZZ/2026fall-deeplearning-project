"""Step-based checkpoints and resuming in the middle of an epoch."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import pytest
import torch

from geohof.data.sampler import ObjectViewSampler
from geohof.engine.trainer import Trainer
from geohof.train import main as train_main

ROOT = Path(__file__).resolve().parents[1]
STEPS_PER_EPOCH = 8  # 4 objects x 2 views


def _argv(run_dir: Path, *extra: str) -> List[str]:
    return [
        "--config", str(ROOT / "configs" / "smoke.yaml"),
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "train.epochs=2",
        "train.max_steps=null",
        "train.checkpoint_every_steps=3",
        "train.num_points=32",
        "train.val_objects=1",
        "train.val_points=64",
        "data.synthetic.num_objects=4",
        "data.synthetic.views=2",
        "data.num_views=2",
        "data.num_workers=0",
        "data.image_size=32",
        "data.gt_points=128",
        "data.geo_points=64",
        "data.geo_knn=6",
        "eval.normals.knn=6",
        "model.encoder.out_dim=64",
        "optim.amp=off",
        *extra,
    ]


def _record_batches(monkeypatch, crash_at: Optional[int] = None) -> List[Tuple]:
    """Record the (id, view) of every training batch; optionally crash."""
    seen: List[Tuple] = []
    original = Trainer.compute_losses

    def wrapped(self, batch):
        if crash_at is not None and len(seen) == crash_at:
            raise RuntimeError("simulated crash")
        seen.append((tuple(batch["ids"]), tuple(int(v) for v in batch["views"])))
        return original(self, batch)

    monkeypatch.setattr(Trainer, "compute_losses", wrapped)
    return seen


@pytest.mark.parametrize("start", [0, 1, 3, 4, 7, 12])
def test_sampler_set_start_skips_prefix(start: int):
    sampler = ObjectViewSampler(num_objects=4, num_views=3, shuffle=True, seed=1)
    sampler.set_epoch(2)
    full = list(sampler)
    sampler.set_start(start)
    assert list(sampler) == full[start:]


def test_resume_mid_epoch_continues_where_it_stopped(tmp_path: Path, monkeypatch):
    # Reference: the batch order of an uninterrupted run.
    with monkeypatch.context() as patch:
        reference = _record_batches(patch)
        assert train_main(_argv(tmp_path / "reference")) == 0
    assert len(reference) == 2 * STEPS_PER_EPOCH

    # Crash on the 6th batch: the step-3 checkpoint is the latest one on disk.
    run_dir = tmp_path / "run"
    with monkeypatch.context() as patch:
        _record_batches(patch, crash_at=5)
        with pytest.raises(RuntimeError, match="simulated crash"):
            train_main(_argv(run_dir))
    state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    assert state["epoch"] == 0
    assert state["epoch_complete"] is False
    assert state["epoch_step"] == 3
    assert state["global_step"] == 3

    # Resume: batches 3.. of epoch 0, then all of epoch 1 - nothing repeated.
    with monkeypatch.context() as patch:
        resumed = _record_batches(patch)
        assert train_main(_argv(run_dir) + ["--resume", str(run_dir / "last.pt")]) == 0
    assert resumed == reference[3:]

    final = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    assert final["epoch"] == 1
    assert final["epoch_complete"] is True
    assert final["global_step"] == 2 * STEPS_PER_EPOCH


def test_epoch_boundary_checkpoint_still_resumes_next_epoch(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    assert train_main(_argv(run_dir, "train.epochs=1", "train.checkpoint_every_steps=null")) == 0
    state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    assert state["epoch_complete"] is True and state["epoch_step"] == 0

    # A checkpoint from before this feature has neither key.
    del state["epoch_complete"], state["epoch_step"]
    legacy = run_dir / "legacy.pt"
    torch.save(state, legacy)

    resumed = _record_batches(monkeypatch)
    assert train_main(_argv(run_dir) + ["--resume", str(legacy)]) == 0
    assert len(resumed) == STEPS_PER_EPOCH  # only the second epoch ran
