"""Training loop for Geodesic-HOF.

Implements the paper's recipe: Adam with ``lr=1e-5``, batch size 1, five epochs
over all 24 views of every training object, and the weighted loss
``L = 1.0 * L_Chamfer + 0.1 * L_geodesic``.  On top of that it provides the
plumbing a server run needs: mixed precision, optional DDP, gradient
accumulation, checkpointing/resuming and TensorBoard logging.
"""
from __future__ import annotations

import contextlib
import itertools
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import torch

from ..config import Config
from ..losses.chamfer import ChamferLoss
from ..losses.geodesic import GeodesicLoss
from ..utils.logging import TensorBoardLogger, setup_logger
from ..utils.misc import AverageMeter, ensure_dir, human_time
from .common import GeoCache, amp_settings, describe_amp, move_batch
from .evaluator import Evaluator

__all__ = ["Trainer", "build_optimizer"]


def build_optimizer(config: Config, model: torch.nn.Module) -> torch.optim.Optimizer:
    name = str(config.optim.name).lower()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if name == "adam":
        return torch.optim.Adam(
            parameters,
            lr=float(config.optim.lr),
            betas=tuple(float(beta) for beta in config.optim.betas),
            weight_decay=float(config.optim.weight_decay),
        )
    if name == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=float(config.optim.lr),
            betas=tuple(float(beta) for beta in config.optim.betas),
            weight_decay=float(config.optim.weight_decay),
        )
    if name == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=float(config.optim.lr),
            momentum=0.9,
            weight_decay=float(config.optim.weight_decay),
        )
    raise ValueError(f"unknown optimizer {config.optim.name!r}")


class Trainer:
    """Owns the model, optimizer, scaler, losses and checkpointing."""

    def __init__(
        self,
        config: Config,
        model: torch.nn.Module,
        train_loader: Iterable[Dict[str, Any]],
        val_loader: Optional[Iterable[Dict[str, Any]]],
        device: torch.device,
        run_dir: str | Path,
        distributed: bool = False,
        rank: int = 0,
        tb_logger: Optional[TensorBoardLogger] = None,
    ):
        self.config = config
        self.model = model
        self.raw_model = model.module if hasattr(model, "module") else model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.run_dir = ensure_dir(run_dir)
        self.distributed = distributed
        self.rank = rank
        self.is_main = rank == 0
        self.logger = setup_logger(
            "geohof.train", Path(self.run_dir) / "train.log", rank=rank
        )
        self.tb = tb_logger or TensorBoardLogger(self.run_dir, enabled=self.is_main)

        self.optimizer = build_optimizer(config, self.raw_model)
        self.amp_enabled, self.amp_dtype, use_scaler = amp_settings(config, device)
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=use_scaler)
            if use_scaler and device.type == "cuda"
            else None
        )
        self.chamfer_loss = ChamferLoss(mode=str(config.loss.chamfer.mode))
        self.geodesic_loss = GeodesicLoss(
            knn=int(config.loss.geodesic.knn),
            sigma=float(config.loss.geodesic.sigma),
            chunk_size=int(config.loss.geodesic.chunk),
        )
        self.geo_cache = GeoCache(capacity=2)
        self.evaluator = Evaluator(config, self.raw_model, device, self.logger)

        self.epoch = 0
        self.global_step = 0
        # Batches consumed in the current epoch, and whether that epoch is
        # finished; together they let a checkpoint resume mid-epoch.
        self.epoch_step = 0
        self._epoch_complete = False
        self._resume_batches = 0
        self.best_metric = math.inf
        self._history: list = []

    @property
    def amp_description(self) -> str:
        """Human-readable AMP mode (logged at startup)."""
        return describe_amp(self.amp_enabled, self.amp_dtype, self.scaler is not None)

    # ------------------------------------------------------------------
    @contextlib.contextmanager
    def _autocast(self):
        if self.amp_enabled:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                yield
        else:
            yield

    def _geo_tensors(
        self, batch: Dict[str, Any], index: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        geo_points = batch["geo_points"][index]
        geo_dist = batch["geo_dist"][index]
        if geo_dist.numel() == 0:
            raise RuntimeError(
                "the batch has no geodesic matrix; training with the geodesic "
                "loss requires data.geo_points > 0 (see build_dataset)"
            )
        key = batch["ids"][index]
        return self.geo_cache.get(key, geo_points, geo_dist, self.device)

    def compute_losses(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        batch = move_batch(batch, self.device)
        images = batch["image"]
        gt_points = batch["points"]

        with self._autocast():
            embeddings = self.model(
                images, num_points=int(self.config.train.num_points)
            )
        embeddings = embeddings.float()

        weight_c = float(self.config.loss.chamfer.weight)
        weight_g = float(self.config.loss.geodesic.weight)
        batch_size = embeddings.shape[0]
        total = embeddings.new_zeros(())
        chamfer_sum = 0.0
        geodesic_sum = 0.0
        for index in range(batch_size):
            point_coords = embeddings[index][:, :3]
            chamfer = self.chamfer_loss(point_coords, gt_points[index])
            total = total + weight_c * chamfer
            chamfer_sum += float(chamfer.detach())
            if weight_g > 0:
                geo_points, geo_dist = self._geo_tensors(batch, index)
                geodesic = self.geodesic_loss(embeddings[index], geo_points, geo_dist)
                total = total + weight_g * geodesic
                geodesic_sum += float(geodesic.detach())
        total = total / batch_size
        parts = {
            "loss": float(total.detach()),
            "chamfer": chamfer_sum / batch_size,
            "geodesic": geodesic_sum / batch_size,
        }
        return total, parts

    # ------------------------------------------------------------------
    def _optimizer_step(self) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        clip = self.config.optim.grad_clip
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.raw_model.parameters() if p.requires_grad],
                float(clip),
            )
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _max_steps_reached(self) -> bool:
        max_steps = self.config.train.max_steps
        return max_steps is not None and self.global_step >= int(max_steps)

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        if self._max_steps_reached():
            return {}
        self.model.train()
        sampler = getattr(self.train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        # Resuming mid-epoch: skip the batches the checkpoint already covers.
        skip = self._resume_batches
        self._resume_batches = 0
        batches: Iterable[Dict[str, Any]] = self.train_loader
        sampler_skip = skip > 0 and hasattr(sampler, "set_start")
        if sampler_skip:
            batch_size = getattr(self.train_loader, "batch_size", None) or 1
            sampler.set_start(skip * int(batch_size))
        elif skip > 0:
            batches = itertools.islice(self.train_loader, skip, None)
        self.epoch_step = skip
        self._epoch_complete = False

        accum = max(1, int(self.config.optim.grad_accum))
        log_every = max(1, int(self.config.train.log_every))
        save_every = int(self.config.train.checkpoint_every_steps or 0)
        meters = {key: AverageMeter() for key in ("loss", "chamfer", "geodesic")}
        accumulated = 0
        self.optimizer.zero_grad(set_to_none=True)
        epoch_start = time.perf_counter()
        last_log = epoch_start

        for batch in batches:
            if sampler_skip:
                # The offset has been read by now; later epochs start at 0.
                sampler.set_start(0)
                sampler_skip = False
            if self._max_steps_reached():
                break
            loss, parts = self.compute_losses(batch)
            scaled = loss / accum
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            accumulated += 1
            self.epoch_step += 1

            if accumulated % accum == 0:
                self._optimizer_step()
                self.global_step += 1
                for key, value in parts.items():
                    meters[key].update(value)
                if self.is_main and self.global_step % log_every == 0:
                    now = time.perf_counter()
                    steps_per_second = log_every / max(1e-9, now - last_log)
                    last_log = now
                    message = " ".join(
                        f"{key}={meters[key].mean:.6f}" for key in ("loss", "chamfer", "geodesic")
                    )
                    remaining = None
                    if hasattr(self.train_loader, "sampler"):
                        try:
                            total_steps = len(self.train_loader)
                        except TypeError:  # pragma: no cover
                            total_steps = None
                        if total_steps:
                            remaining = (total_steps - self.global_step % total_steps) / steps_per_second
                    eta = f" eta={human_time(remaining)}" if remaining else ""
                    self.logger.info(
                        "epoch %d step %d/%s %s (%.1f it/s)%s",
                        epoch,
                        self.global_step,
                        len(self.train_loader) * self.config.train.epochs,
                        message,
                        steps_per_second,
                        eta,
                    )
                    self.tb.add_scalar("train/loss", parts["loss"], self.global_step)
                    self.tb.add_scalar("train/chamfer", parts["chamfer"], self.global_step)
                    self.tb.add_scalar("train/geodesic", parts["geodesic"], self.global_step)
                    self.tb.add_scalar("train/lr", float(self.config.optim.lr), self.global_step)
                if self.is_main and save_every > 0 and self.global_step % save_every == 0:
                    self.save_checkpoint("last.pt")

        if sampler_skip:  # the loader was empty; do not leak the offset
            sampler.set_start(0)
        return {key: meter.mean for key, meter in meters.items()}

    # ------------------------------------------------------------------
    def validate(self) -> Dict[str, Any]:
        if self.val_loader is None:
            return {}
        metrics = self.evaluator.run(
            self.val_loader,
            num_points=int(self.config.train.val_points),
            max_objects=int(self.config.train.val_objects),
            compute_normals=True,
        )
        overall = metrics.get("overall", {})
        if self.is_main and overall:
            summary = " ".join(f"{key}={value:.4f}" for key, value in overall.items())
            self.logger.info("validation epoch %d: %s", self.epoch, summary)
            for key, value in overall.items():
                self.tb.add_scalar(f"val/{key}", value, self.epoch)
        return metrics

    def fit(self) -> None:
        epochs = int(self.config.train.epochs)
        val_every = max(1, int(self.config.train.val_every))
        for epoch in range(self.epoch, epochs):
            if self._max_steps_reached():
                break
            self.epoch = epoch
            self.logger.info("=== epoch %d/%d ===", epoch + 1, epochs)
            train_metrics = self.train_one_epoch(epoch)
            self._epoch_complete = True
            if self.is_main:
                self.logger.info(
                    "epoch %d train: %s",
                    epoch + 1,
                    " ".join(f"{key}={value:.6f}" for key, value in train_metrics.items()),
                )
            metrics: Dict[str, Any] = {}
            if self.val_loader is not None and (epoch + 1) % val_every == 0:
                metrics = self.validate()

            if self.is_main:
                self._history.append({"epoch": epoch + 1, "train": train_metrics, "val": metrics})
                overall = metrics.get("overall", {}) if metrics else {}
                score = overall.get("chamfer")
                if score is None:
                    score = overall.get("chamfer_l1")
                if score is None and train_metrics:
                    score = train_metrics.get("chamfer")
                is_best = False
                if score is not None and not math.isnan(score):
                    if score < self.best_metric:
                        self.best_metric = score
                        is_best = True
                self.save_checkpoint("last.pt", is_best=is_best)
                if is_best:
                    self.logger.info("new best checkpoint (chamfer=%.4f)", score)
                if (epoch + 1) % max(1, int(self.config.train.checkpoint_every)) == 0:
                    self.save_checkpoint(f"epoch_{epoch + 1:03d}.pt")
                    self._prune_checkpoints()
            if hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
                pass
            if self.distributed:
                # Rank 0 may have spent time validating; keep the ranks in step
                # before the next epoch's collectives.
                torch.distributed.barrier()
        if self.is_main:
            self.save_checkpoint("last.pt")
            self.logger.info("training finished after %d steps", self.global_step)
            self.tb.flush()

    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "epoch": self.epoch,
            # False for checkpoints written inside an epoch; ``epoch_step`` is
            # then the number of batches of ``epoch`` already trained on.
            "epoch_complete": self._epoch_complete,
            "epoch_step": 0 if self._epoch_complete else self.epoch_step,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "config": self.config.to_dict(),
            "run_dir": str(self.run_dir),
        }

    def save_checkpoint(self, filename: str, is_best: bool = False) -> Path:
        path = Path(self.run_dir) / filename
        state = self.state_dict()
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temporary)
        temporary.replace(path)
        if is_best:
            best_path = Path(self.run_dir) / "best.pt"
            best_temporary = best_path.with_suffix(best_path.suffix + ".tmp")
            torch.save(state, best_temporary)
            best_temporary.replace(best_path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            except Exception:  # pragma: no cover - parameter groups may differ
                self.logger.warning("optimizer state could not be restored; starting fresh")
        if self.scaler is not None and checkpoint.get("scaler"):
            try:
                self.scaler.load_state_dict(checkpoint["scaler"])
            except Exception:  # pragma: no cover
                pass
        # Checkpoints written before mid-epoch saving existed have no
        # ``epoch_complete`` key and were always taken at an epoch boundary.
        if checkpoint.get("epoch_complete", True):
            self.epoch = int(checkpoint.get("epoch", -1)) + 1
            self._resume_batches = 0
        else:
            self.epoch = int(checkpoint.get("epoch", 0))
            self._resume_batches = int(checkpoint.get("epoch_step", 0))
        self.global_step = int(checkpoint.get("global_step", 0))
        self.best_metric = float(checkpoint.get("best_metric", math.inf))
        self.logger.info(
            "resumed from %s (epoch %d, batch %d of the epoch, step %d)",
            path, self.epoch, self._resume_batches, self.global_step,
        )

    def _prune_checkpoints(self) -> None:
        keep = int(self.config.train.keep_last)
        if keep <= 0:
            return
        checkpoints = sorted(Path(self.run_dir).glob("epoch_*.pt"))
        for path in checkpoints[:-keep]:
            try:
                path.unlink()
            except OSError:  # pragma: no cover
                pass
