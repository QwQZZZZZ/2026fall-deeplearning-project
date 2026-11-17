"""Evaluation loop: Chamfer distance and normal consistency (paper Tables 1-2).

For every object the model is conditioned on a single view, a dense point cloud
is sampled from the canonical domain (100k points by default, as in the paper)
and the two metrics are computed against the ground-truth surface samples.
Results are aggregated overall and per category.
"""
from __future__ import annotations

import time
import math
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, Optional

import torch

from ..config import Config
from ..metrics.chamfer import ChamferMetric
from ..metrics.normals import estimate_normals, normal_consistency
from ..utils.logging import setup_logger
from ..utils.misc import stable_seed_from_string
from .common import GeoCache, move_batch

__all__ = ["Evaluator", "MetricAccumulator"]


class MetricAccumulator:
    """Weighted mean of scalar metrics, overall and per category."""

    def __init__(self) -> None:
        self.sums: Dict[str, float] = defaultdict(float)
        self.count = 0
        self.category_sums: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.category_counts: Counter = Counter()

    def update(self, values: Dict[str, float], category: Optional[str] = None) -> None:
        if not values or any(value is None or not math.isfinite(float(value)) for value in values.values()):
            raise ValueError("evaluation produced missing or non-finite metrics")
        if self.count and set(values) != set(self.sums):
            raise ValueError("metric keys changed during evaluation")
        for key, value in values.items():
            self.sums[key] += float(value)
            if category is not None:
                self.category_sums[category][key] += float(value)
        self.count += 1
        if category is not None:
            self.category_counts[category] += 1

    def summary(self) -> Dict[str, Any]:
        overall = {
            key: self.sums[key] / self.count for key in self.sums
        } if self.count else {}
        per_category = {
            category: {
                key: total / self.category_counts[category]
                for key, total in self.category_sums[category].items()
            }
            for category in self.category_sums
        }
        return {
            "overall": overall,
            "per_category": per_category,
            # counts let several evaluation shards be merged exactly
            "per_category_counts": dict(self.category_counts),
            "num_objects": self.count,
        }


class Evaluator:
    """Runs the metric protocol over a dataloader."""

    def __init__(self, config: Config, model: torch.nn.Module, device: torch.device, logger=None):
        self.config = config
        self.model = model
        self.device = device
        self.logger = logger or setup_logger("geohof.eval")
        mode = str(config.eval.chamfer.mode).lower()
        if mode in ("both", "all"):
            self.chamfer_metrics = {"chamfer_l1": ChamferMetric(mode="l1", scale=10.0),
                                    "chamfer_l2": ChamferMetric(mode="l2", scale=100.0)}
        elif mode in ("l1", "l2"):
            self.chamfer_metrics = {
                "chamfer": ChamferMetric(mode=mode, scale=float(config.eval.chamfer.scale))
            }
        else:
            raise ValueError(f"eval.chamfer.mode must be l1, l2 or both, got {mode!r}")
        self.normals_knn = int(config.eval.normals.knn)
        spaces = str(config.eval.normals.space).lower()
        self.normal_spaces = ["geo", "euclid"] if spaces in ("both", "all") else [spaces]
        self.geo_cache = GeoCache(capacity=2)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def run(
        self,
        loader: Iterable[Dict[str, Any]],
        num_points: Optional[int] = None,
        max_objects: Optional[int] = None,
        compute_normals: bool = True,
        log_every: int = 0,
    ) -> Dict[str, Any]:
        num_points = int(num_points if num_points is not None else self.config.eval.num_points)
        max_objects = max_objects if max_objects is not None else self.config.eval.max_objects
        self.model.eval()
        accumulator = MetricAccumulator()
        started = time.time()
        processed = 0
        evaluated_items = []
        seen = set()
        if num_points < 1 or (max_objects is not None and int(max_objects) < 1):
            raise ValueError("num_points and max_objects must be positive")

        for batch in loader:
            batch = move_batch(batch, self.device)
            images = batch["image"]
            categories = batch.get("categories")

            for index in range(images.shape[0]):
                identifier = str(batch["ids"][index])
                view = int(batch["views"][index])
                identity = (identifier, view)
                if identity in seen:
                    raise ValueError(f"duplicate evaluation item: {identity}")
                seen.add(identity)
                # Seed each object/view independently of batching, workers and shards.
                generator = torch.Generator(device=self.device)
                generator.manual_seed(stable_seed_from_string(
                    f"{self.config.run.seed}:{identifier}:{view}"
                ))
                z = self.model.predict(
                    images[index:index + 1], num_points=num_points,
                    chunk_size=int(self.config.eval.chunk), generator=generator,
                )[0]
                category = categories[index] if categories else None
                evaluated_items.append({"id": identifier, "view": view, "category": category})
                predicted_points = z[:, :3]
                gt_points = batch["points"][index]
                values = {
                    key: metric(predicted_points, gt_points)["scaled"]
                    for key, metric in self.chamfer_metrics.items()
                }

                if compute_normals and (batch.get("normals") is None or not batch["normals"].numel()):
                    raise ValueError(f"{identifier}: normal evaluation requires GT normals")
                if compute_normals:
                    gt_normals = batch["normals"][index]
                    for space in self.normal_spaces:
                        normals = estimate_normals(
                            predicted_points,
                            embeddings=z if space == "geo" else None,
                            knn=self.normals_knn,
                            space=space,
                        )
                        key = "normal" if len(self.normal_spaces) == 1 else f"normal_{space}"
                        values[key] = normal_consistency(
                            predicted_points, normals, gt_points, gt_normals
                        )
                accumulator.update(values, category)
                processed += 1

                if log_every and processed % log_every == 0:
                    self.logger.info(
                        "evaluated %d objects (%.2f s/object)",
                        processed,
                        (time.time() - started) / processed,
                    )
                if max_objects is not None and processed >= int(max_objects):
                    break
            if max_objects is not None and processed >= int(max_objects):
                break

        summary = accumulator.summary()
        summary["evaluated_items"] = evaluated_items
        summary["seconds"] = time.time() - started
        return summary
