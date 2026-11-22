"""Audit manifests before training/evaluation; never changes dataset files."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geohof.data.manifest import load_manifest, validate_geometry

PAPER_COUNTS = {"train": 30661, "val": 4371, "test": 8751}


def audit(root, manifest_dir, *, views=24, min_points=100000, paper_counts=False):
    root, manifest_dir = Path(root).resolve(), Path(manifest_dir).resolve()
    seen_ids, seen_gt, seen_images = {}, {}, {}
    report = {"root": str(root), "manifest_dir": str(manifest_dir), "splits": {}}
    for split in ("train", "val", "test"):
        records = load_manifest(manifest_dir / f"{split}.json")
        if paper_counts and len(records) != PAPER_COUNTS[split]:
            raise ValueError(f"{split}: expected {PAPER_COUNTS[split]} objects, got {len(records)}")
        categories = Counter()
        min_extent, max_extent = float("inf"), 0.0
        for record in records:
            identifier = record["id"]
            if identifier in seen_ids:
                raise ValueError(f"split leakage: {identifier} in {seen_ids[identifier]} and {split}")
            seen_ids[identifier] = split
            gt = (root / record["gt"]).resolve()
            if gt in seen_gt:
                raise ValueError(f"GT reused by multiple objects: {gt}")
            seen_gt[gt] = identifier
            if len(record["images"]) != views:
                raise ValueError(f"{identifier}: expected {views} views, got {len(record['images'])}")
            for relative in record["images"]:
                path = (root / relative).resolve()
                if path in seen_images:
                    raise ValueError(f"image reused by multiple objects: {path}")
                seen_images[path] = identifier
                with Image.open(path) as image:
                    image.verify()
            with np.load(gt) as data:
                points = np.asarray(data["points"], dtype=np.float32)
                normals = np.asarray(data["normals"], dtype=np.float32) if "normals" in data else None
            if normals is None and record.get("gt_normals"):
                with np.load(root / record["gt_normals"]) as data:
                    normals = np.asarray(data["normals"], dtype=np.float32)
            if normals is None:
                raise ValueError(f"{identifier}: missing normals")
            validate_geometry(points, normals, identifier)
            if len(points) < min_points:
                raise ValueError(f"{identifier}: needs >= {min_points} GT points, got {len(points)}")
            extent = float(np.ptp(points, axis=0).max())
            min_extent, max_extent = min(min_extent, extent), max(max_extent, extent)
            # Official OccNet point clouds are float16 and are normalized by the
            # non-watertight bbox, so coordinates sit slightly outside [-0.5, 0.5].
            # On dataset_small_v1.1 the largest absolute coordinate is 0.5532.
            if extent <= 0 or np.abs(points).max() > 0.60:
                raise ValueError(f"{identifier}: expected non-degenerate geometry inside the normalized unit cube")
            categories[record["category"]] += 1
        if paper_counts and len(categories) != 13:
            raise ValueError(f"{split}: expected 13 categories, got {len(categories)}")
        report["splits"][split] = {
            "objects": len(records), "categories": dict(sorted(categories.items())),
            "views_per_object": views, "bbox_max_edge_range": [min_extent, max_extent],
        }
    report["status"] = "passed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--views", type=int, default=24)
    parser.add_argument("--min-points", type=int, default=100000)
    parser.add_argument("--paper-counts", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.views < 1 or args.min_points < 1:
        parser.error("views and min-points must be positive")
    report = audit(args.root, args.manifest_dir, views=args.views,
                   min_points=args.min_points, paper_counts=args.paper_counts)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
