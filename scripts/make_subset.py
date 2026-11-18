"""Package a small, portable subset of the dataset for local diagnosis.

The full OccNet ShapeNet is 73 GB; to debug a server checkpoint on a laptop you
only need a few dozen objects.  This script copies the selected objects' images
and ``pointcloud.npz`` and writes self-contained manifests::

    python scripts/make_subset.py \
        --source /root/autodl-tmp/data/ShapeNet \
        --manifest-dir /root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
        --out /root/geohof_subset --val 16 --train 64 --views 0

    tar -czf geohof_subset.tgz -C /root geohof_subset

Then copy ``geohof_subset.tgz`` and ``runs/geohof/last.pt`` locally and run::

    python scripts/diagnose_run.py --checkpoint last.pt --split val \
        --num-objects 16 --recalibrate-bn 64 \
        data.root=geohof_subset data.manifest_dir=geohof_subset/manifest
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="dataset root the manifests refer to")
    parser.add_argument("--manifest-dir", required=True, help="directory with train/val/test.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--val", type=int, default=16, help="number of val objects")
    parser.add_argument("--train", type=int, default=64, help="number of train objects (for BN recalibration)")
    parser.add_argument("--test", type=int, default=0, help="number of test objects (optional)")
    parser.add_argument("--views", default="0", help="comma-separated view indices to copy")
    parser.add_argument("--categories", default=None, help="comma-separated category ids")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def load_records(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def copy_records(
    records: List[Dict],
    count: int,
    source: Path,
    out: Path,
    views: Sequence[int],
    categories: Optional[set],
    rng: np.random.Generator,
) -> List[Dict]:
    if categories:
        records = [record for record in records if str(record.get("category")) in categories]
    if count >= len(records):
        selected = list(records)
    else:
        selected = [records[i] for i in rng.choice(len(records), size=count, replace=False)]

    output: List[Dict] = []
    for record in selected:
        object_id = str(record["id"])
        category = str(record.get("category", object_id.split("/")[0]))
        model = object_id.split("/")[-1]
        image_rel = Path("images") / category / model
        gt_rel = Path("gt") / category / f"{model}.npz"
        image_dir = out / image_rel
        image_dir.mkdir(parents=True, exist_ok=True)
        (out / gt_rel).parent.mkdir(parents=True, exist_ok=True)

        images = []
        for view in views:
            source_image = source / record["images"][int(view)]
            destination = image_dir / f"{int(view):03d}{source_image.suffix}"
            if not destination.exists():
                shutil.copy2(source_image, destination)
            images.append((image_rel / destination.name).as_posix())

        gt_source = source / record["gt"]
        gt_destination = out / gt_rel
        if not gt_destination.exists():
            shutil.copy2(gt_source, gt_destination)

        output.append(
            {
                "id": object_id,
                "category": category,
                "images": images,
                "gt": gt_rel.as_posix(),
                "gt_normals": gt_rel.as_posix(),
            }
        )
    return output


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    source = Path(args.source).expanduser().resolve()
    manifest_dir = Path(args.manifest_dir).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    views = [int(view) for view in args.views.split(",") if view.strip() != ""]
    categories = set(args.categories.split(",")) if args.categories else None
    rng = np.random.default_rng(args.seed)
    (out / "manifest").mkdir(parents=True, exist_ok=True)

    summary = {}
    for split, count in (("train", args.train), ("val", args.val), ("test", args.test)):
        if count <= 0:
            continue
        records = load_records(manifest_dir / f"{split}.json")
        subset = copy_records(records, count, source, out, views, categories, rng)
        with open(out / "manifest" / f"{split}.json", "w", encoding="utf-8") as handle:
            json.dump(subset, handle, indent=1)
        summary[split] = len(subset)
        print(f"{split}: copied {len(subset)} objects")

    total = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    print(f"\nsubset written to {out} ({total / 2**20:.1f} MiB)")
    print("copy this folder plus the checkpoint, then run:")
    print(
        f"  python scripts/diagnose_run.py --checkpoint last.pt --split val --num-objects 16 "
        f"--recalibrate-bn {min(args.train, 64)} data.root={out} data.manifest_dir={out / 'manifest'}"
    )
    print(f"  python -m geohof.evaluate --checkpoint last.pt --split val --max-objects 16 "
          f"--num-points 20000 --bn-batch-stats data.root={out} data.manifest_dir={out / 'manifest'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
