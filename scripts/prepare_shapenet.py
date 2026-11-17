"""Build training manifests from the Occupancy Networks preprocessed ShapeNet.

Dataset
-------
Download (~73.4 GB, 43,783 objects)::

    wget https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip
    unzip dataset_small_v1.1.zip          # creates ShapeNet/

Layout produced by that archive::

    ShapeNet/metadata.yaml
    ShapeNet/<category_id>/{train,val,test}.lst     # one model_id per line
    ShapeNet/<category_id>/<model_id>/img_choy2016/{000..023}.jpg   # 137x137 RGB
    ShapeNet/<category_id>/<model_id>/img_choy2016/cameras.npz
    ShapeNet/<category_id>/<model_id>/pointcloud.npz  # points (100k,3), normals (100k,3)
    ShapeNet/<category_id>/<model_id>/points.npz      # occupancy samples (not used here)
    ShapeNet/<category_id>/<model_id>/model.binvox

This matches the data used in the Geodesic-HOF paper (30,661 / 4,371 / 8,751
objects over 13 categories).

The script writes ``<out>/manifest/{train,val,test}.json``.  Paths inside the
manifest are relative to ``--source`` so the manifest stays valid if the
dataset is mounted elsewhere; use ``data.root=<source>`` when training.

Examples
--------
    python scripts/prepare_shapenet.py --source /data/ShapeNet --out /data/ShapeNet/geohof_meta
    python -m geohof.train --config configs/paper.yaml \
        data.root=/data/ShapeNet data.manifest_dir=/data/ShapeNet/geohof_meta/manifest

    # quick subset
    python scripts/prepare_shapenet.py --source /data/ShapeNet --out /data/meta_mini \
        --categories 02691156,03001627 --max-models 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SPLIT_FILES = {"train": "train.lst", "val": "val.lst", "test": "test.lst"}
VIEW_DIR = "img_choy2016"
POINTCLOUD = "pointcloud.npz"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, help="ShapeNet root (category folders)")
    parser.add_argument("--out", required=True, help="output root for manifests")
    parser.add_argument("--views", type=int, default=24, help="views per object (24)")
    parser.add_argument("--categories", default=None, help="comma-separated category ids")
    parser.add_argument("--max-models", type=int, default=None, help="cap per split (debug)")
    parser.add_argument("--splits-json", default=None,
                        help="optional JSON split file instead of the .lst files")
    parser.add_argument("--allow-missing-views", action="store_true",
                        help="keep objects with fewer than --views images")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def read_list_file(path: Path) -> List[str]:
    """Read an OccNet ``.lst`` file (one id per line, no trailing newline)."""
    text = path.read_text(encoding="utf-8")
    return [line.strip() for line in text.split("\n") if line.strip()]


def load_json_splits(path: str | Path) -> Dict[str, List[str]]:
    """Convert a JSON split file into ``{split: ["category/model", ...]}``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    output: Dict[str, List[str]] = {}
    if all(isinstance(value, dict) for value in raw.values()) and any(
        key in raw for key in ("train", "val", "test", "validation")
    ):
        for split, categories in raw.items():
            bucket = "val" if split in ("validation", "valid") else split
            for category, models in categories.items():
                output.setdefault(bucket, []).extend(
                    f"{category}/{model}" for model in models
                )
    elif all(isinstance(value, list) for value in raw.values()):
        for split, identifiers in raw.items():
            bucket = "val" if split in ("validation", "valid") else split
            output.setdefault(bucket, []).extend(str(identifier) for identifier in identifiers)
    else:
        raise ValueError(f"unsupported split file layout: {path}")
    return output


def discover_categories(source: Path, requested: Optional[set]) -> List[str]:
    categories = []
    for directory in sorted(source.iterdir()):
        if not directory.is_dir():
            continue
        if requested and directory.name not in requested:
            continue
        if any((directory / name).is_file() for name in SPLIT_FILES.values()):
            categories.append(directory.name)
    return categories


def build_record(source: Path, category: str, model: str, views: int, lenient: bool) -> Optional[Dict]:
    model_dir = source / category / model
    view_dir = model_dir / VIEW_DIR
    pointcloud = model_dir / POINTCLOUD
    if not view_dir.is_dir() or not pointcloud.is_file():
        return None
    by_view = {}
    for path in view_dir.iterdir():
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png") or not path.stem.isdigit():
            continue
        index = int(path.stem)
        if index in by_view:
            raise ValueError(f"duplicate view {index}: {view_dir}")
        by_view[index] = path
    missing = [index for index in range(views) if index not in by_view]
    if missing and not lenient:
        return None
    count = next((i for i in range(views) if i not in by_view), views)
    if lenient and any(i > count and i < views for i in by_view):
        raise ValueError(f"non-contiguous views in {view_dir}; refusing to relabel views")
    images = [by_view[index] for index in range(count)]
    if not images:
        return None
    return {
        "id": f"{category}/{model}",
        "category": category,
        "images": [path.relative_to(source).as_posix() for path in images],
        "gt": pointcloud.relative_to(source).as_posix(),
        # pointcloud.npz contains the GT normals (float16, per-face), so the
        # same file is reused for normal-consistency evaluation.
        "gt_normals": pointcloud.relative_to(source).as_posix(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    source = Path(args.source).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"source not found: {source}")
    requested = {item.strip() for item in args.categories.split(",")} if args.categories else None

    if args.views < 1 or (args.max_models is not None and args.max_models < 1):
        raise ValueError("views and max-models must be positive")
    categories = discover_categories(source, requested)
    if not categories and not args.splits_json:
        raise RuntimeError(
            f"no category folders with {list(SPLIT_FILES.values())} found under {source}"
        )

    # ------------------------------------------------------------- splits
    split_membership: Dict[str, Dict[str, List[str]]] = {"train": {}, "val": {}, "test": {}}
    if args.splits_json:
        json_splits = load_json_splits(args.splits_json)
        for split, identifiers in json_splits.items():
            if split not in split_membership:
                continue
            for identifier in identifiers:
                category, sep, model = identifier.partition("/")
                if not sep or not category or not model or "/" in model or model in (".", "..") or category in (".", ".."):
                    raise ValueError(f"invalid split identifier: {identifier!r}")
                if requested and category not in requested:
                    continue
                split_membership[split].setdefault(category, []).append(model)
    else:
        for category in categories:
            category_dir = source / category
            for split, filename in SPLIT_FILES.items():
                path = category_dir / filename
                if path.is_file():
                    split_membership[split][category] = read_list_file(path)
                else:
                    print(f"warning: {path} missing", file=sys.stderr)

    # Reject duplicate identities and split leakage before writing any files.
    seen = {}
    for split, members in split_membership.items():
        for category, models in members.items():
            for model in models:
                identifier = f"{category}/{model}"
                if identifier in seen:
                    raise ValueError(f"duplicate/split leakage: {identifier} in {seen[identifier]} and {split}")
                seen[identifier] = split
    categories = sorted({c for members in split_membership.values() for c in members})
    # ------------------------------------------------------------ records
    counts = {}
    for split in ("train", "val", "test"):
        records: List[Dict] = []
        for category in sorted(split_membership[split]):
            models = split_membership[split][category]
            if args.max_models is not None:
                models = models[: args.max_models]
            missing = 0
            for model in models:
                record = build_record(source, category, model, args.views, args.allow_missing_views)
                if record is None:
                    missing += 1
                    continue
                records.append(record)
            if missing:
                print(f"warning: {category}/{split}: skipped {missing} incomplete objects",
                      file=sys.stderr)
        counts[split] = len(records)

        manifest_dir = out / "manifest"
        path = manifest_dir / f"{split}.json"
        if not args.dry_run:
            manifest_dir.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(records, handle)
        print(f"{split}: {len(records)} objects -> {path}")

    total = sum(counts.values())
    print(f"\ntotal: {total} objects over {len(categories)} categories")
    if total == 0:
        raise RuntimeError("no records were written; check --source and the split files")
    print("\nrun training with:")
    print(
        "  python -m geohof.train --config configs/paper.yaml "
        f"data.root={source} data.manifest_dir={out / 'manifest'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
