"""Generate a small synthetic dataset in the manifest format.

Useful for a laptop smoke test of the whole pipeline (no ShapeNet download)::

    python scripts/make_synthetic.py --out data/synth --objects 16 --views 8

Produces::

    data/synth/manifest/{train,val,test}.json
    data/synth/images/<split>/<object>/<view>.png
    data/synth/gt/<split>/<object>.npz     # points + normals (100k)

Then::

    python -m geohof.train --config configs/smoke.yaml data.root=data/synth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

if __name__ == "__main__" and not __package__:
    # Direct execution adds scripts/ to sys.path. Resolve geohof from this checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geohof.config import load_config
from geohof.data.synthetic import SyntheticDataset


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--objects", type=int, default=16, help="objects per split")
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--points", type=int, default=100000)
    parser.add_argument("--shapes", default="sphere,cube,torus,cone,cylinder")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    (out / "manifest").mkdir(parents=True, exist_ok=True)

    config = load_config(
        None,
        [
            f"data.image_size={args.image_size}",
            f"data.synthetic.views={args.views}",
            f"data.synthetic.shapes=[{args.shapes}]",
            f"data.geo_points=2000",
            f"run.seed={args.seed}",
            "data.num_workers=0",
        ],
    )

    for split in ("train", "val", "test"):
        dataset = SyntheticDataset(
            config,
            split=split,
            views=list(range(args.views)),
            need_geodesic=False,
            need_normals=True,
            gt_points=int(args.points),
            num_objects=int(args.objects),
        )
        records = []
        for index in range(args.objects):
            payload = dataset._build_object(index)
            object_id = f"{split}_{index:04d}"
            object_dir = out / "images" / split / object_id
            object_dir.mkdir(parents=True, exist_ok=True)
            image_paths = []
            for view in range(args.views):
                from geohof.data.render import render_pointcloud

                image = render_pointcloud(
                    payload["surface_points"],
                    payload["surface_normals"],
                    azimuth=2.0 * np.pi * view / args.views,
                    elevation=0.35 + 0.15 * np.sin(2.0 * np.pi * view / args.views),
                    size=args.image_size,
                )
                path = object_dir / f"{view:03d}.png"
                import PIL.Image

                PIL.Image.fromarray(image).save(path)
                image_paths.append(str(path.relative_to(out)))

            gt_dir = out / "gt" / split
            gt_dir.mkdir(parents=True, exist_ok=True)
            gt_path = gt_dir / f"{object_id}.npz"
            np.savez_compressed(
                gt_path,
                points=payload["surface_points"].astype(np.float32),
                normals=payload["surface_normals"].astype(np.float32),
            )
            records.append(
                {
                    "id": f"{split}/{object_id}",
                    "category": payload["category"],
                    "images": image_paths,
                    "gt": str(gt_path.relative_to(out)),
                    "gt_normals": str(gt_path.relative_to(out)),
                }
            )
            print(f"{split}: {index + 1}/{args.objects} ({payload['category']})")

        with open(out / "manifest" / f"{split}.json", "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=1)

    print(f"\ndataset written to {out}")
    print(f"run: python -m geohof.train --config configs/smoke.yaml data.root={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
