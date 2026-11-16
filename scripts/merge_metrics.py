"""Merge per-shard evaluation results into one report.

Large test-set evaluations are usually split across processes/GPUs with
``geohof.evaluate --shard i --num-shards N``.  This script combines the
resulting JSON files into a single overall/category report::

    python scripts/merge_metrics.py --inputs outputs/shard_*.json --output outputs/test_all.json

Merging is exact: per-category means are re-weighted by each shard's category
counts, and the overall mean is re-weighted by the object counts.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", required=True, help="shard JSON files (globs allowed)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv", default=None)
    return parser.parse_args(argv)


def expand_inputs(patterns: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches and Path(pattern).is_file():
            matches = [pattern]
        paths.extend(Path(match) for match in matches)
    unique = []
    seen = set()
    for path in paths:
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        unique.append(path)
    return unique


def merge(metrics_list: Sequence[Dict]) -> Dict:
    total_objects = 0
    metric_sums: Dict[str, float] = defaultdict(float)
    category_sums: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    category_counts: Dict[str, int] = defaultdict(int)

    for metrics in metrics_list:
        counts = metrics.get("per_category_counts")
        overall = metrics.get("overall", {})
        if counts is None:  # older files: fall back to object count
            category = next(iter(metrics.get("per_category", {})), "")
            counts = {category: metrics.get("num_objects", 0)} if category else {}
        objects = metrics.get("num_objects", sum(counts.values()))
        total_objects += int(objects)
        for key, value in overall.items():
            metric_sums[key] += float(value) * int(objects)

        per_category = metrics.get("per_category", {})
        for category, values in per_category.items():
            count = int(counts.get(category, 0))
            if count == 0:
                continue
            category_counts[category] += count
            for key, value in values.items():
                category_sums[category][key] += float(value) * count

    overall = {key: total / total_objects for key, total in metric_sums.items()} if total_objects else {}
    per_category = {
        category: {key: total / category_counts[category] for key, total in values.items()}
        for category, values in category_sums.items()
    }
    category_mean = {}
    if per_category:
        keys = sorted(overall)
        for key in keys:
            values = [metrics.get(key) for metrics in per_category.values() if metrics.get(key) is not None]
            category_mean[key] = float(sum(values) / len(values)) if values else float("nan")
    return {
        "overall": overall,
        "category_mean": category_mean,
        "per_category": per_category,
        "per_category_counts": dict(category_counts),
        "num_objects": total_objects,
        "num_shards": len(metrics_list),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    paths = expand_inputs(args.inputs)
    if not paths:
        raise FileNotFoundError(f"no input files matched {args.inputs}")
    metrics_list = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            metrics_list.append(json.load(handle))
    merged = merge(metrics_list)
    merged["sources"] = [str(path) for path in paths]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(merged, handle, indent=2)

    csv_path = Path(args.csv) if args.csv else output.with_suffix(".csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        keys = sorted(merged["overall"])
        writer.writerow(["category", *keys])
        writer.writerow(["mean", *[f"{merged['overall'][key]:.6f}" for key in keys]])
        writer.writerow(["mean-of-classes", *[f"{merged['category_mean'].get(key, float('nan')):.6f}" for key in keys]])
        for category, values in sorted(merged["per_category"].items()):
            writer.writerow([category, *[f"{values.get(key, float('nan')):.6f}" for key in keys]])

    print(f"merged {len(paths)} shard(s), {merged['num_objects']} objects")
    for key, value in sorted(merged["overall"].items()):
        print(f"  {key:20s} {value:.6f}")
    print(f"wrote {output} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
