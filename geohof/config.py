"""YAML configuration with dotted CLI overrides.

Every value used by the codebase has a default here, so a config file only
needs to list the values that deviate from the defaults.  A run is fully
described by its resolved config, which is dumped to the run directory.

CLI override syntax::

    python -m geohof.train --config configs/default.yaml train.epochs=1 optim.lr=3e-5

Values are parsed with ``yaml.safe_load`` so ``1``, ``1e-5``, ``true``,
``[1,2]`` and ``null`` all work.
"""
from __future__ import annotations

import copy
import pprint
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import yaml

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
# Paper reference values are marked with [paper]; the remaining knobs are
# engineering choices that do not change the method.
DEFAULTS: Dict[str, Any] = {
    "run": {
        "name": "geohof",
        "out_dir": "runs",
        "seed": 0,
        "deterministic": False,
        # "none" or "ddp".  DDP is normally enabled through torchrun, in which
        # case WORLD_SIZE > 1 is detected automatically.
        "dist": "none",
        "resume": None,
    },
    "data": {
        "name": "manifest",  # manifest | synthetic
        "root": "data",
        "manifest_dir": "manifest",
        "splits": {"train": "train.json", "val": "val.json", "test": "test.json"},
        "image_size": 224,
        "num_views": 24,
        # null -> use every view; a list/tuple -> use those view indices.
        "train_views": None,
        "eval_view": 0,
        "num_workers": 8,
        "prefetch_factor": 4,
        "pin_memory": True,
        "persistent_workers": True,
        # Number of GT surface points used by the Chamfer *training* loss.
        # HOF samples 10,000 surface points per object for training.
        "gt_points": 10000,
        # Number of GT surface points that form the geodesic graph.  The paper
        # builds the graph on "a very dense sampling or a surface
        # triangulation"; 2000 keeps all-pairs Dijkstra ~0.5 s per object.
        "geo_points": 2000,
        "geo_knn": 10,
        # Per-worker LRU of dense geodesic matrices (one per object).
        "geo_cache_size": 8,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "augment": False,
        "synthetic": {
            "num_objects": 32,
            "shapes": ["sphere", "cube", "torus", "cone"],
            "views": 8,
            "normals": True,
        },
    },
    "model": {
        # Canonical sampling domain M.  HOF (Appendix A.2) samples uniformly
        # from the *interior* of the unit sphere ("unit solid sphere"), which is
        # also what Geodesic-HOF states in Section 3.1.
        "domain": "sphere_volume",  # sphere_volume | sphere_surface | cube_surface
        "lifting_dim": 9,  # K; the AAAI Figure 1 caption says 9-dimensional
        "encoder": {
            # The paper only says "a convolutional neural network ... without
            # pre-trained weights" with a 512-d feature.  ResNet-18 is the
            # reimplementation choice (same 512-d output); see docs.
            "arch": "resnet18",
            "pretrained": False,
            "out_dim": 512,
            "freeze": False,
            # BatchNorm with batch size 1 normalises each image by its own
            # statistics in train mode but by running averages in eval mode.
            # Set false to use batch statistics in both modes (removes the
            # train/eval mismatch that the hypernetwork can amplify).
            "bn_track_stats": True,
        },
        "hof": {
            # Recovered Figure 5: 512 -> 128 -> 128 -> 128 -> 128 -> theta.
            "hidden": [128, 128, 128, 128],
            "activation": "relu",
            "dropout": 0.0,
        },
        "mapping": {
            # Four parameter blocks theta_1..theta_4 => 3 hidden layers + output.
            # Widths are not stated in the paper; 128 mirrors the HOF width.
            "hidden": [128, 128, 128],
            "activation": "relu",
            # "fan_in" rescales generated weights by 1/sqrt(fan_in), which
            # keeps activations well behaved; "none" uses raw hypernet output.
            "weight_scaling": "fan_in",
            # Precision of the mapping network.  "fp32" (paper setting) keeps
            # the final 3D coordinates in full precision even when AMP is on;
            # "amp" lets autocast also cover the mapping network.
            "precision": "fp32",
        },
    },
    "loss": {
        "chamfer": {"weight": 1.0, "mode": "l2"},  # [paper] lambda_C = 1.0
        "geodesic": {
            "weight": 0.1,  # [paper] lambda_G = 0.1
            "knn": 3,  # k in Eq. 4-7
            "sigma": 1.0,  # scale inside exp(-sigma * d^2)
            "chunk": 512,  # rows of the pairwise block computed at once
        },
    },
    "optim": {
        "name": "adam",  # [paper] Adam, lr 1e-5
        "lr": 1e-5,
        "weight_decay": 0.0,
        "betas": [0.9, 0.999],
        "grad_clip": None,
        # auto | off | fp16 | bf16
        "amp": "auto",
        "grad_accum": 1,
    },
    "train": {
        "epochs": 5,  # [paper] 5 epochs over 24 views
        # |M| per training step (and |Z| in Eq. 3).  HOF trains with 1000
        # predicted points per step; Geodesic-HOF does not state a number.
        "num_points": 1000,
        "batch_size": 1,  # [paper] batch size 1
        "log_every": 50,
        "val_every": 1,
        "val_objects": 128,
        "val_points": 10000,
        "max_steps": None,
        "checkpoint_every": 1,
        # Also overwrite last.pt every N optimizer steps so that a crash loses
        # minutes instead of a whole epoch (null/0 disables).  ~10 min on a V100.
        "checkpoint_every_steps": 20000,
        "keep_last": 3,
    },
    "eval": {
        "num_points": 100000,  # [paper] sample 100k points
        "num_gt_points": 100000,
        "batch_size": 1,
        "view": 0,
        "chunk": 8192,
        "max_objects": None,
        "normals": {"knn": 30, "space": "geo"},  # geo | euclid | both
        # OccNet/paper convention: Chamfer-L1 averaged over both directions,
        # in units of 1/10 of the bounding box (scale=10).  Use "both" to also
        # report Chamfer-L2 (scale=100).
        "chamfer": {"mode": "l1", "scale": 10.0},
        "geodesic_error": False,
    },
    "apps": {
        "charts": {"k": 20, "num_points": 20000, "tsne": True, "seed": 0},
        "mesh": {
            "charts": 20,
            "steps": 100,  # [paper] 100 gradient steps per object
            "hidden": [128, 128, 128],
            "grid": 32,
            "lr": 1e-3,
        },
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def deep_update(base: Dict[str, Any], updates: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Recursively merge ``updates`` into ``base`` (mutating and returning it)."""
    if not updates:
        return base
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def set_by_path(tree: Dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``tree["a"]["b"] = value`` for ``dotted == "a.b"``."""
    parts = dotted.split(".")
    node = tree
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def parse_override(text: str) -> tuple:
    """Parse ``key.path=value`` into ``("key.path", value)``."""
    if "=" not in text:
        raise ValueError(f"override {text!r} is not of the form key.path=value")
    key, raw = text.split("=", maxsplit=1)
    key = key.strip()
    if not key:
        raise ValueError(f"override {text!r} has an empty key")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ValueError(f"could not parse value {raw!r} in override {text!r}") from exc
    return key, value


class Config:
    """Attribute-style read access with dotted ``get``."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]):
        object.__setattr__(self, "_data", dict(data))

    # -- basic mapping protocol ------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        return Config(value) if isinstance(value, dict) else value

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __getattr__(self, name: str) -> Any:
        # Guard against recursion while unpickling / copying (``_data`` may not
        # be set yet) and keep dunder lookups cheap.
        if name == "_data" or name.startswith("__"):
            raise AttributeError(name)
        data = object.__getattribute__(self, "_data")
        try:
            value = data[name]
        except KeyError as exc:
            raise AttributeError(f"config has no key {name!r}") from exc
        return Config(value) if isinstance(value, dict) else value

    # -- pickling --------------------------------------------------------------
    def __getstate__(self) -> Dict[str, Any]:
        return object.__getattribute__(self, "_data")

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", dict(state))

    def __reduce__(self):
        return (self.__class__, (object.__getattribute__(self, "_data"),))

    def __deepcopy__(self, memo):
        return Config(copy.deepcopy(object.__getattribute__(self, "_data"), memo))

    def __setattr__(self, name: str, value: Any) -> None:  # pragma: no cover
        raise AttributeError("Config is read-only; mutate a dict and reload")

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Config({pprint.pformat(self._data, sort_dicts=False)})"

    # -- convenience -----------------------------------------------------------
    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return Config(node) if isinstance(node, dict) else node

    def require(self, path: str) -> Any:
        value = self.get(path, default=_MISSING)
        if value is _MISSING:
            raise KeyError(f"missing required config key {path!r}")
        return value

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self._data, handle, sort_keys=False, allow_unicode=True)


_MISSING = object()


def load_config(
    path: Optional[str | Path] = None,
    overrides: Sequence[str] = (),
    defaults: Optional[Mapping[str, Any]] = None,
) -> Config:
    """Load defaults, merge ``path`` and apply ``overrides``."""
    data = copy.deepcopy(dict(defaults if defaults is not None else DEFAULTS))
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"config file not found: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"config file {path} must contain a mapping at the top level")
        deep_update(data, loaded)
    for override in overrides:
        key, value = parse_override(override)
        set_by_path(data, key, value)
    return Config(data)


def cli_config(argv: Optional[Sequence[str]] = None) -> Config:
    """Parse ``--config path`` plus ``key=value`` overrides from an argv list."""
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", "-c", default=None)
    known, rest = parser.parse_known_args(argv)
    return load_config(known.config, rest)
