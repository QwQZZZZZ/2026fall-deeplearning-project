"""Geodesic-HOF: an unofficial reproduction of

    "Geodesic-HOF: 3D Reconstruction Without Cutting Corners"
    Wang, Mitchell, Isler, Lee. AAAI 2021.  arXiv:2006.07981

The package is organised as a small research codebase:

``geohof.models``   image encoder + Higher-Order Function (HOF) + mapping network
``geohof.data``     ShapeNet/OccNet manifests, synthetic data, geodesic graphs
``geohof.losses``   Chamfer loss and the soft geodesic loss (paper Eq. 1-7)
``geohof.metrics``  Chamfer distance and normal-consistency evaluation
``geohof.engine``   training / evaluation loop (AMP, DDP, checkpointing)
``geohof.apps``     chart decomposition and chart-based mesh reconstruction
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
