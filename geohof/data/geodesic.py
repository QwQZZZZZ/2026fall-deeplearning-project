"""Geodesic distances on the ground-truth surface samples.

The paper (Section *Geodesic loss*) builds a nearest-neighbour graph
``G = (V, A)`` on a dense set of ground-truth samples ``X*`` and defines
``D(v_i, v_j)`` as the length of the shortest path computed with Dijkstra's
algorithm.  Edge weights are the Euclidean distances between neighbouring
samples, so shortest paths approximate surface geodesics; with a dense enough
sampling the approximation error is small (the classic Isomap construction).

This module implements exactly that construction with SciPy:

* :func:`build_knn_graph` builds a symmetric k-NN graph (increasing ``k`` until
  the graph is connected, as disconnected graphs would give infinite
  distances).
* :func:`geodesic_matrix` runs all-pairs Dijkstra and returns an ``(n, n)``
  ``float32`` matrix.
* :class:`GeodesicCache` memoises the dense matrix per object, because all 24
  views of an object share the same geometry.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def build_knn_graph(
    points: np.ndarray,
    k: int = 10,
    max_k: int = 64,
    symmetrize: str = "max",
) -> csr_matrix:
    """Symmetric k-NN graph over ``points`` with Euclidean edge weights.

    Parameters
    ----------
    points : (n, 3) float array
    k : number of neighbours before doubling until connected.
    max_k : upper bound when growing ``k``.
    symmetrize : ``"max"`` keeps the larger of the two directed edge weights
        (a conservative over-estimate of the local distance); ``"min"`` keeps
        the shorter one.

    Returns
    -------
    ``scipy.sparse.csr_matrix`` of shape ``(n, n)`` with zero diagonal.
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    n = points.shape[0]
    if n < 2:
        raise ValueError("need at least two points to build a geodesic graph")
    tree = cKDTree(points)

    k_eff = min(int(k), n - 1)
    graph = None
    while True:
        dists, idx = tree.query(points, k=k_eff + 1)  # includes self
        if dists.ndim == 1:  # n == 2
            dists, idx = dists[:, None], idx[:, None]
        rows = np.repeat(np.arange(n), k_eff)
        cols = idx[:, 1:].reshape(-1)
        weights = dists[:, 1:].reshape(-1)
        graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
        if symmetrize == "max":
            graph = graph.maximum(graph.T)
        elif symmetrize == "min":
            graph_t = csr_matrix((weights, (cols, rows)), shape=(n, n))
            graph = graph.minimum(graph_t)
        else:  # pragma: no cover - validated by caller
            raise ValueError(f"unknown symmetrize mode {symmetrize!r}")

        n_components, _ = connected_components(graph, directed=False)
        if n_components == 1 or k_eff >= min(max_k, n - 1):
            break
        k_eff = min(k_eff * 2, max_k, n - 1)

    if n_components > 1:  # pragma: no cover - very degenerate inputs only
        graph = _connect_components(graph, points)
    return graph


def _connect_components(graph: csr_matrix, points: np.ndarray) -> csr_matrix:
    """Join disconnected components with their closest pair of points."""
    n_components, labels = connected_components(graph, directed=False)
    if n_components == 1:
        return graph

    coo = graph.tocoo()
    rows, cols, weights = list(coo.row), list(coo.col), list(coo.data)
    groups = {label: np.flatnonzero(labels == label) for label in range(n_components)}
    # Merge components from largest to smallest, each time adding the shortest
    # edge linking it to a component already in the connected set.
    order = sorted(groups, key=lambda label: len(groups[label]), reverse=True)
    connected = [order[0]]
    for label in order[1:]:
        members = groups[label]
        best = (np.inf, None, None)
        for other in connected:
            others = groups[other]
            dists, indices = cKDTree(points[others]).query(points[members], k=1)
            nearest = int(np.argmin(dists))
            if dists[nearest] < best[0]:
                best = (float(dists[nearest]), int(members[nearest]),
                        int(others[int(indices[nearest])]))
        if best[1] is None:  # pragma: no cover - defensive
            continue
        rows.extend([best[1], best[2]])
        cols.extend([best[2], best[1]])
        weights.extend([best[0], best[0]])
        connected.append(label)
    return csr_matrix((weights, (rows, cols)), shape=(points.shape[0],) * 2)


def geodesic_matrix(graph: csr_matrix) -> np.ndarray:
    """All-pairs shortest-path distances (``float32``, symmetric, zero diagonal)."""
    dense = dijkstra(graph, directed=False)
    dense = np.asarray(dense, dtype=np.float32)
    # Numerical symmetry for undirected graphs.
    dense = np.minimum(dense, dense.T)
    if not np.all(np.isfinite(dense)):  # pragma: no cover - defensive
        finite = dense[np.isfinite(dense)]
        fill = float(finite.max()) * 2.0 if finite.size else 1.0
        dense = np.where(np.isfinite(dense), dense, fill).astype(np.float32)
    return np.ascontiguousarray(dense)


def all_pairs_geodesic(points: np.ndarray, k: int = 10) -> np.ndarray:
    """Convenience wrapper: k-NN graph + Dijkstra."""
    return geodesic_matrix(build_knn_graph(points, k=k))


class GeodesicCache:
    """LRU cache of dense geodesic matrices, keyed by object id.

    A dense matrix costs ``4 * n^2`` bytes (16 MB at n=2000).  Because the
    training sampler visits all views of an object consecutively, a small cache
    (default 4-8 objects) already yields a ~24x hit rate.
    """

    def __init__(self, k: int = 10, max_items: int = 8, share_memory: bool = True):
        self.k = int(k)
        self.max_items = max(1, int(max_items))
        self.share_memory = share_memory
        self._items: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: str, points: np.ndarray) -> torch.Tensor:
        cached = self._items.get(key)
        if cached is not None:
            self._items.move_to_end(key)
            self.hits += 1
            return cached
        self.misses += 1
        dense = all_pairs_geodesic(points, k=self.k)
        tensor = torch.from_numpy(dense)
        if self.share_memory:
            # Lets DataLoader workers hand the matrix to the main process
            # without copying the 4*n^2 bytes on every item.
            tensor.share_memory_()
        self._items[key] = tensor
        if len(self._items) > self.max_items:
            self._items.popitem(last=False)
        return tensor

    def clear(self) -> None:
        self._items.clear()
