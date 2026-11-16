"""Geodesic graph construction and shortest paths."""
from __future__ import annotations

import numpy as np
import pytest

from geohof.data.geodesic import build_knn_graph, geodesic_matrix


def test_path_graph_distances():
    """Points on a line: graph distance must equal the Euclidean distance."""
    points = np.stack([np.linspace(0, 1, 50), np.zeros(50), np.zeros(50)], axis=1)
    graph = build_knn_graph(points, k=2)
    dense = geodesic_matrix(graph)
    expected = np.abs(points[:, None, 0] - points[None, :, 0])
    np.testing.assert_allclose(dense, expected, atol=1e-5)
    np.testing.assert_allclose(np.diag(dense), 0.0, atol=1e-6)
    np.testing.assert_allclose(dense, dense.T, atol=1e-6)


def test_disconnected_components_are_joined():
    rng = np.random.default_rng(0)
    first = rng.normal(size=(40, 3)) * 0.1
    second = rng.normal(size=(40, 3)) * 0.1 + 10.0  # far away
    points = np.concatenate([first, second])
    graph = build_knn_graph(points, k=3)
    dense = geodesic_matrix(graph)
    assert np.all(np.isfinite(dense))
    assert np.isfinite(dense[0, -1])
    # the only bridge is the closest pair between the blobs
    assert dense[0, -1] >= 9.0


def test_sphere_geodesics_approximate_great_circles():
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(1200, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    dense = geodesic_matrix(build_knn_graph(directions, k=10))

    indices = rng.integers(0, len(directions), size=(30, 2))
    numeric = dense[indices[:, 0], indices[:, 1]]
    cosine = np.clip((directions[indices[:, 0]] * directions[indices[:, 1]]).sum(1), -1, 1)
    exact = np.arccos(cosine)
    relative = np.abs(numeric - exact) / np.maximum(exact, 1e-6)
    assert np.median(relative) < 0.05
