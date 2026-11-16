"""Model construction and shapes."""
from __future__ import annotations

import torch

from geohof.models import GeodesicHOF, MappingNetwork, build_model, sample_domain


def test_mapping_parameter_count_and_shapes():
    mapping = MappingNetwork(in_dim=3, hidden=(8, 8), out_dim=12)
    expected = (8 * 3 + 8) + (8 * 8 + 8) + (12 * 8 + 12)
    assert mapping.param_count == expected

    theta = torch.zeros(2, expected)
    layers = mapping.split_theta(theta)
    assert len(layers) == 3
    assert layers[0][0].shape == (2, 8, 3)


def test_model_forward_and_lifting_dim(tiny_config):
    model = build_model(tiny_config)
    assert isinstance(model, GeodesicHOF)
    assert model.lifting_dim == int(tiny_config.model.lifting_dim)
    assert model.embedding_dim == 3 + model.lifting_dim

    points = sample_domain("sphere_volume", 32, batch_size=2)
    images = torch.randn(2, 3, 48, 48)
    embeddings = model(images, points=points)
    assert embeddings.shape == (2, 32, 3 + model.lifting_dim)

    # Weights are image-conditioned: different images must give different maps.
    embeddings_b = model(images + 1.0, points=points)
    assert not torch.allclose(embeddings, embeddings_b)


def test_predict_chunking_matches_forward(tiny_config):
    model = build_model(tiny_config).eval()
    images = torch.randn(1, 3, 48, 48)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        chunked = model.predict(images, num_points=64, chunk_size=16, generator=generator)
        generator = torch.Generator().manual_seed(0)
        points = sample_domain("sphere_volume", 64, batch_size=1, generator=generator)
        direct = model(images, points=points)
    torch.testing.assert_close(chunked, direct, atol=1e-5, rtol=1e-4)


def test_domains():
    volume = sample_domain("sphere_volume", 256, batch_size=2)
    assert volume.shape == (2, 256, 3)
    assert volume.norm(dim=-1).max() <= 1.0 + 1e-5
    surface = sample_domain("sphere_surface", 64, batch_size=1)
    torch.testing.assert_close(surface.norm(dim=-1), torch.ones(1, 64), atol=1e-5, rtol=0)


def test_parameter_summary_counts(tiny_config):
    summary = build_model(tiny_config).parameter_summary()
    assert summary["encoder"] > 0 and summary["hof"] > 0
    assert summary["theta_dim"] > 0
