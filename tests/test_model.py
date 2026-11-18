"""Model construction and shapes."""
from __future__ import annotations

import torch
import pytest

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


def test_mapping_precision_option(tiny_config):
    config = tiny_config.to_dict()
    config["model"]["mapping"]["precision"] = "fp32"
    from geohof.config import Config

    model = build_model(Config(config))
    assert model.mapping_precision == "fp32"
    embeddings = model(torch.randn(1, 3, 48, 48), num_points=16)
    assert embeddings.shape == (1, 16, 3 + model.lifting_dim)

    config["model"]["mapping"]["precision"] = "amp"
    model = build_model(Config(config))
    assert model.mapping_precision == "amp"

    config["model"]["mapping"]["precision"] = "bogus"
    with pytest.raises(ValueError):
        build_model(Config(config))


def test_bn_track_stats_option(tiny_config):
    config = tiny_config.to_dict()
    config["model"]["encoder"]["bn_track_stats"] = False
    from geohof.config import Config

    model = build_model(Config(config))
    norm_layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert norm_layers and all(not m.track_running_stats for m in norm_layers)

    images = torch.randn(1, 3, 48, 48)
    points = sample_domain("sphere_volume", 8, batch_size=1)
    model.eval()
    with torch.no_grad():
        eval_output = model(images, points=points)
    model.train()
    with torch.no_grad():
        train_output = model(images, points=points)
    # With batch statistics in both modes there is no train/eval gap.
    torch.testing.assert_close(eval_output, train_output, atol=0.0, rtol=0.0)


def test_use_batch_norm_stats_makes_modes_consistent(tiny_config):
    from geohof.utils.misc import use_batch_norm_stats

    model = build_model(tiny_config)
    layers = use_batch_norm_stats(model)
    assert layers > 0
    images = torch.randn(1, 3, 48, 48)
    points = sample_domain("sphere_volume", 8, batch_size=1)
    model.eval()
    with torch.no_grad():
        eval_output = model(images, points=points)
    model.train()
    with torch.no_grad():
        train_output = model(images, points=points)
    torch.testing.assert_close(eval_output, train_output, atol=0.0, rtol=0.0)


def test_parameter_summary_counts(tiny_config):
    summary = build_model(tiny_config).parameter_summary()
    assert summary["encoder"] > 0 and summary["hof"] > 0
    assert summary["theta_dim"] > 0
