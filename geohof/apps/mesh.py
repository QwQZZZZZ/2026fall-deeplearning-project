"""Chart-based mesh reconstruction (paper Section 5.2, Figure 4, Table 3).

Pipeline:

1. sample a dense embedding ``Z`` from a single image;
2. cluster the ``K`` geodesic lifting coordinates into ``C`` charts
   (20 in the paper);
3. fit one small MLP per chart, mapping a canonical unit square to the chart's
   predicted 3D points, by minimising Chamfer distance to *the network's own
   prediction* (no ground truth is used, as in the paper);
4. triangulate each chart on a regular uv-grid and concatenate the charts.

CLI::

    python -m geohof.apps.mesh --checkpoint runs/geohof/best.pt \
        --split test --object 0 --output outputs/mesh
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..config import load_config
from ..data import build_dataset
from ..losses.chamfer import chamfer_distance
from ..metrics.normals import normal_consistency
from ..models import build_model
from ..utils.misc import resolve_device, set_seed


@dataclass
class ChartMesh:
    vertices: np.ndarray
    faces: np.ndarray


class ChartMLP(nn.Module):
    """``f: R^2 -> R^3`` mapping a unit-square chart to a surface patch."""

    def __init__(self, hidden: Sequence[int] = (128, 128, 128), out_dim: int = 3):
        super().__init__()
        layers: List[nn.Module] = []
        current = 2
        for width in hidden:
            layers.extend([nn.Linear(current, int(width)), nn.ReLU(inplace=True)])
            current = int(width)
        layers.append(nn.Linear(current, out_dim))
        self.net = nn.Sequential(*layers)
        self._init()

    def _init(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        return self.net(uv)


def cluster_charts(
    embeddings: torch.Tensor, num_charts: int, lifting_dim: int, seed: int = 0
) -> np.ndarray:
    from sklearn.cluster import KMeans

    lifting = embeddings[:, 3:3 + lifting_dim].detach().cpu().numpy()
    model = KMeans(n_clusters=int(num_charts), random_state=int(seed), n_init=10)
    return model.fit_predict(lifting)


def fit_chart(
    points: torch.Tensor,
    steps: int,
    grid: int,
    hidden: Sequence[int],
    lr: float,
    device: torch.device,
    seed: int = 0,
) -> Tuple[ChartMLP, float]:
    """Fit one chart MLP to ``points`` with Chamfer distance supervision."""
    torch.manual_seed(seed)
    network = ChartMLP(hidden=hidden).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=float(lr))
    uv = torch.rand(1024, 2, device=device) * 2.0 - 1.0
    target = points.to(device).float()
    loss_value = float("nan")
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        predicted = network(uv)
        loss = chamfer_distance(predicted, target, mode="l2")
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach())
    network.eval()
    return network, loss_value


@torch.no_grad()
def triangulate_chart(network: ChartMLP, grid: int, device: torch.device) -> ChartMesh:
    """Evaluate the chart on a ``grid x grid`` uv lattice and build triangles."""
    coordinates = torch.linspace(-1.0, 1.0, int(grid), device=device)
    u, v = torch.meshgrid(coordinates, coordinates, indexing="ij")
    uv = torch.stack([u.reshape(-1), v.reshape(-1)], dim=-1)
    vertices = network(uv).cpu().numpy().astype(np.float32)

    faces = []
    for i in range(int(grid) - 1):
        for j in range(int(grid) - 1):
            a = i * grid + j
            b = a + 1
            c = a + grid
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return ChartMesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64))


def combine_charts(charts: Sequence[ChartMesh]) -> Optional[ChartMesh]:
    vertices = []
    faces = []
    offset = 0
    for chart in charts:
        if chart is None or chart.vertices.shape[0] == 0:
            continue
        vertices.append(chart.vertices)
        faces.append(chart.faces + offset)
        offset += chart.vertices.shape[0]
    if not vertices:
        return None
    return ChartMesh(vertices=np.concatenate(vertices), faces=np.concatenate(faces))


def reconstruct_mesh(
    embeddings: torch.Tensor,
    config,
    device: torch.device,
    num_charts: Optional[int] = None,
    steps: Optional[int] = None,
    grid: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[Optional[ChartMesh], dict]:
    apps = config.apps.mesh
    num_charts = int(num_charts if num_charts is not None else apps.charts)
    steps = int(steps if steps is not None else apps.steps)
    grid = int(grid if grid is not None else apps.grid)
    hidden = list(apps.hidden)
    lr = float(apps.lr)

    labels = cluster_charts(embeddings, num_charts, lifting_dim=embeddings.shape[1] - 3)
    points = embeddings[:, :3].cpu()
    chart_meshes: List[Optional[ChartMesh]] = []
    started = time.time()
    fitted = 0
    for chart_index in range(num_charts):
        mask = labels == chart_index
        if int(mask.sum()) < 20:
            chart_meshes.append(None)
            continue
        network, _ = fit_chart(
            points[mask], steps=steps, grid=grid, hidden=hidden, lr=lr,
            device=device, seed=chart_index,
        )
        chart_meshes.append(triangulate_chart(network, grid, device))
        fitted += 1
    mesh = combine_charts([chart for chart in chart_meshes if chart is not None])
    stats = {
        "charts_requested": num_charts,
        "charts_fitted": fitted,
        "steps": steps,
        "grid": grid,
        "vertices": int(0 if mesh is None else mesh.vertices.shape[0]),
        "faces": int(0 if mesh is None else mesh.faces.shape[0]),
        "seconds": time.time() - started,
    }
    if verbose:
        print(
            f"fitted {fitted}/{num_charts} charts in {stats['seconds']:.1f}s "
            f"({stats['vertices']} vertices, {stats['faces']} faces)"
        )
    return mesh, stats


def save_mesh(mesh: ChartMesh, path: str | Path) -> Path:
    import trimesh

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False).export(path)
    return path


def evaluate_mesh(
    mesh: ChartMesh,
    gt_points: torch.Tensor,
    gt_normals: torch.Tensor,
    num_samples: int = 100000,
    chamfer_mode: str = "l1",
    chamfer_scale: Optional[float] = None,
) -> dict:
    """Chamfer + normal consistency of the generated mesh (paper Table 3)."""
    import trimesh

    surface = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    samples, face_indices = trimesh.sample.sample_surface(surface, int(num_samples))
    normals = surface.face_normals[face_indices]
    predicted_points = torch.from_numpy(samples.astype(np.float32))
    predicted_normals = torch.from_numpy(normals.astype(np.float32))

    from ..metrics.chamfer import ChamferMetric

    mode = "l1" if chamfer_mode in ("both", "all") else chamfer_mode
    metric = ChamferMetric(mode=mode, scale=chamfer_scale)
    chamfer = metric(predicted_points, gt_points)
    normal = normal_consistency(
        predicted_points, predicted_normals, gt_points, gt_normals
    )
    return {"chamfer": chamfer["scaled"], "normal": normal, "num_samples": int(num_samples)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chart-based mesh reconstruction")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--object", type=int, default=0)
    parser.add_argument("--num-points", type=int, default=20000)
    parser.add_argument("--charts", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--grid", type=int, default=32)
    parser.add_argument("--output", default="outputs/mesh")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    set_seed(0)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = load_config(None, [], defaults=checkpoint["config"])
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()

    dataset = build_dataset(
        config, args.split, need_geodesic=False, need_normals=args.evaluate
    )
    item = dataset[args.object]
    image = item["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        embeddings = model.predict(image, num_points=args.num_points, chunk_size=8192)[0].cpu()

    mesh, stats = reconstruct_mesh(
        embeddings, config, device, num_charts=args.charts, steps=args.steps, grid=args.grid
    )
    if mesh is None:
        print("no chart could be fitted")
        return 1

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    mesh_path = save_mesh(mesh, output / "mesh.ply")
    print(f"wrote {mesh_path}")

    metrics = dict(stats)
    if args.evaluate:
        metrics.update(
            evaluate_mesh(
                mesh,
                item["points"],
                item["normals"],
                chamfer_mode=str(config.eval.chamfer.mode),
                chamfer_scale=float(config.eval.chamfer.scale),
            )
        )
        print("metrics:", {key: round(value, 4) if isinstance(value, float) else value
                           for key, value in metrics.items()})
    metrics.update({"object": str(item.get("id", args.object)),
                    "category": str(item.get("category", "")),
                    "num_points": int(args.num_points)})
    with open(output / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
