"""Regression tests for data integrity and independently checkable metric cases."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from geohof.data import build_dataset
from geohof.data.manifest import load_manifest, validate_geometry
from geohof.engine.evaluator import Evaluator, MetricAccumulator
from geohof.metrics.chamfer import ChamferMetric, chamfer_metric
from geohof.metrics.normals import normal_consistency, estimate_normals
from scripts.merge_metrics import merge
from scripts.prepare_shapenet import main as prepare, build_record
from scripts.validate_manifest import audit


def test_chamfer_known_distances_and_scaling():
    # Distances pred->GT: [0, 3]; GT->pred: [0, 1].
    pred = torch.tensor([[0., 0., 0.], [4., 0., 0.]])
    gt = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
    for mode, raw, scale in [('l1', 1., 10.), ('l2', 2.5, 100.)]:
        kd = ChamferMetric(mode)(pred, gt)
        dense = chamfer_metric(pred, gt, mode)
        assert kd['total'] == pytest.approx(raw)
        assert kd['scaled'] == pytest.approx(raw * scale)
        assert kd == pytest.approx(dense)


def test_normal_symmetric_average_not_one_direction():
    pred = torch.tensor([[0., 0., 0.], [10., 0., 0.]])
    gt = pred[:1]
    pn = torch.tensor([[0., 0., 2.], [1., 0., 0.]])
    gn = torch.tensor([[0., 0., -3.]])
    assert normal_consistency(pred, pn, gt, gn, symmetric=False) == pytest.approx(1.)
    assert normal_consistency(pred, pn, gt, gn) == pytest.approx(.75)
    with pytest.raises(ValueError, match='nonzero'):
        normal_consistency(pred, pn * 0, gt, gn)
    with pytest.raises(ValueError):
        estimate_normals(torch.zeros(1, 3), space='euclid')


def make_shard(index, items, count=2):
    acc = MetricAccumulator()
    evaluated = []
    for identifier, category, value in items:
        acc.update({'chamfer': value, 'normal_geo': .8, 'normal_euclid': .7}, category)
        evaluated.append({'id': identifier, 'view': 0, 'category': category})
    return dict(acc.summary(), shard=index, num_shards=count, protocol={'seed': 0},
                expected_num_objects=len(items), evaluated_items=evaluated)


def shards():
    return [make_shard(0, [('a', 'x', 1.), ('b', 'x', 3.)]),
            make_shard(1, [('c', 'x', 5.), ('d', 'y', 9.)])]


def test_merge_unequal_category_counts():
    result = merge(shards())
    assert result['overall']['chamfer'] == pytest.approx(4.5)
    assert result['per_category']['x']['chamfer'] == pytest.approx(3.)
    assert result['category_mean']['chamfer'] == pytest.approx(6.)
    assert result['num_objects'] == 4


@pytest.mark.parametrize('corruption', ['missing', 'duplicate', 'protocol', 'overlap', 'count', 'nan', 'keys', 'partial'])
def test_merge_rejects_unreliable_results(corruption):
    results = shards()
    if corruption == 'missing': results.pop()
    elif corruption == 'duplicate': results[1]['shard'] = 0
    elif corruption == 'protocol': results[1]['protocol']['seed'] = 1
    elif corruption == 'overlap': results[1]['evaluated_items'][0]['id'] = 'a'
    elif corruption == 'count': results[1]['per_category_counts']['x'] = 99
    elif corruption == 'nan': results[1]['overall']['chamfer'] = float('nan')
    elif corruption == 'keys': del results[1]['overall']['normal_geo']
    elif corruption == 'partial': results[1]['expected_num_objects'] = 100
    with pytest.raises(ValueError): merge(results)


def test_manifest_rejects_duplicate_ids(tmp_path):
    record = dict(id='a', category='x', images=['a.png'], gt='a.npz')
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps([record, record]))
    with pytest.raises(ValueError, match='duplicate id'): load_manifest(path)


@pytest.mark.parametrize('kind', ['empty', 'nan', 'shape', 'zero'])
def test_bad_geometry(kind):
    points = np.ones((4, 3))
    normals = np.ones((4, 3))
    if kind == 'empty': points = np.empty((0, 3))
    if kind == 'nan': points[0, 0] = np.nan
    if kind == 'shape': normals = normals[:2]
    if kind == 'zero': normals[0] = 0
    with pytest.raises(ValueError): validate_geometry(points, normals)


def create_data(root):
    (root / 'manifest').mkdir()
    for split in ('train', 'val', 'test'):
        Image.new('RGB', (8, 8)).save(root / f'{split}.png')
        np.savez(root / f'{split}.npz', points=np.array([[0., 0., 0.], [.4, 0., 0.]]),
                 normals=np.array([[0., 0., 1.], [0., 0., 1.]]))
        records = [dict(id=split, category='x', images=[f'{split}.png'], gt=f'{split}.npz')]
        (root / 'manifest' / f'{split}.json').write_text(json.dumps(records))


def test_audit_and_split_leakage(tmp_path):
    create_data(tmp_path)
    report = audit(tmp_path, tmp_path / 'manifest', views=1, min_points=2)
    assert report['status'] == 'passed'
    path = tmp_path / 'manifest' / 'val.json'
    records = json.loads(path.read_text())
    records[0]['id'] = 'train'
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match='leakage'):
        audit(tmp_path, tmp_path / 'manifest', views=1, min_points=2)


def test_prepare_json_splits_filter_and_dry_run(tmp_path):
    for category in ('x', 'y'):
        directory = tmp_path / category / 'obj'
        (directory / 'img_choy2016').mkdir(parents=True)
        (directory / 'pointcloud.npz').touch()
        Image.new('RGB', (8, 8)).save(directory / 'img_choy2016' / '000.jpg')
    split = tmp_path / 'splits.json'
    split.write_text(json.dumps({'train': ['x/obj', 'y/obj'], 'val': [], 'test': []}))
    out = tmp_path / 'output'
    argv = ['--source', str(tmp_path), '--out', str(out), '--splits-json', str(split),
            '--categories', 'x', '--views', '1']
    assert prepare(argv + ['--dry-run']) == 0
    assert not out.exists()
    assert prepare(argv) == 0
    assert [r['id'] for r in json.loads((out / 'manifest/train.json').read_text())] == ['x/obj']
    split.write_text(json.dumps({'train': ['x/obj'], 'test': ['x/obj']}))
    with pytest.raises(ValueError, match='leakage'): prepare(argv)


def test_missing_middle_view_not_relabelled(tmp_path):
    directory = tmp_path / 'x' / 'obj'
    (directory / 'img_choy2016').mkdir(parents=True)
    (directory / 'pointcloud.npz').touch()
    for index in (0, 2):
        Image.new('RGB', (8, 8)).save(directory / 'img_choy2016' / f'{index:03}.jpg')
    assert build_record(tmp_path, 'x', 'obj', 3, False) is None
    with pytest.raises(ValueError, match='non-contiguous'):
        build_record(tmp_path, 'x', 'obj', 3, True)


def test_synthetic_shards_disjoint_and_reproducible(tiny_config):
    full = build_dataset(tiny_config, 'test')
    parts = [build_dataset(tiny_config, 'test', shard=i, num_shards=2) for i in range(2)]
    assert sum(len(part) for part in parts) == len(full)
    for index, part in enumerate(parts):
        item, original = part[0], full[index]
        assert item['id'] == original['id']
        torch.testing.assert_close(item['points'], original['points'], atol=0, rtol=0)
    with pytest.raises(ValueError, match='shard'):
        build_dataset(tiny_config, 'test', shard=2, num_shards=2)


def test_evaluator_sampling_independent_of_batch_and_shard(tiny_config):
    class RandomModel(torch.nn.Module):
        def predict(self, images, num_points, chunk_size, generator):
            return torch.rand((len(images), num_points, 3), generator=generator)
    def batch(ids):
        return dict(image=torch.zeros(len(ids), 3, 8, 8), ids=ids, categories=['x'] * len(ids),
                    views=[0] * len(ids), points=torch.zeros(len(ids), 3, 3))
    ev = Evaluator(tiny_config, RandomModel(), torch.device('cpu'))
    full = ev.run([batch(['a', 'b'])], num_points=8, compute_normals=False)
    parts = [ev.run([batch([i])], num_points=8, compute_normals=False) for i in ('a', 'b')]
    assert full['overall']['chamfer'] == pytest.approx(sum(p['overall']['chamfer'] for p in parts) / 2)
