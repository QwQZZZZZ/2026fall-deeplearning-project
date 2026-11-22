# Geodesic-HOF 服务器进度

D，2026-11-19 03:27

仓库：`/root/2026fall-deeplearning-project`  
数据：`/root/autodl-tmp/data/ShapeNet`  
机器：AutoDL，RTX 4080 SUPER 32 GB，PyTorch 2.8.0+cu128，16 核。正式训练用 8 个 DataLoader worker。配置默认 16 个，这台机器上 8 个已经把 CPU 吃满。

验证集上的 Chamfer 和法向都还不是论文 Table 1/2，写报告时不能当成复现成绩。

## 1. 数据

OccNet 预处理 ShapeNet（`dataset_small_v1.1.zip`，73.4 GB）已解压。manifest 数量与论文一致：train / val / test = **30,661 / 4,371 / 8,751**，各 13 类，每物体 24 个视角。全量审计通过，报告在 `outputs/data_audit.json`。抽查飞机、椅子、汽车、台灯，view 0 和点云是同一物体。

官方点云是 float16，有 2,188 个物体的最大绝对坐标是 0.553，原审计阈值 0.55 会误杀。已把 `scripts/validate_manifest.py` 的上限改为 0.60。包围盒最长边观测范围约 0.08–1.11。数据没有重新缩放。

```bash
cd /root/2026fall-deeplearning-project
python scripts/check_env.py

python scripts/prepare_shapenet.py \
  --source /root/autodl-tmp/data/ShapeNet \
  --out /root/autodl-tmp/data/ShapeNet/geohof_meta

python scripts/validate_manifest.py \
  --root /root/autodl-tmp/data/ShapeNet \
  --manifest-dir /root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
  --views 24 --min-points 100000 --paper-counts \
  --output outputs/data_audit.json
```

## 2. 试跑（只证明流程，不是表格数字）

环境自检通过。`configs/smoke.yaml` 跑完 32 步，checkpoint 在 `runs/smoke/last.pt`。

真实数据用 `configs/paper.yaml` 短训 200 步，checkpoint 在 `runs/trial/last.pt`。验证 Chamfer 1.37，法向 Geo/Euc 约 0.52 / 0.46。这是 200 步的链路检查。

用这份权重对 4 个测试物体做论文口径评测：预测点和 GT 各 10 万，`eval.view=0`，Euc/Geo 一起算，11.3 秒，显存峰值约 9 GB。全测试集 8,751 个物体单进程大约 8 小时。这台机器只有一张 GPU，正式评测不要开多个 shard。

```bash
python -m geohof.train --config configs/smoke.yaml --run-dir runs/smoke

python -m geohof.train --config configs/paper.yaml --run-dir runs/trial \
  data.root=/root/autodl-tmp/data/ShapeNet \
  data.manifest_dir=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
  data.num_workers=4 train.epochs=1 train.max_steps=200 \
  train.val_objects=16 train.log_every=20

python -m geohof.evaluate \
  --checkpoint runs/trial/last.pt --config configs/paper.yaml \
  --split test --max-objects 4 --output outputs/trial_eval_4.json \
  data.root=/root/autodl-tmp/data/ShapeNet \
  data.manifest_dir=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
  data.num_workers=2
```

## 3. 正式训练（进行中）

`configs/paper.yaml`：5 epoch，batch size 1，24 个视角，Adam 1e-5，λ_C=1，λ_G=0.1。2026-11-18 02:12 启动，现在仍在跑。

当前是第 **1,741,050 / 3,679,320** 步，第 3 个 epoch 约 **37%**，总进度约 **47%**，速度约 **17–20 it/s**。这一 epoch 还要大约 7 小时，全部跑完还要大约 **30 小时**。训练显存约 6 GB。

训练 loss（平方 Chamfer，不是表格指标）仍在下降：第 1 个 epoch 结束 0.00656，第 2 个 epoch 结束 0.00360，现在约 0.00321。

```bash
cd /root/2026fall-deeplearning-project
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
DATA_ROOT=/root/autodl-tmp/data/ShapeNet \
META=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
RUN_DIR=runs/geohof \
bash scripts/train.sh data.num_workers=8
# 日志：outputs/train_geohof.log
```

已有权重：

- `runs/geohof/epoch_001.pt`、`best.pt`：2026-11-18 12:26
- `runs/geohof/epoch_002.pt`：2026-11-18 23:31
- `runs/geohof/last.pt`：训练中持续更新

## 4. 验证集读数（不要写入 Table 1/2）

训练中途的验证不是全测试集。验证集不打乱，manifest 按类别排列，程序只取前 128 个，所以两次看的都是同一批 128 架飞机、第 0 个视角。

| 时间 | 训练 Chamfer（平方） | 验证 Chamfer（论文口径 ×10） | 法向 Geo / Euc |
| --- | --- | --- | --- |
| 第 1 个 epoch 结束 | 0.00656 | 0.544 | 0.689 / 0.649 |
| 第 2 个 epoch 结束 | 0.00360 | 12.87 | 0.548 / 0.542 |

论文 Table 1 的类别均值是 **0.141**，Table 2 的 Geo 大约 **0.828**。0.544 和 12.87 都不是这个统计，不能填表。

12.87 的原因：平均训练误差还在降，但一部分图像生成的映射网络把点云抛出了物体，坐标绝对值到 8–12，物体本身大约只有 0.5。这几个坏样本把 128 架飞机的平均值拉高。`best.pt` 因此仍是第 1 个 epoch。论文复现要用 5 个 epoch 结束后的 `last.pt`，现在还没有。

和论文不一致、并且对得上“点飞出去”的实现有两处：这台 4080 的 `optim.amp=auto` 实际在用 bf16 训练，验证是 fp32；编码器论文只说 512 维 CNN，仓库用了从头训练的 ResNet-18。HOF 本身（图像生成映射网络的全部权重）和论文一致。k=3、测地线图 2000 点、K=9 改变的是精度，解释不了这种崩溃。

## 5. 还没做

5 个 epoch 尚未结束。8,751 个测试物体的 Table 1/2 还没跑。消融（`configs/hof_ablation.yaml`，λ_G=0）还没训。网格和 chart 还没做。
