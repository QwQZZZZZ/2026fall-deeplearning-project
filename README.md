# Geodesic-HOF 论文复现

> **Geodesic-HOF: 3D Reconstruction Without Cutting Corners**
> Ziyun Wang, Eric A. Mitchell, Volkan Isler, Daniel D. Lee — AAAI 2021
> 论文: [`reference/Geodesic-HOF.pdf`](reference/Geodesic-HOF.pdf) · arXiv: [2006.07981](https://arxiv.org/abs/2006.07981)

本仓库是该论文的**非官方 PyTorch 复现代码**，从零实现了：单视图图像 → 连续三维表面映射、
测地线距离学习（soft geodesic loss）、Chamfer / 法向一致性评测，以及论文的两个下游应用
（图表分解 chart decomposition、基于图表的网格重建）与消融实验（HOF vs. Geo-HOF）。

代码面向服务器运行：单卡 / 多卡 DDP、混合精度（V100 用 fp16，Ampere 及更新用 bf16）、
断点续训、TensorBoard 日志、分批评估（sharding）。一台 **VGPU 32GB** 的机器显存绰绰有余
（实测训练峰值显存 < 1 GB）。

---

## 目录

1. [方法一句话总结](#1-方法一句话总结)
2. [环境安装](#2-环境安装)
3. [数据准备](#3-数据准备)
4. [快速验证（无需 ShapeNet）](#4-快速验证无需-shapenet)
5. [训练](#5-训练)
6. [评估（复现 Table 1 / Table 2）](#6-评估复现-table-1--table-2)
7. [下游应用与消融](#7-下游应用与消融)
8. [复现结果对照表](#8-复现结果对照表)
9. [实现说明与论文差异](#9-实现说明与论文差异)
10. [目录结构](#10-目录结构)
11. [常见问题](#11-常见问题)

---

## 1. 方法一句话总结

用一个图像条件化的映射网络 `f_I: R³ → R^{3+K}` 把单位实心球上的采样点映射到
**3 维空间坐标 `x` + K 维"测地线提升坐标" `w`** 的嵌入空间；在该嵌入空间中的欧氏距离
`||z_i − z_j||` 等于物体表面测地线距离。损失为

```
L = λ_C · L_Chamfer + λ_G · L_geodesic      (λ_C = 1.0, λ_G = 0.1)
```

网络结构遵循 Higher-Order Function (HOF)：**图像编码器 → 512 维特征 → HOF 网络输出
映射网络的全部权重 θ → 映射网络给出 [3; K] 嵌入**（论文补充材料 Figure 5，见
[`docs/assets/fig5_architecture.png`](docs/assets/fig5_architecture.png)；本复现默认 K = 9）。

论文的关键点在于：用**测地线邻域**（而不是欧氏邻域）来估计表面法向、分解低曲率图表，
从而避免高曲率/薄壁区域的 "short-circuiting"（切角）问题。

---

## 2. 环境安装

### 2.1 依赖

- Python ≥ 3.9（推荐 3.10 / 3.11 / 3.12）
- PyTorch ≥ 2.1（CUDA 版本按服务器驱动选择）
- numpy / scipy / scikit-learn / trimesh / PyYAML / tqdm / matplotlib / tensorboard

```bash
# 1) 先装与服务器 CUDA 匹配的 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121   # 示例
# 2) 再装其余依赖
pip install -r requirements.txt
# 3) 可选：把本仓库装成 package（之后可在任意目录运行）
pip install -e .

# 4) 自检（Python / 依赖 / CUDA / 显存 / BLAS / autocast）
python scripts/check_env.py
```

> **注意**：不要使用 BLAS 混装的 conda 环境。某些环境（如手动 pip 安装 scipy 到 conda
> base）会出现 `np.dot` 直接崩溃（Windows 上表现为 code `0xc06d007f`）。`scripts/check_env.py`
> 会检测这一点。

### 2.2 服务器建议

| 项目 | 建议 |
|---|---|
| GPU | 1 × V100 32GB 即可跑完整复现；多卡 DDP 可线性加速 |
| 显存 | 训练 batch size = 1 时峰值 < 1 GB；32GB 可并行跑多个实验 |
| 内存 | ≥ 32 GB（16 个 DataLoader worker + 测地线矩阵缓存） |
| 磁盘 | 数据集 73.4 GB（解压后约 75 GB）+ 运行产物 |
| 系统 | Linux（多进程 DataLoader 更稳定）；Windows 亦可用于小规模调试 |

---

## 3. 数据准备

论文使用 **Occupancy Networks (OccNet) 预处理过的 ShapeNet**（即 3D-R2N2 的渲染图 +
watertight 点云），与论文完全一致：

- 下载（73.4 GB）：`https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip`
  （OccNet 官方脚本 `scripts/download_data.sh`）
- 规模：43,783 个物体 / 13 个类别 / 每个物体 24 张 **137×137** 白底渲染图
- 划分：每个类别目录下的 `train.lst / val.lst / test.lst`，合计 **30,661 / 4,371 / 8,751**
- 每个物体的 `pointcloud.npz`：`points (100000, 3) float16` + `normals (100000, 3) float16`
  （用于 Chamfer 与法向一致性评测的 GT）
- 每个物体的 `points.npz`：occupancy 监督点（本论文不需要）
- 目录形如 `ShapeNet/<category_id>/<model_id>/img_choy2016/000.jpg ... 023.jpg`

### 3.1 生成 manifest

```bash
python scripts/prepare_shapenet.py \
    --source /data/ShapeNet \
    --out    /data/ShapeNet/geohof_meta
```

输出 `manifest/{train,val,test}.json`，路径相对于 `--source`，因此数据集搬家后无需重跑
（只要 `data.root` 指向新位置）。脚本只扫描文件、不复制 73 GB 数据，几分钟内完成。

> 若想先跑一个子集：`--categories 02691156,03001627 --max-models 200`

正式训练或评测前，先校验 manifest、数据划分、图片、点云和法向：

```bash
python scripts/validate_manifest.py \
    --root /data/ShapeNet \
    --manifest-dir /data/ShapeNet/geohof_meta/manifest \
    --views 24 --min-points 100000 --paper-counts \
    --output outputs/data_audit.json
```

子集检查省略 `--paper-counts`。检查范围与限制见 [数据与评测说明](docs/B_EVALUATION.md)。

### 3.2 说明

- **图像分辨率**：磁盘上是 137×137，OccNet 在载入时 resize 到 **224×224**（ImageNet
  归一化）；本仓库的 `data.image_size=224` 与之对应。
- **坐标归一化**：数据集已按"非 watertight 网格的 bbox 最长边 = 1"归一化并居中，
  所以点云 bbox 略大于单位立方体（OccNet 官方说明）。评测按 **1/10 bbox 边长**为单位
  （即 ×10），与论文 Table 1 完全一致，详见 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)。
- 每个物体的 GT 点云只有 2.4 MB，训练时按对象 LRU 缓存；不需要预先抽取 100k 点。

---

## 4. 快速验证（无需 ShapeNet）

用合成基元（球/立方体/圆环/圆锥/圆柱）在几分钟内跑通"数据 → 测地线图 → 训练 →
验证 → 评估 → 图表分解 → 网格重建"全流程：

```bash
# 1) 约 1~2 分钟的端到端冒烟测试（CPU 也可）
python -m geohof.train --config configs/smoke.yaml

# 2) 生成一份可复用的合成数据集（224×224 图像 + 100k GT 点）
python scripts/make_synthetic.py --out data/synth --objects 16 --views 8

# 3) 用真实模型尺寸在合成数据上训练（可选）
python -m geohof.train --config configs/paper.yaml --run-dir runs/synth \
    data.name=synthetic data.root=data/synth train.epochs=1 train.max_steps=200
```

单元测试（29 个，覆盖测地线图/Dijkstra、soft geodesic 公式与暴力解一致性、
Chamfer 解析解、法向估计、配置、数据、端到端训练/评估）：

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

---

## 5. 训练

### 5.1 单卡（论文设置：batch size 1）

```bash
DATA_ROOT=/data/ShapeNet META=/data/ShapeNet/geohof_meta/manifest \
RUN_DIR=runs/geohof ./scripts/train.sh

# 或者直接：
python -m geohof.train --config configs/paper.yaml --run-dir runs/geohof \
    data.root=/data/ShapeNet \
    data.manifest_dir=/data/ShapeNet/geohof_meta/manifest
```

**长跑建议用稳定配置**（fp32、BN 用 batch 统计、梯度裁剪、ImageNet 编码器；
原因见 §11 与 `docs/REPRODUCTION.md` §12）：

```bash
DATA_ROOT=/data/ShapeNet META=/data/ShapeNet/geohof_meta/manifest \
RUN_DIR=runs/geohof_stable \
bash scripts/train.sh --config configs/paper_stable.yaml
```
若服务器无法下载 ImageNet 权重，把 `configs/paper_stable.yaml` 里
`model.encoder.pretrained` 改成 `false`，其余三项修正仍然有效。

后台运行（服务器）：

```bash
tmux new -s geohof
# 或
nohup env DATA_ROOT=/data/ShapeNet ./scripts/train.sh > train.out 2>&1 &
tensorboard --logdir runs/geohof --port 6006
```

### 5.2 多卡 DDP（可选）

```bash
NPROC=4 DATA_ROOT=/data/ShapeNet ./scripts/train_ddp.sh
```

> 论文是**单卡 batch size 1**。DDP 会把 N 个 rank 的梯度取平均，等效 batch 变为 N；
> 想严格对齐论文请用单卡，多卡只用于缩短墙钟时间。

### 5.3 断点续训

```bash
python -m geohof.train --config configs/paper.yaml --resume runs/geohof/last.pt
```

### 5.4 训练成本（实测）

| 指标 | 数值 |
|---|---|
| 单步时间 | 224×224、1000 点、G=2000：约 **27–37 it/s**（RTX 4060 Laptop 实测；V100 相近） |
| 每 epoch 步数 | 30,661 物体 × 24 视角 = **735,864** 步 |
| 每 epoch 时间 | 约 **5.5–7.5 小时**（单卡） |
| 5 epochs | 约 **28–38 小时**（单卡）；4 卡约 8–10 小时 |
| 峰值显存 | **< 1 GB**（batch size 1） |
| 参数量 | 15.8 M（编码器 11.2 M + HOF 4.6 M），θ 维度 35,084 |

数据侧：每个物体第一次出现时构建测地线图（2000 点全源 Dijkstra，约 0.5 s CPU/物体），
之后 24 个视角复用缓存；建议 `data.num_workers=16`。

**赶截止日期**可以：`train.epochs=2` + 子集（`prepare_shapenet.py --max-models`），
但报告里需注明不是完整复现。

---

## 6. 评估（复现 Table 1 / Table 2）

完整的分片评估命令、指标口径、论文中的定义歧义及交接要求见
[B：数据与评测交付说明](docs/B_EVALUATION.md)。正式评测前应先通过 §3 的数据校验。

```bash
DATA_ROOT=/data/ShapeNet META=/data/ShapeNet/geohof_meta/manifest \
CHECKPOINT=runs/geohof/last.pt ./scripts/eval.sh

# 快速估计（每类抽一部分）
CHECKPOINT=runs/geohof/last.pt MAX_OBJECTS=500 ./scripts/eval.sh

# 完整 test split，8 个分片并行（推荐）
CHECKPOINT=runs/geohof/last.pt NUM_SHARDS=8 ./scripts/eval_shards.sh
```

评测输出 `*_metrics.json` / `*.csv`，包含：

- `overall`：所有物体的平均
- `per_category`：13 个类别的平均
- `category_mean`：**13 个类别均值的算术平均**（论文表格的 "mean" 行就是这种 unweighted mean）
- `chamfer`：Chamfer-L1，单位为 1/10 bbox（×10），对应论文 Table 1
- `normal_geo` / `normal_euclid`：Table 2 的 Ours (Geo) / Ours (Euc)

**CSV 中 `mean` 对应 `category_mean`（类别平均），`object_mean` 对应 `overall`（物体平均）。**
报告表格的 mean 行应使用类别平均；子集结果只涵盖实际评测的类别，不能标成完整 13 类结果。

评测耗时（100k 点，实测）：约 **10–20 s/物体**（KD-tree 主导；`eval.normals.space=both` 时
两个方向都算）。8,751 个测试物体单进程约 1–2 天，**建议用 `eval_shards.sh` 分片**；
快速实验可 `eval.num_points=20000`（约 3–4 s/物体）。

> 论文用 `last` 模型（固定训练 5 个 epoch，不做 early stopping）。本仓库同时保存
> `last.pt` 与 `best.pt`（按验证集 Chamfer 选），**复现论文请用 `last.pt`**。

---

## 7. 下游应用与消融

### 7.1 图表分解（Figure 4 / Figure 5）

对 `w`（K 维测地线提升坐标）做 KMeans，对比对 `x` 聚类：

```bash
python -m geohof.apps.charts --checkpoint runs/geohof/last.pt \
    --split test --object 12 --k 6 --tsne --output outputs/charts
```

输出彩色 3D 散点图 + t-SNE 图 + `npz`（点、标签、嵌入）。

### 7.2 基于图表的网格重建（Figure 4 / Table 3）

```bash
python -m geohof.apps.mesh --checkpoint runs/geohof/last.pt \
    --split test --object 12 --charts 20 --steps 100 --grid 32 \
    --evaluate --output outputs/mesh
```

对每个 chart 用一个小 MLP 拟合 `(u,v) → 3D`（Chamfer 监督，无 GT），再在 uv 网格上
三角化，输出 `mesh.ply`；`--evaluate` 会额外报告网格的 Chamfer / 法向一致性（Table 3）。

### 7.3 消融：HOF vs. Geo-HOF（Table 4 / Figure 6）

```bash
# 1) 训练无测地线损失的 HOF 基线（λ_G = 0）
python -m geohof.train --config configs/hof_ablation.yaml --run-dir runs/hof \
    data.root=/data/ShapeNet data.manifest_dir=/data/ShapeNet/geohof_meta/manifest

# 2) 两者在测试集上的 Chamfer / Normal（Table 4）
python -m geohof.evaluate --checkpoint runs/hof/last.pt  --output outputs/hof_test.json
python -m geohof.evaluate --checkpoint runs/geohof/last.pt --output outputs/geohof_test.json

# 3) 成对距离误差曲线（Figure 6）
python -m geohof.apps.geodesic_error \
    --checkpoints runs/hof/last.pt,runs/geohof/last.pt \
    --labels HOF,Geo-HOF --split test --object 0 --output outputs/fig6.png
```

---

## 8. 复现结果对照表

训练完成后把数字填入 "本复现" 列即可。参考值来自论文 Table 1/2/3/4。

### Table 1：Chamfer-L1（×10，越小越好）

| Category | 3D-R2N2 | PSGN | Pix2Mesh | AtlasNet | OccNet | **Geo-HOF（论文）** | 本复现 |
|---|---|---|---|---|---|---|---|
| Airplane | 0.227 | 0.137 | 0.187 | 0.104 | 0.147 | **0.099** | |
| Bench | 0.194 | 0.181 | 0.201 | 0.138 | 0.155 | **0.122** | |
| Cabinet | 0.217 | 0.215 | 0.196 | 0.175 | 0.167 | **0.134** | |
| Car | 0.213 | 0.169 | 0.180 | 0.141 | 0.105 | **0.100** | |
| Chair | 0.270 | 0.247 | 0.265 | 0.209 | 0.180 | **0.173** | |
| Display | 0.314 | 0.284 | 0.239 | 0.198 | 0.278 | **0.193** | |
| Lamp | 0.778 | 0.314 | 0.308 | 0.305 | 0.479 | **0.229** | |
| Speaker | 0.318 | 0.316 | 0.285 | 0.245 | 0.300 | **0.206** | |
| Rifle | 0.183 | 0.134 | 0.164 | 0.115 | 0.141 | **0.096** | |
| Sofa | 0.229 | 0.224 | 0.212 | 0.177 | 0.194 | **0.162** | |
| Table | 0.239 | 0.222 | 0.218 | 0.190 | 0.189 | **0.145** | |
| Telephone | 0.195 | 0.161 | 0.149 | 0.128 | 0.140 | **0.109** | |
| Vessel | 0.238 | 0.188 | 0.212 | 0.151 | 0.218 | **0.137** | |
| **mean** | 0.278 | 0.215 | 0.216 | 0.175 | 0.215 | **0.141** | |

### Table 2：法向一致性（越大越好；Ours (Euc) / Ours (Geo)）

| Category | 3D-R2N2 | Pix2Mesh | AtlasNet | OccNet | **Euc（论文）** | **Geo（论文）** | 本复现 Euc | 本复现 Geo |
|---|---|---|---|---|---|---|---|---|
| Airplane | 0.629 | 0.759 | 0.836 | 0.840 | 0.846 | **0.863** | | |
| Bench | 0.678 | 0.732 | 0.779 | 0.813 | 0.778 | **0.795** | | |
| Cabinet | 0.782 | 0.834 | 0.850 | 0.879 | 0.871 | **0.870** | | |
| Car | 0.714 | 0.756 | 0.836 | 0.852 | 0.819 | **0.827** | | |
| Chair | 0.663 | 0.746 | 0.791 | 0.823 | 0.802 | **0.810** | | |
| Display | 0.720 | 0.830 | 0.858 | 0.854 | 0.834 | **0.862** | | |
| Lamp | 0.560 | 0.666 | 0.694 | 0.731 | 0.712 | **0.732** | | |
| Speaker | 0.711 | 0.782 | 0.825 | 0.832 | 0.828 | **0.838** | | |
| Rifle | 0.670 | 0.718 | 0.725 | 0.766 | **0.797** | **0.797** | | |
| Sofa | 0.731 | 0.820 | 0.840 | 0.863 | 0.853 | **0.855** | | |
| Table | 0.732 | 0.784 | 0.832 | 0.858 | 0.827 | **0.841** | | |
| Telephone | 0.817 | 0.907 | 0.923 | 0.935 | 0.922 | **0.933** | | |
| Vessel | 0.629 | 0.699 | 0.756 | 0.794 | 0.774 | **0.790** | | |
| **mean** | 0.695 | 0.772 | 0.811 | 0.834 | 0.818 | **0.828** | | |

### Table 3（网格重建）与 Table 4（消融）

| 方法 | Chamfer | Normal |
|---|---|---|
| Pix2Mesh | 0.216 | 0.772 |
| AtlasNet | 0.175 | 0.811 |
| OccNet | 0.215 | 0.834 |
| **Ours (Mesh)（论文）** | **0.169** | **0.780** |
| 本复现 (Mesh) | | |

| 指标 | HOF（论文） | Geo-HOF（论文） | 本复现 HOF | 本复现 Geo-HOF |
|---|---|---|---|---|
| Chamfer mean | 0.137 | 0.141 | | |
| Normal mean | 0.816 | 0.828 | | |

---

## 9. 实现说明与论文差异

论文（含补充材料）没有给出全部实现细节。下表列出**论文未说明**、本复现必须做选择的地方；
所有选择都可通过配置修改，详细讨论见 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)。

| 项目 | 论文 | 本复现默认 | 说明 |
|---|---|---|---|
| 图像编码器 backbone | 仅说"CNN，512 维，从头训练"（专利） | ResNet-18（从头训练） | OccNet 也用 ResNet-18；可换 `smallcnn` 做 CPU 测试 |
| HOF 网络 | 补充材料 Figure 5：512 → 4×128 → θ | 一致 | 从 AAAI 补充材料第 11 页图像恢复 |
| 映射网络宽度 | 未说明（4 个参数块） | 3 隐藏层 × 128 | 与 HOF 宽度一致 |
| 测地线提升维度 K | 正文用符号 K；Figure 1 标注 9 维 | **K = 9** | AAAI 版 Figure 1 caption |
| soft geodesic 的 k | 未说明 | **k = 3** | Eq. 4–7 的 kNN 数 |
| 每步预测点数 | 未说明（HOF 用 1000） | **1000** | 与 HOF 一致 |
| GT 点数（训练） | 未说明（HOF 用 10,000） | **10,000** | 从 100k 点云中固定种子抽样 |
| 测地线图密度 | "dense sampling 或三角网格"，未给数值 | 2000 点、kNN k=10 | 全源 Dijkstra ≈ 0.5 s/物体，可调 |
| 输入分辨率 | 数据为 137×137（OccNet resize 到 224） | 224 | 与 OccNet 一致 |
| 验证集 | 论文固定训练 5 epoch，不早停 | 每 epoch 验证**打乱后的固定子集**（128 物体、10k 点），保存 last/best | 早期版本按 manifest 顺序取前 128 个，会退化成只验证第一个类别；已修复 |
| BatchNorm | 未说明 | 默认 `bn_track_stats=true`（论文式）；`configs/paper_stable.yaml` 用 `false` | batch=1 时训练用单图统计、推理用滑动平均，超网络会放大这一差异 |
| AMP 混合精度 | 论文未使用（1080Ti 上 fp32） | `optim.amp: auto`：编码器用 bf16/fp16，**映射网络保持 fp32** | 实测三种精度收敛一致（见 §11）；追求完全对齐可设 `amp=off` |
| 数据增强 | 未提及 | 无 | OccNet 官方也发现增强会掉点 |
| 多卡 | 单卡 | 可选 DDP | 多卡改变等效 batch |

另外两处工程细节：HOF 输出的 θ 经过 `1/sqrt(fan_in)` 缩放（避免随机初始化时映射网络输出
爆炸），以及 θ 最后一层用较小方差初始化；这两点不影响表达能力，只影响优化稳定性。

---

## 10. 目录结构

```
.
├── configs/
│   ├── paper.yaml            # 论文配置（推荐）
│   ├── hof_ablation.yaml     # 消融：λ_G = 0
│   └── smoke.yaml            # 合成数据快速验证
├── geohof/
│   ├── config.py             # YAML 配置 + 点号覆盖
│   ├── train.py              # 训练入口
│   ├── evaluate.py           # 评估入口（支持 sharding）
│   ├── models/
│   │   ├── encoder.py        # ResNet-18 / SmallCNN（512-d）
│   │   ├── hof.py            # Higher-Order Function 网络
│   │   ├── mapping.py        # 权重由 θ 生成的映射网络
│   │   ├── domain.py         # 单位实心球采样
│   │   └── geohof.py         # 完整模型
│   ├── losses/
│   │   ├── chamfer.py        # Eq. 1
│   │   └── geodesic.py       # Eq. 2–7（含与暴力解一致的分解实现）
│   ├── data/
│   │   ├── manifest.py       # OccNet manifest 数据集 + LRU 缓存
│   │   ├── geodesic.py       # kNN 图 + Dijkstra
│   │   ├── synthetic.py      # 合成基元数据（冒烟测试）
│   │   ├── sampler.py        # 按物体分组、按 rank 分片
│   │   └── render.py         # 合成图像渲染
│   ├── metrics/
│   │   ├── chamfer.py        # Chamfer-L1/L2（OccNet 口径）
│   │   └── normals.py        # PCA 法向 + 法向一致性
│   ├── engine/               # 训练/评估循环、AMP、DDP、checkpoint
│   └── apps/                 # charts / mesh / geodesic_error
├── scripts/
│   ├── prepare_shapenet.py   # 生成 manifest（不复制数据）
│   ├── validate_manifest.py  # 检查数据划分、图片、点云和法向
│   ├── make_synthetic.py     # 生成合成数据集
│   ├── check_env.py          # 环境自检
│   ├── merge_metrics.py      # 合并分片评估结果
│   ├── train.sh / train_ddp.sh / eval.sh / eval_shards.sh
├── tests/                    # pytest（29 个）
├── docs/
│   ├── REPRODUCTION.md       # 复现协议、指标定义、超参数出处、成本、结果模板
│   ├── B_EVALUATION.md       # 数据校验、指标口径、分片评测与交接命令
│   └── assets/fig5_architecture.png
└── reference/Geodesic-HOF.pdf
```

---

## 11. 常见问题

**Q: 评测得到的 Chamfer 只有论文的 1/10？**
论文表格的单位是 1/10 个 bbox 边长；本仓库的 `eval.chamfer.scale=10.0` 已经乘好。
若你手动用 `chamfer_terms` 得到 0.014，乘 10 即为 0.14。

**Q: 法向一致性算不出来 / 报 "no normals"？**
OccNet 的 `pointcloud.npz` 自带 `normals`，manifest 里 `gt_normals` 指向同一文件即可。
若用自定义数据没有法向，需自行提供（法向一致性需要 GT 法向）。

**Q: 训练时 DataLoader 卡住 / Windows 崩溃？**
Windows 多进程需 `if __name__ == "__main__"` 保护（入口已处理），但建议 `data.num_workers=0`
做小规模调试；服务器 Linux 用 16 个 worker。

**Q: 显存不够？**
batch size 1 时峰值 < 1 GB，不会 OOM。真正吃内存的是 `data.geo_points`（G×G 矩阵）：
G=2000 时 16 MB/物体；`data.geo_cache_size` 控制每 worker 缓存数量。

**Q: 验证 Chamfer 突然从 0.5 涨到 12+，点云坐标跑到 8–12？**
这是服务器实测（2026-11-19）遇到的真实问题，不是验证子集噪声：训练 loss 还在降，但验证时
一部分**未见过的物体**被映射到 20 倍物体尺度之外。原因链条是
`batch=1 的 BatchNorm 训练/推理统计不一致` → 编码器特征偏移 → HOF 输出的 θ 偏移 →
映射网络把 θ 放大到高次幂 → 点云爆炸。复现实验配置 `configs/paper_stable.yaml` 已针对
这一点做了三处修正：
- `model.encoder.bn_track_stats=false`：BN 在训练和推理都用 batch 统计，消除 train/eval 差异；
- `optim.amp=off`：论文为 fp32；batch=1 时 AMP 无速度收益；
- `optim.grad_clip=1.0`：限制偶发的大更新。
另外编码器默认 `pretrained=true`（论文未说明 backbone；从头训练的 ResNet-18 在 lr=1e-5 下
明显欠拟合，第 1 个 epoch 验证 0.544，而论文 airplane 是 0.099）。

排查工具（几分钟）：
```bash
python scripts/diagnose_run.py --checkpoint runs/geohof/last.pt --split val \
    --num-objects 16 --recalibrate-bn 64 \
    data.root=/data/ShapeNet data.manifest_dir=/data/ShapeNet/geohof_meta/manifest
```
它会对每个物体比较 `eval` 与 `train` 模式的 Chamfer 和 `max|x|`：
- eval 远差于 train、且 max|x| 只在 eval 爆炸 → BN 统计问题（`--recalibrate-bn` 可当场验证）；
- 两种模式都爆炸 → 映射网络在未见物体上外推，问题在编码器泛化/训练稳定性，需要换
  `configs/paper_stable.yaml` 重训。
如果确认是 BN 统计问题，**现有 checkpoint 可以不重训直接抢救**：`diagnose_run.py` 加
`--use-batch-stats`，或评测时加 `--bn-batch-stats`（让 BN 在推理时用 batch 统计）；正式表格
仍建议用 `bn_track_stats=false` 重训的模型。
`scripts/overfit_test.py` 可先确认训练链路本身正常（300 步 Chamfer 应降一个数量级）。

**Q: 旧 run 的验证曲线还能用吗？**
如果是在“验证集打乱”修复前启动的，曲线只代表第一个类别的前 128 个物体，不能用来判断模型；
但 `last.pt` 权重没坏，可以用 `scripts/diagnose_run.py` 或完整 test split 重新评估。论文复现
请用 5 个 epoch 结束后的 `last.pt`（或按验证集选的 `best.pt`，需注明）。

**Q: 能否在本地验证服务器上的 run？**
可以，分两层：

1. **纯本地（不需要服务器数据）**：`pytest`、`scripts/overfit_test.py`、合成数据 A/B 已经能
   验证“训练/损失/AMP/BN 修复”本身是否正常。但合成数据**复现不了**服务器上的 20× 爆炸：
   本机用 40 个基元训练 1,200 步后，eval 模式 Chamfer 0.841、train 模式 0.713（差 ~18%），
   坐标始终有界（max|x|≈0.55）。说明代码链路是好的，问题是真实数据 + 该 checkpoint 特有的。
2. **带服务器 checkpoint（推荐，约 300 MB）**：在服务器打包一个小子集，拷回本地跑诊断：

```bash
# 服务器：16 个 val + 64 个 train 物体（图像 + pointcloud.npz）
python scripts/make_subset.py \
    --source /root/autodl-tmp/data/ShapeNet \
    --manifest-dir /root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
    --out /root/geohof_subset --val 16 --train 64 --views 0
tar -czf geohof_subset.tgz -C /root geohof_subset
# 连同 runs/geohof/last.pt（约 190 MB）一起下载

# 本地
tar -xzf geohof_subset.tgz
python scripts/diagnose_run.py --checkpoint last.pt --split val \
    --num-objects 16 --recalibrate-bn 64 --use-batch-stats \
    data.root=geohof_subset data.manifest_dir=geohof_subset/manifest
python -m geohof.evaluate --checkpoint last.pt --split val \
    --max-objects 16 --num-points 20000 --bn-batch-stats \
    data.root=geohof_subset data.manifest_dir=geohof_subset/manifest
```

8 GB 笔记本显存跑 100k 点会紧张，本地用 `--num-points 20000` 即可（相对比较不受影响）。
`diagnose_run.py` 会直接告出是“eval 比 train 差很多”（BN）还是“两种模式都爆炸”（映射外推）。

**Q: epoch 2 的验证均值反而下降了 / 抖动很大？**
先确认看的是哪个数：训练日志里的 `chamfer` 是**未乘 10 的平方距离**，验证行里的 `chamfer`
是 **L1 ×10**，两者不可直接比较。其次：
- 旧的验证子集按 manifest 顺序取前 128 个物体，而 manifest 按类别排序 → 只验证了第一个
  类别，波动大且不具代表性；现已改为**打乱后的固定子集**。
- 默认验证只采样 10k 点（最终评测 100k），绝对值会偏高，但 epoch 间趋势仍可用。
- 多卡 DDP 会把每个 epoch 的优化步数除以 GPU 数（5 epochs 只相当于论文 1/4–1/2 的更新量），
  收敛会明显变慢；严格复现请单卡。
- 先用 `python scripts/overfit_test.py` 做一次"单物体过拟合"体检：300 步内 Chamfer 应下降
  一个数量级（实测 fp32/bf16/fp16 分别降到初始的 5.7%/5.8%/5.2%），否则是代码/配置问题。

**Q: bf16 会不会掉点？**
本仓库实测：在固定目标上训练 300 步，fp32 / bf16 / fp16 的 Chamfer 收敛曲线几乎重合
（最终值为初始的 5.7% / 5.8% / 5.2%）。bf16 的输出量化误差约 0.007（Chamfer ×10 单位，
约为目标 0.141 的 5%），fp16 约 0.0002。因此 bf16 不是"epoch 2 变差"的原因；另外 batch=1
时 AMP 没有速度收益（本地实测 fp32 37 it/s、bf16 27 it/s），追求复现精度可直接 `amp=off`。
若仍想用 AMP，`model.mapping.precision=fp32`（默认）保证 3D 坐标不被量化。


减少 `train.epochs`、用 `prepare_shapenet.py --max-models` 取子集、`data.train_views=[0,6,12,18]`
把每 epoch 步数降到 1/6；报告中注明即可。

**Q: 评估太慢？**
`eval.num_points=20000`，或 `NUM_SHARDS=8 ./scripts/eval_shards.sh`。

**Q: 为什么 `best.pt` 和 `last.pt` 不同？**
论文固定训练 5 epoch 后直接取最后模型；`best.pt` 是本仓库额外按验证集 Chamfer 选的。
复现论文表格请用 `last.pt`。

---

## 引用

```bibtex
@inproceedings{wang2021geodesichof,
  title     = {Geodesic-HOF: 3D Reconstruction Without Cutting Corners},
  author    = {Wang, Ziyun and Mitchell, Eric A. and Isler, Volkan and Lee, Daniel D.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2021}
}
```

本项目代码以 MIT License 发布（见 [`LICENSE`](LICENSE)）。论文与数据集的版权归原作者所有。

