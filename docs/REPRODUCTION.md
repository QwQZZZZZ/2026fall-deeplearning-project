# 复现协议与实现细节

本文件记录 **Geodesic-HOF: 3D Reconstruction Without Cutting Corners**（AAAI-21）复现的
完整实验协议：每个超参数的出处、指标的精确定义、训练/评估成本、结果记录模板，以及论文
未说明处的处理方式。配合根目录 [`README.md`](../README.md) 使用。

![论文补充材料 Figure 5：网络结构](assets/fig5_architecture.png)

*图中：图像 → 编码器 → 512 维特征 → 4 层 128 宽的 HOF 网络 → θ → 四个参数块 θ₁–θ₄ 组成的映射网络 → [3; K] 嵌入。*

---

## 1. 论文 → 代码对照

| 论文内容 | 位置 | 代码 |
|---|---|---|
| 方法总览（§3.1）：`f_I: M → R^{3+K}`，`M` 为单位实心球 | Fig. 1, §3.1 | [`geohof/models/geohof.py`](../geohof/models/geohof.py)、[`models/domain.py`](../geohof/models/domain.py) |
| 网络结构（补充材料 A.1 / Fig. 5） | 512 维特征 → HOF → θ → 映射网络 | [`models/encoder.py`](../geohof/models/encoder.py)、[`models/hof.py`](../geohof/models/hof.py)、[`models/mapping.py`](../geohof/models/mapping.py) |
| Chamfer 损失（Eq. 1） | 双向最近点均方距离 | [`losses/chamfer.py`](../geohof/losses/chamfer.py) |
| 测地线损失（Eq. 2–7） | soft 对应 + 全对距离 | [`losses/geodesic.py`](../geohof/losses/geodesic.py) |
| 训练设置（补充材料 A.2） | Adam 1e-5，batch 1，5 epochs × 24 views | [`configs/paper.yaml`](../configs/paper.yaml)、[`engine/trainer.py`](../geohof/engine/trainer.py) |
| 数据集（补充材料 A.2） | OccNet ShapeNet，30,661/4,371/8,751 | [`scripts/prepare_shapenet.py`](../scripts/prepare_shapenet.py) |
| 指标（§4.1、Eq. 8） | Chamfer-L1、normal consistency | [`metrics/chamfer.py`](../geohof/metrics/chamfer.py)、[`metrics/normals.py`](../geohof/metrics/normals.py) |
| 图表分解（§5.1，Fig. 4/5） | 对 `w` 做 KMeans | [`apps/charts.py`](../geohof/apps/charts.py) |
| 网格重建（§5.2，Table 3） | 每个 chart 拟合 MLP + 三角化 | [`apps/mesh.py`](../geohof/apps/mesh.py) |
| 消融与距离误差（Table 4，Fig. 6） | λ_G=0 基线 + 成对距离误差曲线 | [`configs/hof_ablation.yaml`](../configs/hof_ablation.yaml)、[`apps/geodesic_error.py`](../geohof/apps/geodesic_error.py) |

---

## 2. 超参数与出处

| 超参数 | 论文值 | 配置键 | 本复现 | 出处 / 备注 |
|---|---|---|---|---|
| 图像特征维度 | 512 | `model.encoder.out_dim` | 512 | 补充材料 A.1 |
| 编码器预训练 | 否（从头训练） | `model.encoder.pretrained` | `false` | 专利 US11380061B2："without using any pre-trained weights" |
| HOF 隐藏层 | 4 × 128 | `model.hof.hidden` | `[128,128,128,128]` | 补充材料 Figure 5（重渲染后读出） |
| 映射网络参数块 | 4 个（θ₁–θ₄） | `model.mapping.hidden` | `[128,128,128]` | Figure 5；宽度未标注 |
| 测地线提升维度 K | 符号 K | `model.lifting_dim` | **9** | AAAI 版 Figure 1 caption："(9-dimensional) geodesic lifting coordinates" |
| 采样域 | 单位实心球内部均匀 | `model.domain` | `sphere_volume` | §3.1 + HOF 补充材料 A.2 |
| 每步预测点数 | 未说明 | `train.num_points` | 1000 | HOF 主文："we only compute f(x) for a sample of 1000 points" |
| 训练 GT 点数 | 未说明 | `data.gt_points` | 10,000 | HOF 主文："O contains 10,000 points sampled from the surface" |
| batch size | 1 | `train.batch_size` | 1 | 补充材料 A.2 |
| 优化器 / 学习率 | Adam / 1e-5 | `optim.*` | Adam / 1e-5 | §3.2 + 补充材料 A.2 |
| epochs | 5 | `train.epochs` | 5 | 补充材料 A.2 |
| 每 epoch 视角 | 全部 24 个 | `data.train_views` | `null`（全部） | 补充材料 A.2 |
| λ_C / λ_G | 1.0 / 0.1 | `loss.*.weight` | 1.0 / 0.1 | §3.2 |
| weight decay | 未提及 | `optim.weight_decay` | 0 | — |
| soft geodesic 的 k | 未说明 | `loss.geodesic.knn` | 3 | Eq. 4–7 的 kNN 数（假设） |
| RBF 带宽 | 单位带宽（`exp(−(d²+d²))`） | `loss.geodesic.sigma` | 1.0 | Eq. 6 |
| 测地线图顶点数 | "dense sampling / triangulation" | `data.geo_points` | 2000 | 精度/成本折中（见 §5） |
| 测地线图 kNN | 未说明 | `data.geo_knn` | 10 | 连通性检查会自动增大 k |
| 评估采样点数 | 100,000 | `eval.num_points` | 100,000 | §4.1 |
| 评估视角 | 第一张 | `eval.view` | 0 | OccNet 测试用 `000.jpg` |
| 法向邻域 k | 未说明 | `eval.normals.knn` | 30 | PCA 邻域 |
| 图表数（网格） | 20 | `apps.mesh.charts` | 20 | 补充材料 B |
| 网格拟合步数 | 100 | `apps.mesh.steps` | 100 | 补充材料 B |

---

## 3. 损失函数：实现与验证

### 3.1 Chamfer 损失（Eq. 1）

```
L_C(X, Y) = (1/|X|) Σ_x min_y ||x−y||² + (1/|Y|) Σ_y min_x ||y−x||²
```

`geohof/losses/chamfer.py::chamfer_terms` 分块计算两个方向的最近邻距离，**先平方再求均值**
（不是"均值的平方"；单元测试 `tests/test_losses.py::test_chamfer_analytic` 覆盖）。

### 3.2 Soft geodesic 损失（Eq. 2–7）

对每个预测点 `x_i` 在 GT 点集 `X*` 中取 k 近邻 `Λ(x_i)`，路径置信度

```
γ_pq = exp(−(||x_i − v_i^p||² + ||x_j − v_j^q||²))          (Eq. 6)
α_pq = γ_pq / Σ_{p',q'} γ_p'q'                              (Eq. 4)
g(x_i, x_j) = Σ_{p,q} α_pq · D(v_i^p, v_j^q)                (Eq. 7)
L_G = (1/|Z|²) Σ_{i,j} ( ||z_i − z_j||₂ − g(x_i, x_j) )²    (Eq. 2)
```

因为 `γ` 是两个核的乘积，归一化也因子化：

```
α_pq = softmax_p(−||x_i − v_i^p||²) · softmax_q(−||x_j − v_j^q||²)
```

于是 `g = A · (A @ D)ᵀ`（`A` 为每行 k 个非零的软对应矩阵），复杂度从
`O(|Z|²k²)` 降到 `O(|Z|²k)`。实现见 `soft_geodesic_distances`，并在
`tests/test_losses.py::test_soft_geodesic_matches_brute_force` 中与按 Eq. 4–7 逐对
暴力求和的结果比对（误差 < 1e-5），确保因子化没有改变数学定义。

`D` 由 GT 点云上的 kNN 图 + Dijkstra 全源最短路得到（`geohof/data/geodesic.py`），
与论文 §3.3 完全一致；孤立连通分量会自动用最近点对连接，避免 `inf`。

---

## 4. 评价指标的精确定义

论文沿用 OccNet（Mescheder et al., CVPR'19）的评测协议。OccNet 的
[`im2mesh/eval.py`](https://github.com/autonomousvision/occupancy_networks/blob/master/im2mesh/eval.py)
给出了权威定义：

```python
completeness = mean_{y ∈ GT} min_{x ∈ pred} ||y − x||       # GT → 预测
accuracy     = mean_{x ∈ pred} min_{y ∈ GT} ||x − y||       # 预测 → GT
chamfer_L1   = 0.5 * (completeness + accuracy)
```

并且论文原文明确：

> "Like Fan et al. we use **1/10 times the maximal edge length** of the current object's
> bounding box as unit."

由于数据集把 bbox 最长边归一化为 1，**表格数值 = 0.5·(两个方向的平均欧氏距离) × 10**。
本仓库默认 `eval.chamfer.mode=l1`、`scale=10`，并在 `ChamferMetric` 中做 `0.5` 平均。
（可选 `mode=l2` 输出均方距离，此时单位是 (1/10)²，×100。）

**法向一致性**（论文 Eq. 8；OccNet 实为对称版本）：

```
Γ = 0.5 · mean_{y∈GT} |n_y · n_{θ(y)}| + 0.5 · mean_{x∈pred} |n_x · n_{θ(x)}|
```

`θ(·)` 是最近邻对应；`|·|` 处理法向符号翻转。本仓库默认 `symmetric=True`。

**聚合方式**：论文的 "mean" 行是 **13 个类别均值的算术平均**（不是 8,751 个物体的加权平均）。
`geohof/evaluate.py` 输出中的 `category_mean` 即该值；`overall` 是逐物体平均（参考用）。

**法向估计**（Table 2 的两列）：

1. 从预测的 100k 点中，为每个点找 k=30 邻居——`Ours (Euc)` 在 R³ 中找，
   `Ours (Geo)` 在 12 维嵌入 `z=[x;w]` 中找（即用学习到的测地线度量）；
2. 对邻居的 **3D 坐标**做 PCA，取最小特征值对应特征向量作为法向；
3. 与 GT 的逐面法向做 `|dot|` 平均。

实现：`geohof/metrics/normals.py::estimate_normals` / `normal_consistency`。

---

## 5. 测地线图：精度与成本

论文没有给出 `X*` 的规模。我们用 2000 个 GT 表面点建 kNN 图（k=10）并做全源 Dijkstra：

| GT 点数 G | 全源 Dijkstra（CPU，实测） | D 矩阵（float32） |
|---|---|---|
| 1000 | ≈ 0.11 s | 4 MB |
| 2000 | ≈ 0.46 s | 16 MB |
| 3000 | ≈ 1.2 s | 36 MB |

每个物体只算一次（其 24 个视角共享），由 `data.geo_cache_size` 控制 worker 内 LRU
（默认 8 个物体），并通过共享内存传给主进程；主进程再用 `GeoCache` 缓存到 GPU，
避免每步重复传输 16 MB。

**为什么不用 100k 点建图？** 全源 Dijkstra 是 `O(n² log n)` 量级，100k 点不可行；
论文本身也说 GT 测地线可以来自 "very dense sampling **或** surface triangulation"，
2000 点是精度/成本折中。若需要更高精度，可增大 `data.geo_points`（注意成本按平方增长）。

---

## 6. 计算成本与显存

实测环境：RTX 4060 Laptop 8GB（低于目标 VGPU 32GB），224×224、1000 预测点、G=2000。

| 项目 | 实测 |
|---|---|
| 参数量 | 15.82 M（encoder 11.18 M + HOF 4.64 M + 0 显式 mapping），θ = 35,084 |
| 训练峰值显存 | **0.34 GiB**（fp32）/ 0.36 GiB（bf16） |
| 单步时间 | 37 it/s（fp32）、27 it/s（bf16，小 batch 下 autocast 有额外开销） |
| 每 epoch | 735,864 步 → 约 5.5 h（37 it/s） |
| 5 epochs 单卡 | 约 28 h（V100 32GB 预计相近或略快，fp16 可用） |
| 评估（100k 点） | 约 10–20 s/物体（两个法向空间）；单进程全测试集 1–2 天 |

**建议**：完整复现用 1 张 V100 训练（约 30 h），评估用 `eval_shards.sh` 在 4–8 个
进程/GPU 上并行（`NUM_SHARDS=8`，约数小时）。32GB 显存下可以同时跑训练 + 评估。

---

## 7. 复现步骤清单

- [ ] **环境**：`python scripts/check_env.py` 全部 PASS（CUDA、BLAS、autocast）。
- [ ] **数据**：下载 73.4 GB OccNet ShapeNet；`scripts/prepare_shapenet.py` 生成 manifest，
      确认 train/val/test 数量为 30,661 / 4,371 / 8,751（`--max-models` 时会少于该值）。
- [ ] **单批过拟合检查**（可选但推荐）：取 1 个物体、固定视角，训练 200 步，
      Chamfer 应显著下降；用于确认数据/损失/反传链路正常。
- [ ] **训练 Geo-HOF**：`scripts/train.sh`，5 epochs；确认日志中 chamfer 与 geodesic
      都平滑下降（geodesic 权重 0.1，数值通常比 chamfer 小 1–2 个量级）。
- [ ] **Table 1 / 2**：用 `last.pt` 在 test split 上评估（100k 点、view 0），
      取 `category_mean` 行填表。
- [ ] **Table 3**：`apps/mesh.py --charts 20 --steps 100`，对每个类别抽样若干物体，
      汇总 Chamfer / Normal。
- [ ] **Table 4 / Figure 6**：训练 `configs/hof_ablation.yaml`（λ_G=0），
      对比 Chamfer / Normal；用 `apps/geodesic_error.py` 画两条误差曲线。
- [ ] **Figure 4 / 5**：`apps/charts.py` 选一个 airplane/table，输出彩色图表分解与 t-SNE。
- [ ] **记录**：把数字填入 README §8 的表格，并保留 `runs/*/config.yaml`、`metrics.json`。

---

## 8. 结果记录模板

建议每个实验保存一份 `runs/<name>/RESULTS.md`：

```markdown
# 实验: geohof (paper.yaml)
- commit:
- 数据: OccNet ShapeNet, train/val/test = 30661/4371/8751
- 训练: 5 epochs, batch 1, lr 1e-5, λ_C=1.0, λ_G=0.1, K=9, k=3, G=2000
- 耗时: __ h/epoch, 总 __ h, GPU: V100 32GB × __
- checkpoint: last.pt

## Table 1 (Chamfer-L1 ×10, category mean)
| category | 论文 | 本复现 | Δ |
| ... |

## Table 2 (Normal, category mean)
| category | 论文 Geo | 本复现 Geo | 论文 Euc | 本复现 Euc |

## 复现差距分析
- 期望: 0.141 / 0.828
- 实际: ...
- 可能原因: 编码器 backbone 未知、训练细节未知、测地线图密度、数据版本等
```

---

## 9. 与论文的已知差异与风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 编码器 backbone 未公开（仅"CNN / 512-d / 从头训练"） | Chamfer 可能有 ±0.01 量级差异 | 默认 ResNet-18（与 OccNet 同族）；可换 backbone 对照 |
| K=9 来自 Figure 1 标注，正文只说 K | 提升维度/法向结果 | 配置可改；报告中注明出处 |
| soft geodesic 的 k 未说明 | 距离目标平滑程度 | 默认 3；可做 k∈{1,3,5} 敏感性实验 |
| 测地线图密度未说明 | 测地线目标精度 | 默认 2000 点；可增大 |
| 每步点数/GT 点数未说明 | 收敛速度与最终精度 | 采用 HOF 的 1000/10000 |
| 论文固定 5 epoch、无早停 | 用 `best.pt` 会高于/低于论文 | 复现用 `last.pt` |
| OccNet 数据点云 bbox 略大于单位立方体 | Chamfer 绝对值 | 与 OccNet/论文一致，不做二次归一化 |

**理论上可以对齐到什么程度？** 论文报告的是在 8,751 个测试物体上的类别均值。在完全相同的
数据、编码器族与训练预算下，本复现应落在论文数值附近（Chamfer 0.14 左右，法向 0.82–0.83）；
若编码器或测地线密度更弱，Chamfer 可能升到 0.16–0.2，法向降到 0.80 左右——这属于可解释的
复现差距，而不是实现错误。建议在报告中如实记录并分析。

---

## 10. 验证：单元测试覆盖了什么

`python -m pytest tests -q`（26 个测试）：

| 测试 | 验证内容 |
|---|---|
| `test_geodesic.py` | 直线图距离精确、断连分量自动连接、球面图距离逼近大圆（中位相对误差 < 5%） |
| `test_losses.py` | Chamfer 解析解（L1/L2）、梯度存在、soft geodesic 与 Eq. 4–7 暴力解一致、等距嵌入时损失为 0 |
| `test_model.py` | 映射网络参数数公式、前向形状、chunked `predict` 与一次性 `forward` 一致、采样域 |
| `test_data.py` | 合成数据形状、测地线矩阵对称/对角为零、manifest 读取、分片（sharding）、collate |
| `test_normals.py` | 平面法向、测地邻域避免"短路"（双层面）、法向一致性符号不变性 |
| `test_train_smoke.py` | 端到端训练 3 步 + checkpoint + 评估 + JSON 输出 |
| `test_config.py` | YAML 合并、点号覆盖、只读语义 |

这些测试保证：公式实现正确、数据管线可运行、训练/评估链路闭环。**训练收敛性**无法用单元
测试保证，需要用真实数据跑完整实验。

---

## 11. 可扩展实验（可选）

- **测地线图密度消融**：`data.geo_points ∈ {500, 1000, 2000, 4000}`，看 Table 1/2 变化。
- **K 的消融**：`model.lifting_dim ∈ {3, 6, 9, 12}`。
- **k 的敏感性**：`loss.geodesic.knn ∈ {1, 3, 5, 10}`。
- **λ_G 扫描**：`loss.geodesic.weight ∈ {0.01, 0.1, 1.0}`（0 即 Table 4 的 HOF 基线）。
- **图表数**：`apps.mesh.charts ∈ {6, 12, 20, 40}`。

这些实验都可以用同一套 config 覆盖，无需改代码，适合写进课程报告的分析章节。
