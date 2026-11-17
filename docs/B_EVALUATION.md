
# B 组交付说明：数据校验、评测协议与本地验证

> **当前交付状态（重要声明）**
> 本轮仅完成**数据校验、指标口径核对、分片评估代码与本地程序验证**。正式 ShapeNet 数据与主训练 checkpoint 尚未就绪，**本文档不包含论文 Table 1/2 的复现成绩**。文末合成数据的数值仅用于验证程序逻辑，严禁作为论文实验结果引用。

---

## 0. 团队职责边界

| 角色 | 核心职责 | 约束边界 |
| :--- | :--- | :--- |
| **B（本交付方）** | 提供数据读取校验、分片评测代码及指标口径说明 | **不改动**模型结构、训练超参及 A 组的训练方法 |
| **D（实验执行方）** | 准备正式数据、执行全量审计、运行分片评测并归档产物 | 必须通过审计与合并校验；不得使用截断或合成数据交差 |
| **E / F（报告撰写方）** | 确定报告表格结构、提取指标制表并撰写结果分析 | 严格区分“原论文报告”与“本组复现”口径，注明复现假设 |

---

## 1. D 组操作指南（一）：数据准备与全量审计

### 1.1 运行准备与审计命令
请在**项目根目录**且**依赖已安装的 Python 环境**中依次执行以下两步（正式数据到位后运行）：

```bash
# 第一步：生成 manifest 元数据
python scripts/prepare_shapenet.py \
  --source /data/ShapeNet \
  --out /data/ShapeNet/geohof_meta

# 第二步：执行全量数据审计（子集验证时可省略 --paper-counts）
python scripts/validate_manifest.py \
  --root /data/ShapeNet \
  --manifest-dir /data/ShapeNet/geohof_meta/manifest \
  --views 24 \
  --min-points 100000 \
  --paper-counts \
  --output outputs/data_audit.json

```

### 1.2 脚本能力与审计准入标准

* **接口与字段校验：** manifest 保留 `id / category / images / gt / gt_normals` 接口。加载时强制检查必需字段、重复 ID、重复图片路径及请求视角是否存在；读取 GT 时检查非空 `(N, 3)`、无 `NaN/Inf`、法向与点一一对应且非零。
* **目录与视角处理：** `prepare_shapenet.py` 拒绝同 split 重复或跨 split 泄漏的 ID；支持无 `.lst` 的 JSON split 目录并正确应用类别过滤；视角严格按数字索引识别，缺失中间视角时不会将后续图片顺延顶替。
* **全量审计通过条件：**
* 逐一解码检查所有图片与点云文件，确认无跨 split ID 泄漏、无重复文件路径、点云位于归一化单位立方体附近（记录最大边范围，不会擅自重新缩放输入）。
* 启用 `--paper-counts` 时，要求 `train / val / test` 样本数严格等于 **`30,661 / 4,371 / 8,751`**，且各自包含完整的 **`13` 个类别**。
* 审计失败将返回非零退出码，且不会生成新的成功报告。



### 1.3 D 组数据阶段红线与人工抽检要求

* **严禁正式启用 `--allow-missing-views`：** 该参数仅接受从 `000` 开始的连续前缀（用于调试），正式评测严禁开启。
* **留意跳过物体的警告：** `prepare_shapenet.py` 遇到不完整物体时可能会跳过，**必须检查终端 warning 与最终审计计数**，严禁将存在缺失物体的子集结果标为“全测试集”。
* **必须人工抽样目检：** 审计脚本无法仅凭数值证明图片与点云在语义上属于同一物体，也不会通过文件内容哈希识别重命名副本。**正式数据到位后，D 必须人工抽样查看图-点对应关系。**

---

## 2. D 组操作指南（二）：分片评测与结果归档

### 2.1 运行评测命令

在**全量数据审计通过**后，替换 `CHECKPOINT` 路径并执行以下命令（**无需为 Euc 和 Geo 分别训练两个模型**，单次评测会同时输出两项指标）：

```bash
CONFIG=configs/paper.yaml \
DATA_ROOT=/data/ShapeNet \
META=/data/ShapeNet/geohof_meta/manifest \
CHECKPOINT=/path/to/main_training/last.pt \
NUM_SHARDS=4 \
OUT_DIR=outputs/main_test \
bash scripts/eval_shards.sh data.num_workers=2

```

* **环境与设备控制：** 可通过 `PYTHON=/path/to/python` 指定解释器；CPU 演练可设 `DEVICE=cpu`。脚本默认尊重外部已设置的 `CUDA_VISIBLE_DEVICES`。
* **资源与工期评估：** 每个评测进程可能占用多核运行 KD-tree 搜索。D 应根据服务器 CPU/GPU 资源合理调整 `NUM_SHARDS` 与 `data.num_workers`，**不要直接按代码注释中的时间估算承诺工期**。

### 2.2 采样确定性与合并校验红线

* **确定性采样与指纹记录：** 每个物体/视角独立使用固定随机种子，改变 `NUM_SHARDS` 或 `batch_size` 不会影响预测点采样结果。输出 JSON 会自动记录 `checkpoint SHA256`、源 `manifest` 内容摘要、代码摘要、评测配置、实际评测 ID/视角及预期数量。
* **安全合并机制：** 合并脚本仅合并本次命令指定的分片文件，**不会**误把输出目录中残留的旧分片通配进来。
* **以下情况会被合并脚本自动拒绝（硬性报错）：**
1. 缺失分片、重复分片，或存在重复的物体/视角；
2. 各分片间的模型权重、数据摘要、代码版本或评测协议不一致；
3. 样本计数错误、指标字段缺失，或指标中出现 `NaN` / `Inf`；
4. **未评完整个分片：** `--max-objects` 仅为单次调试工具，生成的截断分片严禁当作完整实验合并；
5. **历史旧版 JSON：** 缺少上述校验摘要字段的旧结果无法合并，必须重新评测（不再猜测权重或样本数）。



### 2.3 D 组最终交付物与成功判据

* **必须归档并回传的文件：**
* 全部分片文件（`shard_*.json`）
* 合并结果（`merged.json`、`merged.csv`）
* 全量数据审计报告（`outputs/data_audit.json`）及底层数据版本号（注：`manifest` 摘要不包含底层图片/点云文件内容，原始数据版本需单独登记）
* 主训练 `checkpoint` 及完整的 `run_dir`
* 实际执行的完整命令与运行日志


* **评测成功判据：** 所有子进程退出码均为 `0`、分片合并校验通过、正式 `test` 集评测总数严格为 **`8,751`** 且 **`13` 类齐全**（模型精度高低另行分析）。

---

## 3. E / F 组操作指南：指标口径与制表规范

### 3.1 评测指标定义（对齐 OccNet 协议）

2026-11-17 核对的官方参考实现（链接指向动态 `master`，本轮仅核对当日版本实现，未将源码拷入本项目）：

* [OccNet im2mesh/eval.py](https://github.com/autonomousvision/occupancy_networks/blob/master/im2mesh/eval.py)：双向最近邻欧氏距离平均；法向归一化后取绝对点积，再对双向取平均。
* [OccNet eval_meshes.py](https://github.com/autonomousvision/occupancy_networks/blob/master/eval_meshes.py)：先按物体类别统计均值，再对各类别均值取无权平均。

设单向距离为 $\text{accuracy} = \text{mean}_{\text{pred}} \min_{\text{GT}} \|p - g\|_2$，$\text{completeness} = \text{mean}_{\text{GT}} \min_{\text{pred}} \|g - p\|_2$：

| 输出字段名 | 本项目采用的计算定义 | 报告用途与方向 |
| --- | --- | --- |
| **`chamfer`** (`paper` 配置) | `10 × 0.5 × (accuracy + completeness)` | **Table 1 主指标**（越小越好） |
| **`chamfer_l2`** (显式 `both` 模式) | 双向平方距离均值的平均 `× 100` | **仅作诊断，严禁混作 Table 1** |
| **`normal_euclid`** | 三维欧氏邻域 PCA 法向，双向最近邻绝对点积平均 | **Table 2 的 `Euc`**（越大越好） |
| **`normal_geo`** | 完整嵌入 `[x, w]` 中找邻居，在对应三维坐标上 PCA；算双向一致性 | **Table 2 的 `Geo`**（越大越好） |
| **`category_mean`** / CSV `mean` | 各类别均值的无权平均 | **报告表格的 `mean` 行** |
| **`overall`** / CSV `object_mean` | 全部测试物体的整体平均 | 辅助统计（需单独标识） |

> **公式细节辨析：** `chamfer`（Chamfer-L1）的单点距离仍是**欧氏 L2 范数**，并非坐标绝对值相加的曼哈顿距离；同时，训练阶段使用的平方 Chamfer loss 与上述报告指标也不同。

### 3.2 论文歧义与正式评测超参（报告披露要求）

1. **原论文公式歧义声明：** 用户提供的 arXiv v1 在 Eq.2 与评测描述中使用平方距离双向和，Eq.8 的法向公式也偏向单向，与 OccNet 比较协议不完全一致。**当前复现统一采用 OccNet 比较口径，报告中必须明确注明这一选择，不能宣称原论文无歧义。**（注：指标中的 `×10` 缩放源自论文对 `1/10` 包围盒单位的说明，并非 OccNet 函数自带；公式核对完成不代表已重现论文数值。）
2. **正式评测固定超参：**
* 采样点数：预测点 **`100,000`** 个，GT 点 **`100,000`** 个（普通加载器在 GT 不足时会进行有放回采样以支持 smoke 测试，因此正式实验前必须通过 `--min-points 100000` 审计，防止把重复采样误当作 100k 个原始点）。
* 固定视角：`eval.view=0`
* 法向空间：`eval.normals.space=both`
* 法向 PCA 邻居数：`knn=30`（原论文未披露此参数，属于本组复现假设，需在报告中注明）。



### 3.3 制表与数据引用规范

* **取数来源：** 直接从 `merged.json` 的 `per_category` 提取三列指标，并取 `category_mean` 作为汇总行；若使用 `merged.csv`，注意其中的 `mean` 对应类别平均，而 `object_mean` 为全物体平均，不可混淆。
* **标签隔离：** 表格中引用原论文的对比方法数值必须明确标注为“原论文报告”**，本组实验产出必须标注为**“本组复现”，严禁混用。

---

## 4. 附录：B 组本地验证记录（仅证明程序正确性）

本轮使用既有合成数据 `data/synth` 与权重 `runs/smoke_20261117-025847/last.pt` 完成全链路程序验证：

1. **Manifest 审计验证：** 覆盖 48 个物体（`train/val/test` 各 16 个）、8 视角、每文件不少于 100k GT 点，审计通过。
2. **分片等价性验证：** 在 `test` 集 16 个物体上（128 预测点、256 GT 点，同时计算 Euc/Geo），单进程评测与 2 分片合并评测的总体及各类别统计最大绝对误差为 **`1.11e-16`**。
3. **单元测试与回归覆盖：** 运行 `python -m pytest tests -q` 共 **55 项全部通过**（含本轮新增 **21 项回归测试**）；`git diff --check` 与 shell 语法检查均通过。回归测试已覆盖：可手算的 Chamfer 缩放、非对称几何体的法向双向平均、不等类别数量合并、跨 split 数据泄漏、缺失视角、非法/零法向、不完整或混合配置分片、采样可重复性。
4. **训练链路 Smoke 验证：** 使用 `configs/smoke.yaml` 设置 `train.epochs=3 train.max_steps=40` 跑通 40 步（调整 epoch 仅为凑足 40 步，未改动正式训练配置），训练与验证指标均为有限值，checkpoint 正常写入 `outputs/b_validation/train_smoke/`。
5. **本地验证证据路径（已被 `.gitignore` 忽略）：**
* `outputs/b_validation/manifest_audit.json`
* `outputs/b_validation/single.json`
* `outputs/b_validation/sharded/merged.json`
* `outputs/b_validation/shard_equivalence.json`



> **未验证项提示：** 真实 ShapeNet 的图文-点云配对准确性、完整 100k 点评测的实际耗时与显存开销、以及最终复现成绩均尚未验证。此外，训练阶段 kNN 图的连通分量连接、图密度与法向 $k$ 值等复现假设仍沿用 A 组现有实现。
