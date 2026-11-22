# AutoDL 服务器实验记录（2026-11-18 至 2026-11-20）

这是一次在 AutoDL 上跑完的 Geodesic-HOF 复现。正式成绩看 [`outputs/test_eval_last_bn.csv`](outputs/test_eval_last_bn.csv)。训练中途日志里的验证 Chamfer（0.54、12.87、5.87、6.47、1.24）不是论文 Table 1。

权重和数据集没有放进这个分支。服务器上的文件是：

- 代码与本次结果：`/root/2026fall-deeplearning-project`
- 数据：`/root/autodl-tmp/data/ShapeNet`（OccNet `dataset_small_v1.1`，未上传）
- 权重：`runs/geohof/{epoch_001.pt … epoch_005.pt,last.pt,best.pt}`，每个约 182 MB（未上传）
- `best.pt` 等于 `epoch_001.pt`。论文复现用 `last.pt`（与 `epoch_005.pt` 同为 2026-11-20 08:57）

机器：RTX 4080 SUPER 32 GB，PyTorch 2.8.0+cu128，16 核。训练 `data.num_workers=8`。这次训练进程在拉取 `9adc302`（BatchNorm 修复）之前就启动了，所以 5 个 epoch 用的是旧代码。评测用的是拉取之后的代码。

## 先看哪个文件

| 想看什么 | 文件 |
| --- | --- |
| 论文 Table 1/2 对应的最终数字 | [`outputs/test_eval_last_bn.csv`](outputs/test_eval_last_bn.csv) |
| 同上，含全部 8,751 个物体的 id | [`outputs/test_eval_last_bn.json`](outputs/test_eval_last_bn.json) |
| 评测过程日志 | [`outputs/test_eval_last_bn.log`](outputs/test_eval_last_bn.log) |
| 5 个 epoch 的训练 loss 和中途验证 | [`outputs/train_geohof.log`](outputs/train_geohof.log) |
| 训练器自己写的一份日志、解析后的配置 | [`runs/geohof/train.log`](runs/geohof/train.log)、[`runs/geohof/config.yaml`](runs/geohof/config.yaml) |
| 数据审计 | [`outputs/data_audit.json`](outputs/data_audit.json) |
| 图像和点云是否配对 | [`outputs/spotcheck/`](outputs/spotcheck/) |
| 为什么验证 Chamfer 会到 12 | [`outputs/diagnose_epoch002.log`](outputs/diagnose_epoch002.log) |
| 当时留给同学的两份过程说明 | [`outputs/group_report.md`](outputs/group_report.md)、[`outputs/retrain_decision.md`](outputs/retrain_decision.md) |

`group_report.md` 和 `retrain_decision.md` 写于训练中途（11 月 19 日凌晨），里面的步数和「还没跑完」已经过时。最终数字以本文件和 `test_eval_last_bn.csv` 为准。

## 报告用图

图在 [`outputs/figures/`](outputs/figures/)。用的是测试集每个类别的第一个物体、view 0。物体 id 在 [`outputs/figures/manifest.json`](outputs/figures/manifest.json)。生成脚本是 `scripts/make_report_figures.py`，分 `photos`、`infer`、`plot` 三步，因为无卡容器内存只有 2 GB。

13 类各一张输入照片：

![13 categories](outputs/figures/dataset_categories.png)

同一架飞机的 24 个训练视角：

![24 views](outputs/figures/airplane_views.png)

`last.pt` 的编码器特征。中间是 ResNet-18 layer4 特征图在通道上的平均，右边是 512 维向量减去自身均值后排成 16×32。推理使用了 batch statistics。

![encoder features](outputs/figures/encoder_features.png)

这 13 张图的 512 维特征余弦相似度都在 0.91–0.99，所以色标收成 0.90–1.00，否则会看成一整片红色。对角线上是自己和自己。

![feature similarity](outputs/figures/feature_similarity.png)

输入、真值点云、以及 `last.pt` 的预测。点云在物体坐标系里，不是相机视角；预测只画了 8,000 个点，用来看形状，不是 100,000 点的表格指标。这四张的预测坐标最大绝对值都在 0.47–0.50。

![prediction versus ground truth](outputs/figures/prediction_vs_gt.png)

## 最终测试集结果

`runs/geohof/last.pt`，test split，8,751 个物体，预测点和真值各 100,000，`eval.view=0`，Chamfer 与法向 Euc/Geo 一起算。2026-11-20 15:35 开始，18:59 结束，12,238 秒，约 1.40 秒/物体。

评测加了 `--bn-batch-stats`：推理时 BatchNorm 使用每张图自己的统计，而不是 running average。batch size 为 1 时，训练用的就是每张图自己的统计；验证日志用的是 running stats，两者不是同一个函数。报告里需要写明这一点。

CSV 有两行汇总：

- `object_mean`：8,751 个物体直接平均
- `mean`：13 个类别各自平均之后，再对类别做不加权平均。论文 Table 1/2 的 mean 是这一种

| 指标 | 本实验类别平均 `mean` | 物体平均 `object_mean` | 论文 |
| --- | --- | --- | --- |
| Chamfer-L1 ×10 | 0.207 | 0.199 | 0.141 |
| 法向 Geo | 0.745 | 0.742 | 0.828 |
| 法向 Euc | 0.693 | 0.688 | 0.818 |

各类别 Chamfer（论文数字来自 arXiv:2006.07981 Table 1 的 Ours 列）：

| 类别 id | 类别 | 本实验 | 论文 |
| --- | --- | --- | --- |
| 02691156 | 飞机 | 0.145 | 0.099 |
| 02828884 | 长凳 | 0.180 | 0.122 |
| 02933112 | 柜子 | 0.192 | 0.134 |
| 02958343 | 汽车 | 0.133 | 0.100 |
| 03001627 | 椅子 | 0.256 | 0.173 |
| 03211117 | 显示器 | 0.270 | 0.193 |
| 03636649 | 台灯 | 0.340 | 0.229 |
| 03691459 | 音箱 | 0.280 | 0.206 |
| 04090263 | 步枪 | 0.137 | 0.096 |
| 04256520 | 沙发 | 0.216 | 0.162 |
| 04379243 | 桌子 | 0.199 | 0.145 |
| 04401088 | 电话 | 0.163 | 0.109 |
| 04530566 | 船 | 0.175 | 0.137 |
| mean | 类别平均 | 0.207 | 0.141 |

13 类的 Chamfer 都高于论文，大约高 0.03–0.11。台灯最高，0.340 对 0.229。法向的类别数字在 CSV 的 `normal_geo`、`normal_euclid` 列。

产生这个文件的命令：

```bash
cd /root/2026fall-deeplearning-project
python -m geohof.evaluate \
  --checkpoint runs/geohof/last.pt \
  --config configs/paper.yaml \
  --split test \
  --bn-batch-stats \
  --output outputs/test_eval_last_bn.json \
  data.root=/root/autodl-tmp/data/ShapeNet \
  data.manifest_dir=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
  data.num_workers=2
```

`--bn-batch-stats` 必须写在 `data.root=...` 前面，否则 argparse 会把后面的覆盖参数丢掉。

## 训练日志怎么读

`configs/paper.yaml`：5 epoch，batch size 1，24 个视角，Adam 1e-5，λ_C=1，λ_G=0.1。2026-11-18 02:12 启动，2026-11-20 08:57 结束，共 3,679,320 步。速度大约 17–22 it/s。

日志里有两种 Chamfer，不要混用：

- `epoch N train: chamfer=` 是训练损失，双向平方距离的平均，不乘 10
- `validation epoch K: chamfer=` 是论文口径的 L1 ×10，但只看了验证集里不打乱的前 128 个物体。manifest 按类别排列，所以这 128 个全是飞机、全是 view 0，并且用的是 BN running stats

| Epoch | 结束时间 | 训练 Chamfer（平方） | 验证 Chamfer（×10） | 法向 Geo / Euc |
| --- | --- | --- | --- | --- |
| 1 | 11-18 12:26 | 0.00656 | 0.544 | 0.689 / 0.649 |
| 2 | 11-18 23:31 | 0.00360 | 12.87 | 0.548 / 0.542 |
| 3 | 11-19 10:31 | 0.00314 | 5.87 | 0.586 / 0.568 |
| 4 | 11-19 22:14 | 0.00291 | 6.47 | 0.556 / 0.517 |
| 5 | 11-20 08:57 | 0.00273 | 1.24 | 0.560 / 0.527 |

训练 Chamfer 每个 epoch 都在下降。验证 Chamfer 在第 2 个 epoch 跳到 12.87，是因为少数图像在 running-stats 模式下生成的点云坐标到了 5–12，物体尺度大约只有 0.5，把 128 架飞机的平均值拉高。同一张图改用每张图自己的 BN 统计时，坐标回到 0.50–0.58。诊断记录在 [`outputs/diagnose_epoch002.log`](outputs/diagnose_epoch002.log)：16 架飞机，eval 平均 Chamfer 4.672，train 模式 0.189。

因此这次没有停训、也没有换成 `configs/paper_stable.yaml` 重训。正式表格用 5 个 epoch 结束后的 `last.pt`，评测时加 `--bn-batch-stats`。

启动训练的命令：

```bash
cd /root/2026fall-deeplearning-project
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
DATA_ROOT=/root/autodl-tmp/data/ShapeNet \
META=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
RUN_DIR=runs/geohof \
bash scripts/train.sh data.num_workers=8
```

## 正式训练之前的检查

这些数字只说明流程跑通了，不能写进 Table 1/2。

数据。manifest 数量与论文一致：train / val / test = 30,661 / 4,371 / 8,751，各 13 类，每物体 24 个视角。全量审计通过，见 [`outputs/data_audit.json`](outputs/data_audit.json)。包围盒最长边大约 0.08–1.11。官方点云是 float16，有 2,188 个物体的最大绝对坐标在 0.550–0.553，最大 0.5532。`scripts/validate_manifest.py` 的几何上限因此从 0.55 改成了 0.60。这只影响审计脚本，训练和评测没有按这个阈值丢样本。抽查图在 `outputs/spotcheck/{airplane,chair,car,lamp}.png`。

Smoke。`configs/smoke.yaml`，合成数据，32 步。验证 Chamfer 约 3.70。日志 [`outputs/smoke.log`](outputs/smoke.log)，配置 [`runs/smoke/config.yaml`](runs/smoke/config.yaml)。

200 步试跑。真实数据、`configs/paper.yaml`，`train.max_steps=200`。结束时训练 Chamfer 0.135，验证 Chamfer 1.37。日志 [`outputs/trial.log`](outputs/trial.log)。

100k 点耗时。用 `runs/trial/last.pt` 评了 4 个测试物体，11.3 秒，Chamfer 1.34。见 [`outputs/trial_eval_4.csv`](outputs/trial_eval_4.csv)。8 个物体的记录在 `outputs/trial_eval_8.*`。

`epoch_002.pt` 加 `--bn-batch-stats` 的 50 架测试飞机：Chamfer 0.153，法向 Geo/Euc 0.729 / 0.656，1.76 秒/物体。这 50 个全是飞机，见 [`outputs/eval_epoch002_bn50.csv`](outputs/eval_epoch002_bn50.csv)。

## 这个分支里没有的东西

- `runs/**/*.pt`：smoke、trial、geohof 的全部 checkpoint
- TensorBoard 事件文件 `runs/**/events.out.tfevents.*`
- ShapeNet 数据、zip、manifest 目录 `geohof_meta/`
- `outputs/.ipynb_checkpoints/`
