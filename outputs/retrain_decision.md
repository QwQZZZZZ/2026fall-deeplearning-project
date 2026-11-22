# 要不要停掉当前训练、改用 paper_stable 重训

2026-11-19 04:16。现有 `runs/geohof` 训练没有停。请看完下面两组数再决定。

## 结论（供决定）

`epoch_002.pt` 的权重可用。爆炸来自 batch size 为 1 时 BatchNorm 的 train/eval 不一致，不是映射网络把点学飞了。

推理时改用每张图自己的 BN 统计（`--bn-batch-stats`）后，测试集前 50 个物体的 Chamfer 是 **0.153**。论文 13 类平均是 **0.141**。这 50 个全是飞机，不能填 Table 1/2，但坐标回到了物体尺度（约 0.5），没有再出现绝对值 8–12。

建议：**不要停当前训练**。它已经跑了约一半，同一套权重以后评测时加上 `--bn-batch-stats` 即可，报告里写明这是 batch=1 的推理修正。`configs/paper_stable.yaml` 留作有空余机器时的从头对照，不替换这条已经在跑的进程。

## 1. 诊断：同一批图，eval 爆炸、train 正常

命令（没有加 `--use-batch-stats`。那个开关会先关掉 running stats，后面的 eval/train 对比和 `--recalibrate-bn` 就都失效了）：

```bash
cd /root/2026fall-deeplearning-project
python scripts/diagnose_run.py --checkpoint runs/geohof/epoch_002.pt --split val \
    --num-objects 16 --recalibrate-bn 64 \
    data.root=/root/autodl-tmp/data/ShapeNet \
    data.manifest_dir=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest
```

验证集不打乱，这 16 个是 manifest 最前面的 16 架飞机。每物体 1 万个预测点。完整输出在 `outputs/diagnose_epoch002.log`。

| 模式 | 平均 Chamfer（论文口径 ×10） | 预测坐标最大绝对值 |
| --- | --- | --- |
| eval（BN running stats） | 4.672 | 最大 5.50，16 个里有 8 个超过 2 |
| train（每张图自己的统计） | 0.189 | 全部在 0.50–0.58 |

逐物体上，train 模式没有一个飞出物体。eval 模式最差的两架是 Chamfer 10.74 和 9.59。

用 64 张训练图重估 BN running stats 之后，eval Chamfer 从 4.672 降到 **2.413**，没有回到 train 模式的 0.189。只重校准、不加 `--bn-batch-stats`，不够用来填表。

## 2. 按 BN 修正评现有权重

```bash
python -m geohof.evaluate --checkpoint runs/geohof/epoch_002.pt --split test \
    --max-objects 50 --bn-batch-stats \
    --output outputs/eval_epoch002_bn50.json \
    data.root=/root/autodl-tmp/data/ShapeNet \
    data.manifest_dir=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
    data.num_workers=2
```

`data.num_workers=2` 是为了不和正在训练的 8 个 worker 抢 CPU。测试集同样不打乱，这 50 个全是飞机 `02691156`。预测点和真值各 10 万，88 秒，1.76 秒/物体。结果在 `outputs/eval_epoch002_bn50.json`。

| 指标 | 这 50 架飞机 | 论文 13 类平均 |
| --- | --- | --- |
| Chamfer | 0.153 | 0.141 |
| 法向 Geo | 0.729 | 0.828 |
| 法向 Euc | 0.656 | — |

法向仍低于论文。样本只有一类、只有 50 个，不能写成复现成绩。它说明的是：加上 `--bn-batch-stats` 之后，`epoch_002.pt` 不再把点云抛出物体。

## 3. 当前训练还在跑

`configs/paper.yaml`，2026-11-18 02:12 启动，进程还在。04:16 的进度：

- 第 **1,795,650 / 3,679,320** 步，第 3 个 epoch 约 **44%**，总进度约 **49%**
- 约 17–20 it/s。这一 epoch 还要大约 6 小时，5 个 epoch 全部结束还要大约 **29 小时**
- 训练 loss（平方 Chamfer）约 0.00321，仍在下降
- 权重：`epoch_001.pt` / `best.pt`（11-18 12:26），`epoch_002.pt`（11-18 23:31），`last.pt` 训练中更新

这条进程是旧代码启动的，拉取 `9adc302` 不会改变它。它仍然用 BN running stats 做验证，所以后面的验证 Chamfer 还可能很高。那是评测方式的问题，不代表要丢掉权重。正式表格用 5 个 epoch 结束后的 `last.pt`，评测命令加 `--bn-batch-stats`。

## 4. 两个选项

**A. 留着当前训练（建议）**

不再花约 50 小时从头训。结束后对 `runs/geohof/last.pt` 做全测试集评测，必须带 `--bn-batch-stats`。8,751 个物体、单进程大约 8 小时，这台机器只有一张 GPU，不要开多个 shard。报告里写明：batch size 为 1，推理时 BN 使用每张图自己的统计，而不是 running average。

**B. 停掉，改用 `configs/paper_stable.yaml` 重训**

这条配置关掉 AMP、`bn_track_stats=false`、梯度裁剪 1.0，编码器改为 ImageNet 预训练。验证集会打乱，并且每次看 256 个物体。命令：

```bash
# 先确认当前训练可以停，再执行
bash scripts/train.sh --config configs/paper_stable.yaml data.num_workers=8
```

`paper_stable.yaml` 里的 `data.root` 仍是占位路径，实际要和现在一样传入：

```bash
DATA_ROOT=/root/autodl-tmp/data/ShapeNet \
META=/root/autodl-tmp/data/ShapeNet/geohof_meta/manifest \
RUN_DIR=runs/geohof_stable \
bash scripts/train.sh --config configs/paper_stable.yaml data.num_workers=8
```

代价是当前约 49% 的进度作废，再花大约两天。预训练编码器也和论文未写明的实现不同，需要在报告里另作说明。服务器上若没有 torchvision 的 ImageNet 权重，要改 `model.encoder.pretrained=false`。

## 需要同学定的一件事

选 A 还是 B。当前进程在得到答复前继续跑。
