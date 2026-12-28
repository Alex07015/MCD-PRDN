<h1 align="center">Multitask Conditional Diffusion Model for Accelerating Infrared Spectroscopic Workflows of FFPE Bio-samples</h1>

<p align="center">
  Jianhao Zhang<sup>1,*</sup>, Bingsen Xue<sup>1,*</sup>, Mingcheng Gu<sup>1</sup>, Yizhe Yuan<sup>1</sup>, Ziyin Zhao<sup>2</sup>, Bing Han<sup>6</sup>, Minghui Liang<sup>7</sup>, Cheng Jin<sup>1, 3, 4, 5,#</sup>, Chongzhao Wu<sup>1,#</sup>
</p>

<p align="center">
  <a href="assets/annotated_denoise.gif"><img src="assets/annotated_denoise.gif" width="49%" alt="去噪扫描与 MCD-PRDN 输出对比"></a>
  <a href="assets/annotated_dewax.gif"><img src="assets/annotated_dewax.gif" width="49%" alt="去石蜡扫描与 MCD-PRDN 输出对比"></a>
</p>

一个条件 DDPM 使用同一套权重处理两种任务。模型接收观测光谱、当前扩散状态、时间步和任务标签，通过共享的一维 U-Net 预测噪声。推理时切换任务标签即可，无需重新加载模型。

| 任务 | 标签 | 观测光谱 | 目标光谱 |
| --- | --- | --- | --- |
| 去噪 `denoise` | 0 | 含噪光谱 | 干净光谱 |
| 去石蜡 `dewax` | 1 | 含石蜡光谱 | 无石蜡光谱 |

[模型实现](models/diffusion.py) · [预训练权重](checkpoints/ddpm.pt) · [评估脚本](evaluate.py) · [训练脚本](train_diffusion.py) · [训练配置](config/diffusion.yaml)

## 快速评估

在仓库根目录运行。已验证的环境为 Python 3.10、PyTorch 2.6.0 和 CUDA 11.8。脚本优先使用 CUDA，也支持 CPU。

```bash
python -m pip install -r requirements.txt
```

默认权重 `checkpoints/ddpm.pt`（约 54 MiB）包含模型参数和推理配置。**测试数据由 Git 忽略**，仅克隆仓库还需要自行准备对应任务的配对文件。评估无需训练数据。

| 评估范围 | 所需测试文件 | 命令 |
| --- | --- | --- |
| 两个任务 | 下列两个文件 | `python evaluate.py` |
| 仅去噪 | `test_data/denoise.pt` | `python evaluate.py --task denoise` |
| 仅去石蜡 | `test_data/dewax.pt` | `python evaluate.py --task dewax` |

可以指定设备、数据目录、权重和输出目录。例如，用自己的模型评估两个任务：

```bash
python evaluate.py --device cuda:0 --data-dir test_data \
  --checkpoint runs/ddpm/seed_42/best.pt --output runs/my_evaluation
```

### 测试数据格式

每个 `.pt` 文件保存一个由以下张量组成的字典。`N` 是光谱条数，输入与目标须逐行对应。[TestDataset](dataset/spectra.py) 根据任务名生成标签，直接读取已处理的光谱，不再加噪、叠加石蜡或插值。

| 键 | 形状 | 类型 | 内容 |
| --- | --- | --- | --- |
| `env_spec` | `[N, 512]` | float32 | 模型输入 |
| `gt_spec` | `[N, 512]` | float32 | 参考光谱 |
| `path` | `[N]` | int64 | 原始样本编号 |

已有上述文件时可跳过 [prepare_test.py](prepare_test.py)。该脚本用于从原实验归档重新导出两份测试文件。通过 `--source` 指定包含 `denoise_*inputs.npz` 和 `dewax_*inputs.npz` 各一份的目录，通过 `--reference` 指定用于校验目标谱的参考张量文件。导出会覆盖 `test_data/` 下的同名文件。

### 结果与复现

默认结果写入 `runs/evaluation/`。每个任务生成三份文件，重复运行会覆盖同名结果。

| 文件（以去噪为例） | 内容 |
| --- | --- |
| `denoise_predictions.npy` | 按输入顺序保存的预测光谱 |
| `denoise_metrics.csv` | 样本编号和逐条光谱的五项指标 |
| `denoise_summary.csv` | 各指标的均值、样本标准差和有效样本数 |

下表为预训练权重在原实验配对数据上的指标均值，每个任务 1,140 条光谱。先逐条计算指标，再对有限值取平均。RMSE 和 MAE 越低越好，其余指标越高越好。

| 任务 | Pearson | Cosine | Spearman | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 去噪 | 0.974438 | 0.979406 | 0.967131 | 0.007257 | 0.005639 |
| 去石蜡 | 0.964460 | 0.966111 | 0.956199 | 0.004621 | 0.003896 |

评估从权重配置读取扩散步数（预训练模型为 200 步）。默认 `--batch-size 114`、`--seed 42`，不打乱样本。每批采样种子为 `seed + 任务标签 × 100000 + 批次序号`，批次从 0 开始。改变样本顺序、批量大小、设备或软件版本可能改变结果。

> **数据重叠说明**　原实验两个任务共用的 1,140 条目标谱在插值至 512 点后，均可在原训练数据源中找到逐值相同的光谱。表中结果可用于核对历史实验复现情况，不能据此判断模型在独立样本上的泛化能力。

## 多任务训练

仓库提供 DDPM 训练流程。训练数据、训练集实现和数据增强需自行准备。两个任务可在同一批次联合训练，采样比例由外部 DataLoader 决定。模型使用任务嵌入和时间嵌入，以预测噪声与实际扩散噪声之间的均方误差作为损失。[独立 ResUNet](models/resunet.py) 仅保留对照模型定义，不参与此流程。

### 接入自己的数据

提供一个可导入的函数 `build_loader(config, seed)`，返回可重复迭代的 DataLoader。每批返回一个字典，其中 `gt_spec` 和 `env_spec` 是形状为 `[B, 512]` 的 float32 张量，`type` 是形状为 `[B]` 的 int64 任务标签。训练脚本会添加通道维度。

例如，如果函数位于自行提供的 `my_data.py` 中，可运行：

```bash
python train_diffusion.py --loader my_data:build_loader --device cuda:0
```

也可在 Python 中调用 `train_diffusion.train(config, loader, seed=42, device="cuda:0")`。训练默认使用 CUDA，可指定 `--device cpu`。使用 `--conf` 切换 YAML 配置，使用 `--seed` 设置初始种子。

### 配置与断点

[默认配置](config/diffusion.yaml) 设置 200 个扩散步、1,000 轮训练和建议批量大小 1,024。实际批量大小由加载器设置。训练使用 AdamW、50 轮学习率预热、余弦衰减和梯度裁剪。当前配置与预训练权重的历史训练设置有差异。

默认输出目录为 `runs/ddpm/seed_42/`，包含 `config.yaml`、`train.log` 和 `best.pt`。脚本按每轮的平均训练损失保存最佳模型。`patience: null` 关闭早停，设为正整数后，连续指定轮数未达到 `min_delta` 要求的改善幅度时停止训练。

添加 `--resume` 会从该运行目录的 `best.pt` 恢复模型和优化器，并从最佳轮次的下一轮继续。随机状态与早停计数会重新初始化。发布的 `checkpoints/ddpm.pt` 不含优化器状态，无法用于恢复原训练进度。
