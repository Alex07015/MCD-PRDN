<h1 align="center">Multitask Conditional Diffusion Model for Accelerating Infrared Spectroscopic Workflows of FFPE Bio-samples</h1>

<p align="center">
  <a href="assets/stages_denoise_then_dewax.gif"><img src="assets/stages_denoise_then_dewax.gif" width="49%" alt="MCD-PRDN 先去噪再去石蜡"></a>
  <a href="assets/stages_dewax_then_denoise.gif"><img src="assets/stages_dewax_then_denoise.gif" width="49%" alt="MCD-PRDN 先去石蜡再去噪"></a>
</p>

<p align="center">
  <a href="assets/annotated_denoise.gif"><img src="assets/annotated_denoise.gif" width="49%" alt="含噪输入与 MCD-PRDN 去噪输出"></a>
  <a href="assets/annotated_dewax.gif"><img src="assets/annotated_dewax.gif" width="49%" alt="含石蜡输入与 MCD-PRDN 去石蜡输出"></a>
</p>

一个条件 DDPM 使用同一套权重处理两种任务。模型接收观测光谱、当前扩散状态、时间步和任务标签，通过共享的一维 U-Net 预测噪声。推理时切换任务标签即可，无需重新加载模型。

| 任务 | 标签 | 观测光谱 | 目标光谱 |
| --- | --- | --- | --- |
| 去噪 `denoise` | 0 | 含噪光谱 | 干净光谱 |
| 去石蜡 `dewax` | 1 | 含石蜡光谱 | 无石蜡光谱 |

[模型实现](models/diffusion.py) · [训练权重](checkpoints/ddpm.pt) · [评估脚本](evaluate.py) · [训练脚本](train_diffusion.py) · [训练配置](config/diffusion.yaml)

## 快速评估

```bash
python -m pip install -r requirements.txt
```

仓库已包含[预训练权重](checkpoints/ddpm.pt)和两份配对测试数据。安装依赖后，运行 `python evaluate.py` 即可依次评估去噪和去石蜡，无需准备训练数据。

| 评估范围 | 所需测试文件 | 命令 |
| --- | --- | --- |
| 全部任务 | [denoise.pt](test_data/denoise.pt)、[dewax.pt](test_data/dewax.pt) | `python evaluate.py` |
| 仅去噪 | [denoise.pt](test_data/denoise.pt) | `python evaluate.py --task denoise` |
| 仅去石蜡 | [dewax.pt](test_data/dewax.pt) | `python evaluate.py --task dewax` |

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

两份文件各含 1,140 对光谱，每条光谱有 512 个采样点。评估结果中的 `sample_index` 从 0 开始，对应输入文件中的行号。

### 结果与复现

默认结果写入 `runs/evaluation/`。每个任务生成三份文件，重复运行会覆盖同名结果。

| 文件（以去噪为例） | 内容 |
| --- | --- |
| `denoise_predictions.npy` | 按输入顺序保存的预测光谱 |
| `denoise_metrics.csv` | 样本编号和逐条光谱的五项指标 |
| `denoise_summary.csv` | 各指标的均值、样本标准差和有效样本数 |

## 多任务训练

仓库提供 DDPM 训练流程。两个任务可在同一批次联合训练，采样比例由外部 DataLoader 决定。模型使用任务嵌入和时间嵌入，以预测噪声与实际扩散噪声之间的均方误差作为损失。
### 接入自己的数据

提供一个可导入的函数 `build_loader(config, seed)`，返回可重复迭代的 DataLoader。每批返回一个字典，其中 `gt_spec` 和 `env_spec` 是形状为 `[B, 512]` 的 float32 张量，`type` 是形状为 `[B]` 的 int64 任务标签。训练脚本会添加通道维度。

例如，如果函数位于自行提供的 `my_data.py` 中，可运行：

```bash
python train_diffusion.py --loader my_data:build_loader --device cuda:0
```

也可在 Python 中调用 `train_diffusion.train(config, loader, seed=42, device="cuda:0")`。训练默认使用 CUDA，可指定 `--device cpu`。使用 `--conf` 切换 YAML 配置，使用 `--seed` 设置初始种子。
