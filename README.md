<h1 align="center">Multitask Conditional Diffusion Model for Accelerating Infrared Spectroscopic Workflows of FFPE Bio-samples</h1>

### Two-stage processing

<p align="center">
  <a href="assets/stages_denoise_then_dewax.gif"><img src="assets/stages_denoise_then_dewax.gif" width="49%" alt="MCD-PRDN denoises the input before removing paraffin"></a>
  <a href="assets/stages_dewax_then_denoise.gif"><img src="assets/stages_dewax_then_denoise.gif" width="49%" alt="MCD-PRDN removes paraffin before denoising the input"></a>
</p>

<p align="center">
  <a href="assets/denoise_then_dewax.gif"><img src="assets/denoise_then_dewax.gif" width="49%" alt="Denoising followed by paraffin removal – input, ground truth and MCD-PRDN output over diffusion steps"></a>
  <a href="assets/dewax_then_denoise.gif"><img src="assets/dewax_then_denoise.gif" width="49%" alt="Paraffin removal followed by denoising – input, ground truth and MCD-PRDN output over diffusion steps"></a>
</p>

### Single-task processing

<p align="center">
  <a href="assets/annotated_denoise.gif"><img src="assets/annotated_denoise.gif" width="49%" alt="Noisy input and denoised MCD-PRDN output"></a>
  <a href="assets/annotated_dewax.gif"><img src="assets/annotated_dewax.gif" width="49%" alt="Input with paraffin and dewaxed MCD-PRDN output"></a>
</p>

<p align="center">
  <a href="assets/denoise_clean.gif"><img src="assets/denoise_clean.gif" width="49%" alt="Denoising of paraffin-free spectra – input, ground truth and MCD-PRDN output over diffusion steps"></a>
  <a href="assets/dewax.gif"><img src="assets/dewax.gif" width="49%" alt="Paraffin removal – input, ground truth and MCD-PRDN output over diffusion steps"></a>
</p>

MCD-PRDN uses a single conditional denoising diffusion probabilistic model (DDPM) to denoise infrared spectra and digitally remove paraffin from formalin-fixed, paraffin-embedded (FFPE) tissue spectra. A shared 1D U-Net predicts noise from the observed spectrum, the current diffusion state, the timestep and the task label. Switching the label selects the task without reloading the weights.

Each spectrum animation appears below the tissue images for the same task. The curves show the input (blue), ground truth (gold) and MCD-PRDN prediction (red) over 200 diffusion steps per task. Click any animation to view it at full size.

| Task | Label | Input | Target |
| --- | --- | --- | --- |
| Denoising (`denoise`) | 0 | Noisy spectrum | Clean spectrum |
| Digital dewaxing (`dewax`) | 1 | Spectrum with paraffin | Paraffin-free spectrum |

[Model](models/diffusion.py) · [Pretrained weights](checkpoints/ddpm.pt) · [Evaluation](evaluate.py) · [Training](train_diffusion.py) · [Configuration](config/diffusion.yaml)

## Quick evaluation

The repository includes the pretrained weights and paired test spectra for both tasks. Run these commands from the repository root to evaluate denoising followed by dewaxing on their respective test sets. No training data is required.

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

| Evaluation | Test files | Command |
| --- | --- | --- |
| Both tasks | [denoise.pt](test_data/denoise.pt), [dewax.pt](test_data/dewax.pt) | `python evaluate.py` |
| Denoising only | [denoise.pt](test_data/denoise.pt) | `python evaluate.py --task denoise` |
| Dewaxing only | [dewax.pt](test_data/dewax.pt) | `python evaluate.py --task dewax` |

To evaluate your own checkpoint, specify the device, input directory, checkpoint and output directory.

```bash
python evaluate.py --device cuda:0 --data-dir test_data \
  --checkpoint runs/ddpm/seed_42/best.pt --output runs/my_evaluation
```

### Test data format

Each `.pt` file contains a dictionary of two tensors. Each row pairs one observed spectrum with its reference. [TestDataset](dataset/spectra.py) assigns the task label from the task name and reads the spectra without adding noise or paraffin or resampling the data.

| Key | Shape | Data type | Description |
| --- | --- | --- | --- |
| `env_spec` | `[N, 512]` | float32 | Observed spectra |
| `gt_spec` | `[N, 512]` | float32 | Reference spectra |

Each supplied file contains 1,140 pairs of spectra with 512 points per spectrum. The zero-based `sample_index` in the results identifies the corresponding row in the input file.

### Evaluation results

By default, the script writes three files per task to `runs/evaluation/`. Repeating a run overwrites files with the same names. Dewaxing results use the prefix `dewax_`.

| Denoising example | Contents |
| --- | --- |
| `denoise_predictions.npy` | Predicted spectra in input order |
| `denoise_metrics.csv` | Sample index, Pearson correlation, cosine similarity, Spearman correlation, RMSE and MAE for each spectrum |
| `denoise_summary.csv` | Mean, sample standard deviation and number of finite values for each metric |

## Multitask training

The training script supports batches containing both tasks. Your data loader controls the sampling ratio. The model combines task and timestep embeddings and minimizes the mean squared error between predicted and sampled noise.

### Using your own data

Provide an importable function `build_loader(config, seed)` that returns a re-iterable PyTorch DataLoader. Each batch must be a dictionary containing `gt_spec` and `env_spec` as float32 tensors of shape `[B, 512]` and `type` as an int64 tensor of shape `[B]`. The training script adds the channel dimension.

If you define the function in `my_data.py`, run the following command.

```bash
python train_diffusion.py --loader my_data:build_loader --device cuda:0
```

You can also call `train_diffusion.train(config, loader, seed=42, device="cuda:0")` from Python. Training defaults to CUDA. Use `--device cpu` for CPU training, `--conf` to select a YAML configuration and `--seed` to set the initial random seed.
