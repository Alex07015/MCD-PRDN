# MCD-PRDN

**Multitask Conditional Diffusion for Paraffin Removal and Denoising**

Reference implementation of MCD-PRDN, a unified conditional-diffusion framework
that performs *digital dewaxing* and *spectral denoising* of infrared spectra of
FFPE tissue with a single task-conditioned model.

## Layout

```
code/
├── args.py                        # argparse + yaml + folder setup
├── train.py                       # training entry
├── inference.py                   # inference on hyperspectral cubes
├── train_utils.py                 # dataloader / model / optimizer factories
├── early_stopping.py              # save-best-so-far checkpoint helper
├── metric_compare.ipynb           # Pearson / Cosine / Spearman metric notebook
├── requirements.txt
│
├── config/diffusion.yaml          # single config used by train and inference
│
├── model/
│   ├── unet.py                    # 1-D UNet backbone with time + task embeddings
│   └── gaussian_diffusion.py      # DDPM + DDIM sampler, multitask MSE loss
│
├── dataset/
│   ├── dataset.py                 # MultiTaskDataset (mixes denoise + bg removal)
│   ├── val_dataset_denoise.py     # optional denoise-only val split
│   └── val_dataset_bg_remove.py   # optional bg-remove-only val split
│
├── ckpt/ckpt.pt                   # pretrained MCD-PRDN weights
├── data/                          # tissue + paraffin background tensors  (float64 [800, N])
├── train_data/                    # train / val split used by dataset classes
└── inference_data/                # hyperspectral cubes [bands, H, W]
```

Tensor conventions:

- Tissue and dewaxed spectra: float64 tensors of shape `[800, N]`, interpolated
  to length 512 inside the dataset.
- Paraffin background: `[800, 200]`.
- Inference cubes: float64 tensors of shape `[bands, H, W]`.

## Install

```bash
conda create -n mcdprdn python=3.9 -y
conda activate mcdprdn
pip install -r requirements.txt
```

Tested with PyTorch 2.6 + CUDA 11.8. CPU works but is slow.

## Train

Launched from the `code/` directory (all relative paths are resolved from there):

```bash
python train.py \
    --conf config/diffusion.yaml \
    --model unet_conditional \
    --dataset multitask \
    --device cuda:0 --gpu 0 --seed 42
```

Per epoch, `MultiTaskDataset` mixes:

- **denoise (task token c = 0):** `y = x + Gaussian noise`, SNR from `config.snr`.
- **paraffin removal (c = 1):** `y = x + amp · bg`, where `bg` is a paraffin
  background spectrum.

Checkpoints and logs are written under
`exp/<output_dir>/checkpoints/<type>/random_seed_<seed>.pt`.

To resume from a previous checkpoint, use `--pretrained True`; the loader
picks the file matching the current seed.

## Inference

Runs paraffin removal (default) or denoising on every `.pt` cube in
`--inference-dir`.

```bash
python inference.py \
    --config config/diffusion.yaml \
    --ckpt ckpt/ckpt.pt \
    --inference-dir inference_data \
    --output-dir results \
    --task dewax          # dewax (c=1) or denoise (c=0)
```

Each cube `<name>.pt` of shape `[bands, H, W]` produces
`results/<basename>/<name>_result.pt` with:

```python
{
  "raw":       torch.Tensor,   # [512, H, W], raw cube interpolated to 512 wavenumbers
  "dewaxed":   torch.Tensor,   # [512, H, W], MCD-PRDN reconstruction  (task=dewax)
  # or
  "denoised":  torch.Tensor,   # [512, H, W], MCD-PRDN reconstruction  (task=denoise)
}
```

Add `--baseline-correct` to apply a `pybaselines.modpoly` correction before
sampling.

## Config knobs

| key             | meaning                                          | default |
|-----------------|--------------------------------------------------|---------|
| `signal_length` | UNet input length                                | 512     |
| `snr`           | mean training SNR for the denoise task (dB)      | 45      |
| `noise_steps`   | number of diffusion steps T                      | 200     |
| `c_in / c_out`  | UNet channels: 2 = [x_t ‖ y], 1 = predicted ε    | 2 / 1   |
| `time_dim`      | timestep + task embedding dim                    | 512     |
| `batch_size`    | training batch                                   | 1024    |
| `lr`            | peak AdamW learning rate                         | 4e-5    |
| `num_epochs`    | max training epochs                              | 3000    |

## Checkpoint provenance

`ckpt/ckpt.pt` corresponds to the **MCD-PRDN-annotated** variant reported in
Fig. 4 of the manuscript: an initial model was first trained on the labeled
tissue / paraffin data, then applied to the unlabeled raw FFPE spectra to
produce pseudo-labels, and finally further trained on the union of the labeled
pairs and the pseudo-labeled pairs.

## Reproducing paper figures

Panel-wise source data and a plotting notebook are provided in
`../source_data/` (Fig. 2–6). `metric_compare.ipynb` reproduces the
bar-chart metrics.

## Citation

> J. Zhang, B. Xue, M. Gu, Y. Yuan, Z. Zhao, C. Jin, C. Wu.
> *Multitask Conditional Diffusion Model for Accelerating Infrared
> Spectroscopic Workflows of FFPE Bio-samples.* Manuscript, 2026.

Correspondence: chengjin520@sjtu.edu.cn (C.J.), czwu@sjtu.edu.cn (C.W.).

## License

MIT — see [`LICENSE`](LICENSE).
