"""Evaluate multitask DDPM predictions against paired reference spectra."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.spectra import TestDataset
from models.diffusion import Diffusion, UNet1D

ROOT = Path(__file__).resolve().parent


def metrics(prediction, target):
    x, y = prediction.astype(np.float64), target.astype(np.float64)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid prediction or target")

    def cosine(a, b):
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        score = np.divide((a * b).sum(1), norm, out=np.full(len(a), np.nan), where=norm > 0)
        return np.clip(score, -1, 1)

    def correlation(a, b):
        return cosine(a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True))

    return {
        "Pearson": correlation(x, y),
        "Cosine": cosine(x, y),
        "Spearman": correlation(rankdata(x, axis=1), rankdata(y, axis=1)),
        "RMSE": np.sqrt(((x - y) ** 2).mean(1)),
        "MAE": np.abs(x - y).mean(1),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/ddpm.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "test_data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/evaluation")
    parser.add_argument("--task", choices=["denoise", "dewax", "both"], default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=114)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tasks = ("denoise", "dewax") if args.task == "both" else (args.task,)
    for path in [args.checkpoint, *(args.data_dir / f"{task}.pt" for task in tasks)]:
        if not path.is_file():
            parser.error(f"Missing evaluation file: {path}")
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    model = UNet1D(in_channels=cfg["c_in"], out_channels=cfg["c_out"], time_emb_dim=cfg["time_dim"])
    model.load_state_dict({k.removeprefix("module."): v for k, v in state["model"].items()})
    model.to(args.device).eval()
    diffusion = Diffusion(model, timesteps=cfg["noise_steps"], device=args.device)
    args.output.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        dataset = TestDataset(task, args.data_dir)
        if not len(dataset) or dataset.clean.shape[1] != cfg["signal_length"]:
            raise ValueError(f"Invalid test shape for {task}: {dataset.clean.shape}")
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        predictions = []
        for i, batch in enumerate(tqdm(loader, desc=task)):
            # Match the original experiment's independent stream for each task and batch.
            torch.manual_seed(args.seed + dataset.task_id * 100000 + i)
            env = batch["env_spec"][:, None].to(args.device)
            labels = batch["type"].to(args.device)
            x = torch.randn_like(env)
            for step in reversed(range(diffusion.timesteps)):
                t = torch.full_like(labels, step)
                x = diffusion.p_sample(model, x, env, t, step, type=labels)
            predictions.append(x[:, 0].cpu())
        pred = torch.cat(predictions).numpy()
        values = metrics(pred, dataset.clean.numpy())
        np.save(args.output / f"{task}_predictions.npy", pred)
        rows = [dict(sample_index=int(idx), **{k: v[i] for k, v in values.items()})
                for i, idx in enumerate(dataset.indices)]
        write_csv(args.output / f"{task}_metrics.csv", rows)
        summary = []
        for key, scores in values.items():
            valid = scores[np.isfinite(scores)]
            mean = valid.mean() if len(valid) else np.nan
            std = valid.std(ddof=1) if len(valid) > 1 else np.nan
            summary.append(dict(metric=key, mean=mean, std=std, count=len(valid)))
            print(f"{task} {key}: {mean:.6f} ± {std:.6f} (n={len(valid)})", flush=True)
        write_csv(args.output / f"{task}_summary.csv", summary)


if __name__ == "__main__":
    main()
