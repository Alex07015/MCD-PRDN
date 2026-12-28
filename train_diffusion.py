import argparse
from importlib import import_module
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from early_stopping import EarlyStopping
from models.diffusion import Diffusion, UNet1D
from train_utils import get_lr, get_optimizer


def train(config, loader, *, seed=42, device=None, resume=False):
    """Train on batches of gt_spec [B,L], env_spec [B,L] and type [B]."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device or config["device_type"]
    folder = Path(config["output_dir"]) / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "best.pt"
    if checkpoint.exists() and not resume:
        raise FileExistsError(f"{checkpoint} exists. Use --resume or a new output directory.")
    model = UNet1D(in_channels=config["c_in"], out_channels=config["c_out"],
                          time_emb_dim=config["time_dim"]).to(device)
    diffusion = Diffusion(model, timesteps=config["noise_steps"], device=device)
    optimizer = get_optimizer(model, config)
    stopper = EarlyStopping(config["patience"], config["min_delta"])
    start = 1
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"]["task"] != config["task"]:
            raise ValueError("Checkpoint task mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["iter_num"] + 1
        stopper.best_loss = state["best_loss"]
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    model.train()
    for epoch in range(start, config["num_epochs"] + 1):
        lr = get_lr(config, epoch) if config["decay_lr"] else config["lr"]
        for group in optimizer.param_groups:
            group["lr"] = lr
        total = 0.0
        count = 0
        for batch in tqdm(loader, desc=f"Epoch {epoch}"):
            count += 1
            clean = batch["gt_spec"][:, None].to(device)
            observed = batch["env_spec"][:, None].to(device)
            optimizer.zero_grad()
            labels = batch["type"].to(device)
            loss = diffusion.multitask_loss(clean, observed, labels)
            loss.backward()
            if config["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            total += loss.item()
        if count == 0:
            raise ValueError("Training loader returned no batches")
        mean = total / count
        message = f"epoch={epoch} train_loss={mean:.8g} lr={lr:.8g}"
        print(message)
        with (folder / "train.log").open("a") as log:
            print(message, file=log)
        if stopper(mean, epoch, model, optimizer, config, checkpoint):
            print(f"Early stopping at epoch {epoch}")
            break


def main():
    parser = argparse.ArgumentParser(description="Train a multitask DDPM")
    parser.add_argument("--conf", type=Path, default=Path(__file__).parent / "config" / "diffusion.yaml")
    parser.add_argument("--loader", required=True, metavar="MODULE:FUNCTION",
                        help="External function returning a DataLoader given config and seed")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.conf.read_text())
    if config["task"] != "multitask":
        parser.error("Use the multitask diffusion configuration")
    module, separator, name = args.loader.partition(":")
    if not separator or not module or not name:
        parser.error("--loader requires MODULE:FUNCTION")
    build_loader = getattr(import_module(module), name)
    for run in range(config["num_runs"]):
        seed = args.seed + run
        loader = build_loader(config, seed)
        train(config, loader, seed=seed, device=args.device, resume=args.resume)


if __name__ == "__main__":
    main()
