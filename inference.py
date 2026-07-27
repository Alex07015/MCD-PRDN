import os
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from tqdm import tqdm
import yaml
import torch.utils.data as tud
from inspect import isfunction

import torch
import os,sys
current_file = os.getcwd()
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(current_file), '..')))

from model.unet import UNet1D
from model.gaussian_diffusion import *
import copy
import logging
from pybaselines import Baseline


def baseline_correct(spectra):

    if len(spectra.shape)>1:
        for i in range(spectra.shape[0]):
            spectra[i] = baseline_correct(spectra[i])
    else:
        if_cuda, if_tensor = None, None
        if torch.is_tensor(spectra):
            if_cuda = spectra.device
            if_tensor = True
            spectra = spectra.cpu().numpy()

        baseline_fitter = Baseline(x_data=np.linspace(1, 512, 512))
        bkg_1, params_1 = baseline_fitter.modpoly(spectra, poly_order=2)
        spectra = spectra-bkg_1
        if if_tensor:
            spectra = torch.tensor(spectra)
            if if_cuda:
                spectra = spectra.to(if_cuda)
    return spectra


def get_logger(filepath, log_title):
    # 使用 filepath 作为 logger 的名字
    logger = logging.getLogger(filepath)
    logger.setLevel(logging.INFO)

    # ✅ 只添加一次 handler（防止重复）
    if not logger.handlers:
        # 创建目录（如果需要）
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # 文件输出
        fh = logging.FileHandler(filepath)
        fh.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        # 可选：控制台输出（如不需要可以注释掉）
        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        sh.setFormatter(formatter)
        logger.addHandler(sh)
        # 起始分隔符
        logger.info('-' * 54 + log_title + '-' * 54)
    return logger

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/diffusion.yaml")
    parser.add_argument("--ckpt", type=str, default="ckpt/ckpt.pt")
    parser.add_argument("--inference-dir", type=str, default="inference_data",
                        help="folder containing .pt hyperspectral cubes [bands, H, W]")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="folder where <name>_result.pt files will be saved")
    parser.add_argument("--task", type=str, default="dewax", choices=["dewax", "denoise"],
                        help="dewax uses task token c=1, denoise uses c=0")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--baseline-correct", action="store_true",
                        help="apply pybaselines modpoly baseline correction before sampling")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    model = UNet1D(in_channels=config["c_in"], out_channels=config["c_out"], time_emb_dim=config["time_dim"])
    multitask_ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(multitask_ckpt['model'])
    model.eval()
    model.to(args.device)
    diffusion = Diffusion(model=model, timesteps=config["noise_steps"], device=args.device)

    inference_data_file = args.inference_dir
    last_dir = os.path.basename(os.path.normpath(inference_data_file))
    save_path = os.path.join(args.output_dir, last_dir)
    os.makedirs(save_path, exist_ok=True)

    logger = get_logger(os.path.join(args.output_dir, last_dir + "_logger.log"), last_dir + "_logger")

    task_token = 1 if args.task == "dewax" else 0

    for pth in os.listdir(inference_data_file):
        if not pth.endswith(".pt"):
            continue
        inference_pth = os.path.join(inference_data_file, pth)
        name = os.path.splitext(os.path.basename(inference_pth))[0]
        save_name = name + "_result.pt"
        if save_name in os.listdir(save_path):
            print("skip", save_name)
            continue
        inference_data = torch.load(inference_pth, map_location="cpu", weights_only=False)
        d, h, w = inference_data.shape
        data_flatten = inference_data.view(inference_data.shape[0], -1)[:800, :].T.reshape(-1, 800)
        spectra_data = torch.nn.functional.interpolate(data_flatten.unsqueeze(0),
                                                       size=(512), mode='linear').squeeze(0)
        if args.baseline_correct:
            correct_spectra = baseline_correct(spectra_data)
        else:
            correct_spectra = spectra_data

        dataset = tud.DataLoader(correct_spectra, max(w, h), shuffle=False)
        result = []
        data_save = {}
        spectra_data = spectra_data.T
        save_raw_spectra = spectra_data.reshape(-1, h, w)
        data_save['raw'] = save_raw_spectra
        with torch.no_grad():
            for i, batch_list in enumerate(tqdm(dataset, desc="Inference")):
                env_spectra = batch_list.to(args.device).unsqueeze(1).float()
                b = env_spectra.shape[0]
                type = torch.full((b,), task_token, dtype=torch.long, device=args.device)
                output = diffusion.sample(model, env_spectra, single_length=512, batch_size=b, channels=1, type=type)
                output = output[-1]
                result.append(output)
        result = torch.cat(result, dim=0).squeeze()
        result_new = result.T
        result_new = result_new.reshape(-1, h, w)
        out_key = 'dewaxed' if args.task == 'dewax' else 'denoised'
        data_save[out_key] = result_new

        torch.save(data_save, os.path.join(save_path, name + "_result.pt"))