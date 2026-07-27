import logging
import random
import torch
import numpy as np
import torch.nn.functional as F
from copy import deepcopy
import sys
import os
import math
import torch.nn as nn
import torch.utils.data as tud
from model.unet import UNet1D

current_dir = os.path.dirname(os.path.abspath(__file__))

sys.path.append(os.path.join(current_dir, ".."))
from dataset.dataset import MultiTaskDataset

'''******* 初始化相关  *******'''
def init_seed(manual_seed):
    """
    Set random seed for torch and numpy.
    """
    random.seed(manual_seed)
    np.random.seed(manual_seed)
    torch.manual_seed(manual_seed)

    torch.cuda.manual_seed_all(manual_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def log_and_print(logger, msg):
    logger.info(msg)



def worker_init_fn(worker_id):
    """
    Init worker in dataloader.
    """
    np.random.seed(np.random.get_state()[1][0] + worker_id)


def get_dataloaders(config, args):
    print("---------------Loading the dataset-------------------")
    if args.dataset == "multitask":
        print("starting multitask dataset")
        train_dataset = MultiTaskDataset(config["dict_size"],config["snr"],config["signal_length"])
    train_data_loader = tud.DataLoader(train_dataset,batch_size=config["batch_size"],shuffle=True)
    return train_data_loader


def get_model(config,args):
    dtype=torch.float32
    if args.model == "unet_conditional":
        model = UNet1D(in_channels=config["c_in"], out_channels=config["c_out"], time_emb_dim=config["time_dim"])
    if len(args.gpu.split(',')) > 1:
        model = torch.nn.DataParallel(model,device_ids=[int(x) for x in args.gpu.split(',')])
    model = model.to(dtype)
    model = model.to(device=args.device)
    return model 

'''******* 训练相关  *******'''
def get_optimizer(model, config):
    # start with all of the candidate parameters
    param_dict = {pn: p for pn, p in model.named_parameters()}
    # filter out those that do not require grad
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {'params': decay_params, 'weight_decay': config["weight_decay"]},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
    print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
    optimizer = torch.optim.AdamW(optim_groups, lr=config["lr"], betas=(config["beta1"],config["beta2"]))
    return optimizer


def get_lr(config, it):
    # 1) linear warmup for warmup_iters steps
    if it < config["warmup_iters"]:
        return config["lr"] * it / config["warmup_iters"]
    # 2) if it > lr_decay_iters, return min learning rate
    if it > config["lr_decay_iters"]:
        return config["min_lr"]
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - config["warmup_iters"]) / (config["lr_decay_iters"] - config["warmup_iters"])
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return config["min_lr"] + coeff * (config["lr"] - config["min_lr"])


# prevent shut down the server, loading the ckpt to continue training
def load_pretrained_model(model,ckpt):
    print(f"Loading pretrained model from {ckpt}, continuing training...")
    checkpoint = torch.load(ckpt, map_location="cpu",weights_only=False)
    missing_keys,unexpeted_keys = model.load_state_dict(checkpoint["model"],strict=False)
    print(f"Missing keys: {missing_keys}")
    print(f"Unexpeted keys: {unexpeted_keys}")
    iter_num = checkpoint["iter_num"]
    best_loss = checkpoint["best_loss"]
    print('Loading the ckpt successfully!')
    return model,iter_num,best_loss



def load_pretrained_model_dp(model, ckpt):
    print(f"Loading pretrained model from {ckpt}, continuing training...")
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    
    # 获取旧 checkpoint 的 state_dict
    old_state_dict = checkpoint["model"]
    
    # 检查当前模型是否被 DataParallel 包装
    if isinstance(model, nn.DataParallel):
        # 需要为旧 state_dict 的 key 添加 "module." 前缀
        new_state_dict = {}
        for key, value in old_state_dict.items():
            new_key = "module." + key
            new_state_dict[new_key] = value
        old_state_dict = new_state_dict
        print("Converted checkpoint keys for DataParallel model.")
    
    # 加载 state_dict，允许部分不匹配（strict=False 可以容忍一些差异，如新增的层）
    missing_keys, unexpected_keys = model.load_state_dict(old_state_dict, strict=False)
    
    print(f"Missing keys: {missing_keys}")
    print(f"Unexpected keys: {unexpected_keys}")
    
    iter_num = checkpoint["iter_num"]
    best_loss = checkpoint["best_loss"]
    print('Loading the ckpt successfully!')
    return model, iter_num, best_loss


def is_seed_finished_in_log(log_file, seed):
    end_msg = f"random seed {seed} Training End!"
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                if end_msg in line:
                    return True
    except FileNotFoundError:
        return False
    return False

