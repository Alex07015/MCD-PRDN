import os
import sys
# 获取当前代码文件绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 将需要导入模块代码文件相对于当前文件目录的绝对路径加入到sys.path中
sys.path.append(os.path.join(current_dir, ".."))
import torch
from datetime import datetime
from train_utils import *
from contextlib import nullcontext
import warnings
warnings.filterwarnings("ignore")
import wandb
from tqdm import tqdm
import shutil
from early_stopping import EarlyStopping
from train_utils import *
from args import *
from model.gaussian_diffusion import *


def train(model, iter_num, train_loader,  model_optimizer, base_logger, config, early_stopping, seed, args):
    iter_num += 1  
    diffusion = Diffusion(model = model, timesteps = config["noise_steps"], device=args.device)
    for epoch in range(iter_num, config['num_epochs'] + 1):  
        step = 0
        model.train()
        lr = get_lr(config, epoch) if config['decay_lr'] else config['lr']
        for param_group in model_optimizer.param_groups:
            param_group['lr'] = lr   
        train_loss = 0.0

        for _, batch_list in enumerate(tqdm(train_loader, desc="Training")):
            step += 1
            gt_spectra, env_spectra,type = batch_list["gt_spec"].to(args.device).unsqueeze(1), batch_list["env_spec"].to(args.device).unsqueeze(1), batch_list["type"].to(args.device)
            loss = diffusion.multitask_loss(gt_spectra, env_spectra, type)

            model_optimizer.zero_grad()
            loss.backward()

            train_loss += loss.item()
            if config['grad_clip'] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            model_optimizer.step()
        
        train_loss /= step
        early_stopping(train_loss, model, epoch, config, model_optimizer, random_seed=seed,log=base_logger)
        msg = f"Epoch {epoch} Training Loss: {train_loss:.4f}, lr: {lr:.6f}"
        log_and_print(base_logger, msg)

    msg = f"random seed {seed} Training End!"
    log_and_print(base_logger, msg)


if __name__ == '__main__':
    args = parse_args()
    config = load_config(args)
    set_folders(config)
    log = logger(config)
    output_dir = config['output_dir'].lstrip('/')
    checkpoint_dir = os.path.join('exp', output_dir, 'checkpoints', config['type'])
    log_file = os.path.join('exp', output_dir, '{}.log'.format(config['type']))
    for i in range(config["num_runs"]):
        seed = args.seed + i
        ckpt_path = os.path.join(checkpoint_dir, f"random_seed_{seed}.pt")
        if is_seed_finished_in_log(log_file, seed):
            print(f"Seed {seed} 已在日志中结束训练，跳过")
            continue
        init_seed(seed)
        msg = f"Running with seed {seed}, Start Training!"
        log_and_print(log, msg)
        print(f"config pth:{args.conf}")
        msg = f"batch size: {config['batch_size']}, cuda/cpu:{args.device}, gpus: {args.gpu}, model: {args.model}, noise_steps: {config['noise_steps']}"
        log_and_print(log, msg)
        current_path = os.path.abspath(__file__)
        msg = f"当前脚本路径：{current_path}" 
        log_and_print(log, msg)
        train_loader = get_dataloaders(config,args)
        model = get_model(config,args)
        if args.pretrained and os.path.exists(ckpt_path):
            model, iter_num, best_loss = load_pretrained_model(model, ckpt_path)
        else:
            iter_num = 0
            best_loss = float("inf")
        optimizer = get_optimizer(model, config)
        early_stopping = EarlyStopping(delta=0, trace_func=print, best_loss=best_loss, best_iter_num=iter_num)
        train(model, iter_num, train_loader, optimizer, log, config, early_stopping, seed, args)