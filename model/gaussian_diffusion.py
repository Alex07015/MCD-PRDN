import os
import copy
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from functools import partial
import math
from inspect import isfunction
import torch.nn.functional as F


def exists(x):
    return x is not None

def extract(a, t, x_shape=(1,1,1,1)):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class Diffusion(nn.Module):
    def __init__(self, model, timesteps=100, beta_start=1e-4, beta_end=0.02, device="cuda"):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

        self.betas = self.prepare_noise_schedule(schedule='linear').to(device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value = 1.)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        
        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

        self.device = device
        self.mse = nn.MSELoss()

    def prepare_noise_schedule(self, schedule='quad', cosine_s=8e-3):
        if schedule == 'quad':
            betas = torch.linspace(self.beta_start ** 0.5, self.beta_end ** 0.5, self.timesteps) ** 2
        elif schedule == 'linear':
            betas = torch.linspace(self.beta_start, self.beta_end, self.timesteps)
        elif schedule == "cosine":
            timesteps = (
                torch.arange(self.timesteps + 1, dtype=torch.float64) /
                self.timesteps + cosine_s
            )
            alphas = timesteps / (1 + cosine_s) * math.pi / 2
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = betas.clamp(max=0.999)
        else:
            raise NotImplementedError(schedule)
        return betas
    
    def q_sample(self, x0, t, noise=None):
        "xt = sqrt(alpha_bar_t) * x0 + sqrt(1-alpha_bar_t) * epsilon"
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x0.shape
        )

        return sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.timesteps, size=(n,), device = self.device).long()

    def loss(self, x0, env_spectra, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        batch_size = x0.shape[0]
        t  = self.sample_timesteps(batch_size)
        xt = self.q_sample(x0, t, noise)
        eps_theta = self.model(xt, env_spectra, t)
        return self.mse(noise, eps_theta)
    
    def return_xt(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return self.q_sample(x0, t, noise), t

    def multitask_loss(self, x0, env_spectra, type, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        batch_size = x0.shape[0]
        t  = self.sample_timesteps(batch_size)
        xt = self.q_sample(x0, t, noise)
        eps_theta = self.model(xt, env_spectra, type, t)
        return self.mse(noise, eps_theta)

    @torch.no_grad()
    def p_sample(self, model, x, env_spectra, t, t_index, type=None):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
        self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        if type is not None:
            model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, env_spectra, type, t) / sqrt_one_minus_alphas_cumprod_t
            )
        else:
            model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, env_spectra, t) / sqrt_one_minus_alphas_cumprod_t
            )
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            # Algorithm 2 line 4:
            return model_mean + torch.sqrt(posterior_variance_t) * noise 

    @torch.no_grad()
    def p_sample_loop(self, model, env_spectra, shape,type=None):
        device = next(model.parameters()).device

        b = shape[0]
        # start from pure noise (for each example in the batch)
        spectrum = torch.randn(shape, device=device)
        spectra = []

        for i in reversed(range(0, self.timesteps)):
            spectrum = self.p_sample(model, spectrum, env_spectra, torch.full((b,), i, device=device, dtype=torch.long), i, type=type)
            spectra.append(spectrum)
        return spectra

    @torch.no_grad()
    def p_sample_ddim(self, model, x, env_spectra, t_prev, t_curr, type=None, eta = 0.0):
        # 提取 alpha_bar_t 和 alpha_bar_{t-1}
        alpha_bar_t = extract(self.alphas_cumprod, t_curr, x.shape)
        alpha_bar_prev = extract(self.alphas_cumprod, t_prev, x.shape)  # 注意：需要预先存储 alphas_cumprod_prev

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_alpha_bar_prev = torch.sqrt(alpha_bar_prev)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)

        # 模型预测当前噪声
        eps_theta = model(x, env_spectra, type, t_curr)

        # 预测 x0
        x0_pred = (x - sqrt_one_minus_alpha_bar_t * eps_theta) / sqrt_alpha_bar_t

        # 计算 sigma_t (DDIM 中的随机项系数)
        sigma_t = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * torch.sqrt(1 - alpha_bar_t / alpha_bar_prev)

        # 方向项
        direction = torch.sqrt(1 - alpha_bar_prev - sigma_t**2) * eps_theta

        # 随机噪声
        noise = torch.randn_like(x)

        # 更新 x_{t-1}
        x_prev = sqrt_alpha_bar_prev * x0_pred + direction + sigma_t * noise
        return x_prev
    
    @torch.no_grad()
    def p_sample_loop_ddim(self, model, env_spectra, shape, type=None, timesteps=100):
        """
        DDIM 加速采样循环，只走 timesteps 步（而不是 self.timesteps）。
        """
        device = next(model.parameters()).device
        b = shape[0]


        # 生成采样时间步序列
        step_seq = np.linspace(self.timesteps - 1, 0, timesteps + 1, dtype=int)
        step_seq[-1] = 0  # 确保最后一步为 0
        # 从纯噪声开始
        x = torch.randn(shape, device=device)
        spectra = []

        for i in range(timesteps):
            t_curr = torch.full((b,), step_seq[i], device=device, dtype=torch.long)
            t_prev = torch.full((b,), step_seq[i+1], device=device, dtype=torch.long)
            x = self.p_sample_ddim(model, x, env_spectra, t_prev, t_curr, type=type)
            spectra.append(x)

        return spectra
    
    @torch.no_grad()
    def sample(self, model, env_spectra, single_length, batch_size=16, channels=3, type=None, ddim=False):
        if ddim:
            return self.p_sample_loop_ddim(model, env_spectra, shape=(batch_size, channels, single_length),type=type)
        else:
            return self.p_sample_loop(model, env_spectra, shape=(batch_size, channels, single_length),type=type)

    def p_sample_grad(self, model, x, env_spectra, t, t_index, type=None):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
        self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        if type is not None:
            model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, env_spectra, type, t) / sqrt_one_minus_alphas_cumprod_t
            )
        else:
            model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, env_spectra, t) / sqrt_one_minus_alphas_cumprod_t
            )
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            # Algorithm 2 line 4:
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    def sample_epoch(self, model, xt, env_spectra, t, t_index, type=None):
        return self.p_sample_grad(model, xt, env_spectra, t, t_index, type)