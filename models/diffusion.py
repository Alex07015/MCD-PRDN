"""Multitask spectral DDPM and its task-conditioned noise predictor."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from inspect import isfunction

# ------------------------------- 辅助函数 ---------------------------------
def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


# ------------------------------- 位置编码 ---------------------------------
class PositionalEncoding(nn.Module):
    """正弦位置编码，用于将标量时间步映射为高维向量"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


# ------------------------------- 激活函数 ---------------------------------
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


# ------------------------------- 特征级仿射（FiLM） -------------------------
class FeatureWiseAffine(nn.Module):
    """
    将条件向量（如时间嵌入）通过仿射变换注入特征图。
    - use_affine_level=True:  进行缩放+平移 (1+γ)*x + β
    - use_affine_level=False: 仅加法 x + bias
    
    Args:
        in_channels: 条件输入的维度（cond的最后一维）
        out_channels: 特征图的通道数（x的通道数）
        use_affine_level: 是否使用仿射变换（缩放+平移）
    """
    def __init__(self, in_channels, out_channels, use_affine_level=True):
        super().__init__()
        self.use_affine_level = use_affine_level
        
        # 输入是 [B, 2, in_channels]，需要展平为 [B, 2*in_channels]
        self.linear = nn.Linear(in_channels, out_channels * (1 + use_affine_level))
        self.act = nn.SiLU()  # 激活函数

    def forward(self, x, cond):
        """
        Args:
            x: 特征图 [B, C, L] (C = out_channels)
            cond: 条件 [B, 2, cond_dim] (cond_dim = in_channels)
        Returns:
            调制后的特征图 [B, C, L]
        """
        B, C, L = x.shape
        
        # 将 cond 从 [B, 2, D] 展平为 [B, 2*D]
        cond_flat = cond.view(B, -1)  # [B, 2*cond_dim]
        
        # 线性变换
        out = self.linear(cond_flat)  # [B, C * (1 + use_affine_level)]
        out = out.view(B, -1, 1)      # [B, C_out, 1] 或 [B, 2*C_out, 1]
        
        if self.use_affine_level:
            # 分离 gamma 和 beta
            gamma, beta = out.chunk(2, dim=1)  # 各 [B, C, 1]
            # 应用仿射变换
            return self.act((1 + gamma) * x + beta) # [B, C, L]
        else:
            # 仅添加偏置
            return x + out

# ------------------------------- 上下采样模块 -----------------------------
class Downsample1D(nn.Module):
    """步长为2的卷积下采样，通道数不变"""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1D(nn.Module):
    """最近邻上采样 + 卷积，通道数不变"""
    def __init__(self, channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.up(x)
        return self.conv(x)


# ------------------------------- 自注意力模块 -----------------------------
class SelfAttention1D(nn.Module):
    """一维多头自注意力，输入输出形状相同 [B, C, L]"""
    def __init__(self, channels, num_heads=4, norm_groups=8):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(norm_groups, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        B, C, L = x.shape
        h = self.norm(x)                        # [B, C, L]
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, self.head_dim, L)  # [B,3,heads,head_dim,L]
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]   # 各 [B, heads, head_dim, L]

        # 注意力分数
        attn = torch.einsum('bhid,bhjd->bhij', q, k) * (self.head_dim ** -0.5)  # [B,heads,L,L]
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)  # [B,heads,head_dim,L]
        out = out.reshape(B, C, L)
        out = self.proj(out)
        return x + out                              # 残差连接


# ------------------------------- 残差块（带时间条件）-------------------------
class ResidualBlock1D(nn.Module):
    """
    一维残差块，使用 FeatureWiseAffine 注入时间嵌入。
    - use_affine_level: 是否使用仿射（否则用加法）
    """
    def __init__(self, in_channels, out_channels, time_emb_dim,
                 dropout=0.0, use_affine_level=True, norm_groups=8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 第一个卷积块
        self.norm1 = nn.GroupNorm(norm_groups, in_channels)
        self.act1 = Swish()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)

        # 时间条件注入
        self.time_affine = FeatureWiseAffine(time_emb_dim, out_channels, use_affine_level)

        # 第二个卷积块
        self.norm2 = nn.GroupNorm(norm_groups, out_channels)
        self.act2 = Swish()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 跳跃连接（若通道数改变则用1x1卷积）
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        # x: [B, C_in, L], t_emb: [B, time_emb_dim]
        identity = self.shortcut(x)

        # 第一个卷积块
        h = self.conv1(self.act1(self.norm1(x)))

        # 注入时间条件
        h = self.time_affine(h, t_emb)

        # 第二个卷积块
        h = self.conv2(self.act2(self.norm2(h)))
        h = self.dropout(h)

        return h + identity


# ------------------------------- 完整的 UNet 模型 -------------------------
class UNet1D(nn.Module):
    """
    用于一维扩散模型的 UNet 架构，支持时间条件、自注意力、多分辨率处理。

    参数:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        base_channels (int): 基础通道数（第一层）
        channel_mults (tuple): 各层级的通道倍增系数，例如 (1,2,4,8)
        time_emb_dim (int): 时间嵌入维度，若为 None 则禁用时间条件
        num_res_blocks (int): 每个层级的残差块数量
        attn_resolutions (tuple): 在哪些下采样倍数（如 4,8）上添加自注意力
        dropout (float): Dropout 概率
        norm_groups (int): GroupNorm 分组数
        use_affine_level (bool): 是否使用仿射条件注入（否则用加法）
    """
    def __init__(self,
                 in_channels=1,
                 out_channels=1,
                 base_channels=32,
                 channel_mults=[1, 2, 4, 8, 8],
                 time_emb_dim=128,
                 num_res_blocks=3,
                 attn_resolutions=[1,2,4,8],
                 dropout=0.0,
                 norm_groups=32,
                 use_affine_level=True):
        super().__init__()
        self.time_emb_dim = time_emb_dim

        # ---------- 时间嵌入网络 ----------
        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                PositionalEncoding(time_emb_dim),
                nn.Linear(time_emb_dim, time_emb_dim),
                Swish(),
                nn.Linear(time_emb_dim, time_emb_dim)
            )
        else:
            self.time_mlp = None

        # ---------- 输入卷积 ----------
        self.init_conv = nn.Conv1d(in_channels, base_channels, kernel_size=3, padding=1)

        # ---------- 编码器 ----------
        self.downs = nn.ModuleList()           # 下采样层（每个层级一个）
        self.down_blocks = nn.ModuleList()     # 每个层级的残差块组
        self.down_attns = nn.ModuleList()      # 每个层级的注意力层（可选）

        in_ch = base_channels
        current_mult = 1                       # 当前下采样倍数（初始为1，即原长）
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            # 该层级的残差块序列
            res_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                res_blocks.append(ResidualBlock1D(in_ch, out_ch, time_emb_dim, dropout, use_affine_level, norm_groups))
                in_ch = out_ch
            self.down_blocks.append(res_blocks)

            # 判断该层级是否需要自注意力（根据当前下采样倍数）
            use_attn = current_mult in attn_resolutions
            if use_attn:
                self.down_attns.append(SelfAttention1D(out_ch, num_heads=4, norm_groups=norm_groups))
            else:
                self.down_attns.append(None)

            # 若不是最后一层，添加下采样
            if level < len(channel_mults) - 1:
                self.downs.append(Downsample1D(out_ch))
                current_mult *= 2   # 下采样一次，倍数加倍

        # ---------- 中间层（瓶颈） ----------
        self.mid_res1 = ResidualBlock1D(in_ch, in_ch, time_emb_dim, dropout, use_affine_level, norm_groups)
        self.mid_attn = SelfAttention1D(in_ch, num_heads=4, norm_groups=norm_groups) if current_mult in attn_resolutions else nn.Identity()
        self.mid_res2 = ResidualBlock1D(in_ch, in_ch, time_emb_dim, dropout, use_affine_level, norm_groups)

        # ---------- 解码器 ----------
        self.ups = nn.ModuleList()            # 上采样层（每个层级一个，除了最深）
        self.up_blocks = nn.ModuleList()      # 每个层级的残差块组
        self.up_attns = nn.ModuleList()       # 每个层级的注意力层（可选）

        # 解码器从最深到最浅，因此反转通道倍数列表并跟踪下采样倍数
        rev_channel_mults = list(reversed(channel_mults))
        # 当前下采样倍数从最深开始，最深的下采样倍数是 2^(len-1)
        current_mult = 2 ** (len(channel_mults) - 1)
        # 用于存储上一个层级的输出通道（初始为中间层输出通道，即最深层的通道）
        prev_out_ch = in_ch
        for level, mult in enumerate(rev_channel_mults):
            out_ch = base_channels * mult
            # 该层级的残差块序列
            res_blocks = nn.ModuleList()
            for i in range(num_res_blocks):
                # 第一个残差块需要拼接跳跃连接，后续块只接受前一个块的输出
                if i == 0:
                    in_ch_ = prev_out_ch + out_ch   # 当前特征 + 跳跃连接
                else:
                    in_ch_ = out_ch                 # 后续块输入通道 = 输出通道
                res_blocks.append(ResidualBlock1D(in_ch_, out_ch, time_emb_dim, dropout, use_affine_level, norm_groups))
            self.up_blocks.append(res_blocks)

            # 判断该层级是否需要自注意力（根据当前下采样倍数）
            use_attn = current_mult in attn_resolutions
            if use_attn:
                self.up_attns.append(SelfAttention1D(out_ch, num_heads=4, norm_groups=norm_groups))
            else:
                self.up_attns.append(None)

            # 若不是最浅层（即还有更浅的层级），添加上采样
            if level < len(rev_channel_mults) - 1:
                self.ups.append(Upsample1D(out_ch))
                current_mult //= 2     # 上采样一次，倍数减半

            # 更新 prev_out_ch 为当前层级的输出通道，供下一层级使用
            prev_out_ch = out_ch

        # ---------- 输出层 ----------
        self.out_conv = nn.Sequential(
            nn.GroupNorm(norm_groups, prev_out_ch),
            Swish(),
            nn.Conv1d(prev_out_ch, out_channels, kernel_size=3, padding=1)
        )
        self.type_embedding = nn.Embedding(5, time_emb_dim)

    def forward(self, x_t, env_spectra, type, t):
        x = torch.cat([x_t, env_spectra], dim=1)  # [B, 2, L]
        # 计算时间嵌入
        if t is not None and self.time_mlp is not None:
            t_emb = self.time_mlp(t)
        else:
            t_emb = None
        t_emb += self.type_embedding(type)  # 将 type 嵌入也加到时间嵌入上

        h = self.init_conv(x)             # [B, base_channels, L]

        # ---------- 编码器 ----------
        skips = []
        for res_blocks, attn, down in zip(self.down_blocks, self.down_attns, self.downs + [None]):
            for block in res_blocks:
                h = block(h, t_emb)
            if attn is not None:
                h = attn(h)
            skips.append(h)               # 保存跳跃连接（在下采样之前）
            if down is not None:
                h = down(h)               # 下采样

        # ---------- 中间层 ----------
        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, t_emb)

        # ---------- 解码器 ----------
        # 注意：skips 是从浅到深存储的，解码时要从深到浅取用，因此用 pop()
        for i, (res_blocks, attn) in enumerate(zip(self.up_blocks, self.up_attns)):
            skip = skips.pop()            # 取出对应深度的跳跃连接
            if i > 0:                     # 除了第一个（最深）外，其他都要先上采样
                h = self.ups[i-1](h)      # 上采样到与 skip 相同的长度
            h = torch.cat([h, skip], dim=1)   # 拼接
            for block in res_blocks:
                h = block(h, t_emb)
            if attn is not None:
                h = attn(h)

        out = self.out_conv(h)
        return out


def extract(a, t, x_shape=(1,1,1,1)):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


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