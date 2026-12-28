"""Multitask spectral DDPM and its task-conditioned noise predictor."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from inspect import isfunction

# Helpers
def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


# Positional encoding
class PositionalEncoding(nn.Module):
    """Embed scalar timesteps as sinusoidal vectors."""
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


# Activation functions
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


# Feature-wise linear modulation (FiLM)
class FeatureWiseAffine(nn.Module):
    """Modulate each channel using a conditioning vector.

    The flattened vector has in_channels features. The projection produces
    a bias for each output channel and, if use_affine_level is enabled,
    a scale offset. The affine update is (1 + gamma) * x + beta."""
    def __init__(self, in_channels, out_channels, use_affine_level=True):
        super().__init__()
        self.use_affine_level = use_affine_level
        
        # Project the flattened conditioning vector.
        self.linear = nn.Linear(in_channels, out_channels * (1 + use_affine_level))
        self.act = nn.SiLU()  # Activation

    def forward(self, x, cond):
        """Apply the conditioning vector to x and preserve shape [B, C, L]."""
        B, C, L = x.shape
        
        # Flatten the conditioning features for each sample.
        cond_flat = cond.view(B, -1)  # [B, in_channels]
        
        # Linear projection
        out = self.linear(cond_flat)  # [B, C * (1 + use_affine_level)]
        out = out.view(B, -1, 1)      # [B, C_out, 1] or [B, 2*C_out, 1]
        
        if self.use_affine_level:
            # Split the scale and shift parameters.
            gamma, beta = out.chunk(2, dim=1)  # Each has shape [B, C, 1].
            # Apply the affine transformation.
            return self.act((1 + gamma) * x + beta) # [B, C, L]
        else:
            # Add the bias only.
            return x + out

# Downsampling and upsampling
class Downsample1D(nn.Module):
    """Halve the spectral resolution with a stride-2 convolution, preserving channels."""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1D(nn.Module):
    """Use nearest-neighbor upsampling followed by a channel-preserving convolution."""
    def __init__(self, channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.up(x)
        return self.conv(x)


# Self-attention
class SelfAttention1D(nn.Module):
    """Apply multi-head self-attention along the spectral axis of [B, C, L]."""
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
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]   # Each has shape [B, heads, head_dim, L].

        # Attention scores
        attn = torch.einsum('bhid,bhjd->bhij', q, k) * (self.head_dim ** -0.5)  # [B,heads,L,L]
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)  # [B,heads,head_dim,L]
        out = out.reshape(B, C, L)
        out = self.proj(out)
        return x + out                              # Residual connection


# Conditioned residual blocks
class ResidualBlock1D(nn.Module):
    """Condition a 1D residual block with channel-wise scaling and shifting or bias alone."""
    def __init__(self, in_channels, out_channels, time_emb_dim,
                 dropout=0.0, use_affine_level=True, norm_groups=8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # First convolutional block
        self.norm1 = nn.GroupNorm(norm_groups, in_channels)
        self.act1 = Swish()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)

        # Conditioning layer
        self.time_affine = FeatureWiseAffine(time_emb_dim, out_channels, use_affine_level)

        # Second convolutional block
        self.norm2 = nn.GroupNorm(norm_groups, out_channels)
        self.act2 = Swish()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Project the skip connection with a 1x1 convolution when channel counts differ.
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        # x: [B, C_in, L], t_emb: [B, time_emb_dim]
        identity = self.shortcut(x)

        # First convolutional block
        h = self.conv1(self.act1(self.norm1(x)))

        # Apply the conditioning vector.
        h = self.time_affine(h, t_emb)

        # Second convolutional block
        h = self.conv2(self.act2(self.norm2(h)))
        h = self.dropout(h)

        return h + identity


# U-Net architecture
class UNet1D(nn.Module):
    """Predict noise with a multiscale 1D U-Net conditioned on timestep and task.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of predicted channels.
        base_channels: Width of the first convolution.
        channel_mults: Width multipliers for successive resolution levels.
        time_emb_dim: Width of the timestep and task embeddings.
        num_res_blocks: Residual blocks per level.
        attn_resolutions: Downsampling factors at which to apply attention.
        dropout: Dropout probability.
        norm_groups: Number of groups for GroupNorm.
        use_affine_level: Enable scaling and shifting instead of bias alone.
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

        # Timestep embedding network
        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                PositionalEncoding(time_emb_dim),
                nn.Linear(time_emb_dim, time_emb_dim),
                Swish(),
                nn.Linear(time_emb_dim, time_emb_dim)
            )
        else:
            self.time_mlp = None

        # Input convolution
        self.init_conv = nn.Conv1d(in_channels, base_channels, kernel_size=3, padding=1)

        # Encoder
        self.downs = nn.ModuleList()           # Downsampling between levels
        self.down_blocks = nn.ModuleList()     # Residual blocks by level
        self.down_attns = nn.ModuleList()      # Optional attention by level

        in_ch = base_channels
        current_mult = 1                       # Downsampling factor relative to the input
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            # Build the residual blocks for this level.
            res_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                res_blocks.append(ResidualBlock1D(in_ch, out_ch, time_emb_dim, dropout, use_affine_level, norm_groups))
                in_ch = out_ch
            self.down_blocks.append(res_blocks)

            # Enable attention at the selected downsampling factors.
            use_attn = current_mult in attn_resolutions
            if use_attn:
                self.down_attns.append(SelfAttention1D(out_ch, num_heads=4, norm_groups=norm_groups))
            else:
                self.down_attns.append(None)

            # Downsample unless this is the deepest level.
            if level < len(channel_mults) - 1:
                self.downs.append(Downsample1D(out_ch))
                current_mult *= 2   # Double the downsampling factor.

        # Bottleneck
        self.mid_res1 = ResidualBlock1D(in_ch, in_ch, time_emb_dim, dropout, use_affine_level, norm_groups)
        self.mid_attn = SelfAttention1D(in_ch, num_heads=4, norm_groups=norm_groups) if current_mult in attn_resolutions else nn.Identity()
        self.mid_res2 = ResidualBlock1D(in_ch, in_ch, time_emb_dim, dropout, use_affine_level, norm_groups)

        # Decoder
        self.ups = nn.ModuleList()            # Upsampling between decoder levels
        self.up_blocks = nn.ModuleList()      # Residual blocks by level
        self.up_attns = nn.ModuleList()       # Optional attention by level

        # Visit levels from deepest to shallowest.
        rev_channel_mults = list(reversed(channel_mults))
        # Start at the deepest downsampling factor.
        current_mult = 2 ** (len(channel_mults) - 1)
        # Initialize the channel count from the bottleneck output.
        prev_out_ch = in_ch
        for level, mult in enumerate(rev_channel_mults):
            out_ch = base_channels * mult
            # Build the residual blocks for this level.
            res_blocks = nn.ModuleList()
            for i in range(num_res_blocks):
                # Only the first block at each level receives the concatenated skip features.
                if i == 0:
                    in_ch_ = prev_out_ch + out_ch   # Decoder and skip channels
                else:
                    in_ch_ = out_ch                 # Later blocks preserve the channel count.
                res_blocks.append(ResidualBlock1D(in_ch_, out_ch, time_emb_dim, dropout, use_affine_level, norm_groups))
            self.up_blocks.append(res_blocks)

            # Enable attention at the selected downsampling factors.
            use_attn = current_mult in attn_resolutions
            if use_attn:
                self.up_attns.append(SelfAttention1D(out_ch, num_heads=4, norm_groups=norm_groups))
            else:
                self.up_attns.append(None)

            # Upsample if another level follows.
            if level < len(rev_channel_mults) - 1:
                self.ups.append(Upsample1D(out_ch))
                current_mult //= 2     # Halve the downsampling factor.

            # Track the output channels for the next level.
            prev_out_ch = out_ch

        # Output layer
        self.out_conv = nn.Sequential(
            nn.GroupNorm(norm_groups, prev_out_ch),
            Swish(),
            nn.Conv1d(prev_out_ch, out_channels, kernel_size=3, padding=1)
        )
        self.type_embedding = nn.Embedding(5, time_emb_dim)

    def forward(self, x_t, env_spectra, type, t):
        x = torch.cat([x_t, env_spectra], dim=1)  # [B, 2, L]
        # Compute the timestep embedding.
        if t is not None and self.time_mlp is not None:
            t_emb = self.time_mlp(t)
        else:
            t_emb = None
        t_emb += self.type_embedding(type)  # Add the task embedding.

        h = self.init_conv(x)             # [B, base_channels, L]

        # Encoder
        skips = []
        for res_blocks, attn, down in zip(self.down_blocks, self.down_attns, self.downs + [None]):
            for block in res_blocks:
                h = block(h, t_emb)
            if attn is not None:
                h = attn(h)
            skips.append(h)               # Save the skip features before downsampling.
            if down is not None:
                h = down(h)               # Downsample

        # Bottleneck
        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, t_emb)

        # Decoder
        # Consume encoder features in reverse order.
        for i, (res_blocks, attn) in enumerate(zip(self.up_blocks, self.up_attns)):
            skip = skips.pop()            # Get the skip features for this level.
            if i > 0:                     # Skip upsampling at the deepest level.
                h = self.ups[i-1](h)      # Match the length of the skip features.
            h = torch.cat([h, skip], dim=1)   # Concatenate along the channel axis.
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
        # Look up cumulative alpha products at both timesteps.
        alpha_bar_t = extract(self.alphas_cumprod, t_curr, x.shape)
        alpha_bar_prev = extract(self.alphas_cumprod, t_prev, x.shape)  # Cumulative product at the previous sampled timestep

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_alpha_bar_prev = torch.sqrt(alpha_bar_prev)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)

        # Predict the noise at the current timestep.
        eps_theta = model(x, env_spectra, type, t_curr)

        # Estimate the clean spectrum.
        x0_pred = (x - sqrt_one_minus_alpha_bar_t * eps_theta) / sqrt_alpha_bar_t

        # Compute the DDIM noise scale.
        sigma_t = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * torch.sqrt(1 - alpha_bar_t / alpha_bar_prev)

        # Direction term
        direction = torch.sqrt(1 - alpha_bar_prev - sigma_t**2) * eps_theta

        # Random noise
        noise = torch.randn_like(x)

        # Update the sample at the previous timestep.
        x_prev = sqrt_alpha_bar_prev * x0_pred + direction + sigma_t * noise
        return x_prev
    
    @torch.no_grad()
    def p_sample_loop_ddim(self, model, env_spectra, shape, type=None, timesteps=100):
        """Run DDIM sampling with the requested number of timesteps."""
        device = next(model.parameters()).device
        b = shape[0]


        # Build the sampling schedule.
        step_seq = np.linspace(self.timesteps - 1, 0, timesteps + 1, dtype=int)
        step_seq[-1] = 0  # End at timestep zero.
        # Start from pure noise.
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