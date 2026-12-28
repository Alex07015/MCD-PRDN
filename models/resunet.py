import math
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
class ResUNet(nn.Module):
    def __init__(self,
                 in_channels=1,
                 out_channels=1,
                 base_channels=32,
                 channel_mults=[1, 2, 4, 8, 8],
                 time_emb_dim=None,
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
        self.type_embedding = nn.Embedding(5, time_emb_dim)  # Task embedding

    def forward(self, x, type, t=None):
        # Compute the timestep embedding.
        if t is not None and self.time_mlp is not None:
            t_emb = self.time_mlp(t)
            t_emb += self.type_embedding(type)
        else:
            t_emb = self.type_embedding(type)   # Use only the task embedding.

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