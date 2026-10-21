import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
   
        device = t.device
        half_dim = self.dim // 2
        
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        
        emb = t[:, None] * emb[None, :]
        
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ResNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim=256, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.act1  = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_ch * 2)
        )

        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act2  = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(self.act1(self.norm1(x)))

        emb_out = self.emb_proj(emb)[:, :, None, None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift

        h = self.conv2(self.act2(h))
        return h + self.skip(x)


class SelfAttention2D(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False) # 1x1 conv stores W_Q, W_K, and W_V stacked along the output-channel dimension
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h) # [B, 3*C, H, W]

        qkv = qkv.reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2] # each [B, heads, head_dim, N]
        q, k, v = q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)

        attn_out = F.scaled_dot_product_attention(q, k, v) # Pytorch FlashAttention

        attn_out = attn_out.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(attn_out) # Skip connection