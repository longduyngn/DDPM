"""U-Net with the layout of the DDPM paper, sized by the config."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules import (Attention, Downsample, ResBlock, Upsample,
                         group_norm, timestep_embedding, zero_)


class Block(nn.Module):
    """ResBlock, optionally followed by self-attention."""

    def __init__(self, in_ch, out_ch, temb_dim, dropout, use_attn, num_heads):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, temb_dim, dropout)
        self.attn = Attention(out_ch, num_heads) if use_attn else None

    def forward(self, x, temb):
        x = self.res(x, temb)
        return x if self.attn is None else self.attn(x)


class UNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ch = cfg.base_ch
        self.base_ch = ch
        self.legacy = cfg.legacy_ckpt
        temb_dim = ch * 4
        self.time_mlp = nn.Sequential(nn.Linear(ch, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.conv_in = nn.Conv2d(cfg.channels, ch, 3, padding=1)

        def block(i, o, res):
            return Block(i, o, temb_dim, cfg.dropout, res in cfg.attn_resolutions, cfg.num_heads)

        # Encoder: remember the channel count of every output that becomes a skip.
        self.down = nn.ModuleList()
        skips, cur, res = [ch], ch, cfg.image_size
        for level, mult in enumerate(cfg.ch_mults):
            for _ in range(cfg.num_res_blocks):
                self.down.append(block(cur, ch * mult, res))
                cur = ch * mult
                skips.append(cur)
            if level != len(cfg.ch_mults) - 1:
                self.down.append(Downsample(cur))
                skips.append(cur)
                res //= 2

        self.mid1 = Block(cur, cur, temb_dim, cfg.dropout, True, cfg.num_heads)
        self.mid2 = Block(cur, cur, temb_dim, cfg.dropout, False, cfg.num_heads)

        # Decoder: one block more per level than the encoder, each consuming one skip.
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(cfg.ch_mults))):
            for _ in range(cfg.num_res_blocks + 1):
                self.up.append(block(cur + skips.pop(), ch * mult, res))
                cur = ch * mult
            if level != 0:
                self.up.append(Upsample(cur))
                res *= 2
        assert not skips

        self.norm_out = group_norm(cur)
        self.conv_out = zero_(nn.Conv2d(cur, cfg.channels, 3, padding=1))

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.base_ch, self.legacy))
        h = self.conv_in(x)
        skips = [h]
        for layer in self.down:
            h = layer(h) if isinstance(layer, Downsample) else layer(h, temb)
            skips.append(h)
        h = self.mid2(self.mid1(h, temb), temb)
        for layer in self.up:
            if isinstance(layer, Upsample):
                h = layer(h)
            else:
                h = layer(torch.cat([h, skips.pop()], dim=1), temb)
        return self.conv_out(F.silu(self.norm_out(h)))
