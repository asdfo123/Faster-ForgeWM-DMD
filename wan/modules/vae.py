# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import logging
import os

import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from .fused_ops_triton import vae_rms_silu_pad_cl3d

__all__ = [
    'WanVAE',
]

CACHE_T = 2


class CausalConv3d(nn.Conv3d):
    """
    Causal 3d convolusion.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (self.padding[2], self.padding[2], self.padding[1],
                         self.padding[1], 2 * self.padding[0], 0)
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)

        return super().forward(x)


class RMS_norm(nn.Module):

    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.

    def forward(self, x):
        return F.normalize(
            x, dim=(1 if self.channel_first else
                    -1)) * self.scale * self.gamma + self.bias


class Upsample(nn.Upsample):

    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):

    def __init__(self, dim, mode):
        assert mode in ('none', 'upsample2d', 'upsample3d', 'downsample2d',
                        'downsample3d')
        super().__init__()
        self.dim = dim
        self.mode = mode

        # layers
        if mode == 'upsample2d':
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2., 2.), mode='nearest'),
                nn.Conv2d(dim, dim // 2, 3, padding=1))
        elif mode == 'upsample3d':
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2., 2.), mode='nearest'),
                nn.Conv2d(dim, dim // 2, 3, padding=1))
            self.time_conv = CausalConv3d(
                dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))

        elif mode == 'downsample2d':
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == 'downsample3d':
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        if self.mode == 'upsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = 'Rep'
                    feat_idx[0] += 1
                else:

                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[
                            idx] is not None and feat_cache[idx] != 'Rep':
                        # cache last frame of last two chunk
                        cache_x = torch.cat([
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                                cache_x.device), cache_x
                        ],
                            dim=2)
                    if cache_x.shape[2] < 2 and feat_cache[
                            idx] is not None and feat_cache[idx] == 'Rep':
                        cache_x = torch.cat([
                            torch.zeros_like(cache_x).to(cache_x.device),
                            cache_x
                        ],
                            dim=2)
                    if feat_cache[idx] == 'Rep':
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1

                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]),
                                    3)
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.resample(x)
        x = rearrange(x, '(b t) c h w -> b c t h w', t=t)

        if self.mode == 'downsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:

                    cache_x = x[:, :, -1:, :, :].clone()
                    # if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx]!='Rep':
                    #     # cache last frame of last two chunk
                    #     cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)

                    x = self.time_conv(
                        torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x

    def init_weight(self, conv):
        conv_weight = conv.weight
        nn.init.zeros_(conv_weight)
        c1, c2, t, h, w = conv_weight.size()
        one_matrix = torch.eye(c1, c2)
        init_matrix = one_matrix
        nn.init.zeros_(conv_weight)
        # conv_weight.data[:,:,-1,1,1] = init_matrix * 0.5
        conv_weight.data[:, :, 1, 0, 0] = init_matrix  # * 0.5
        conv.weight.data.copy_(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def init_weight2(self, conv):
        conv_weight = conv.weight.data
        nn.init.zeros_(conv_weight)
        c1, c2, t, h, w = conv_weight.size()
        init_matrix = torch.eye(c1 // 2, c2)
        # init_matrix = repeat(init_matrix, 'o ... -> (o 2) ...').permute(1,0,2).contiguous().reshape(c1,c2)
        conv_weight[:c1 // 2, :, -1, 0, 0] = init_matrix
        conv_weight[c1 // 2:, :, -1, 0, 0] = init_matrix
        conv.weight.data.copy_(conv_weight)
        nn.init.zeros_(conv.bias.data)


class ResidualBlock(nn.Module):

    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # layers
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False), nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False), nn.SiLU(), nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1))
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) \
            if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    # cache last frame of last two chunk
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                            cache_x.device), cache_x
                    ],
                        dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # zero out the last layer params
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.norm(x)
        # compute query, key, value
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3,
                                         -1).permute(0, 1, 3,
                                                     2).contiguous().chunk(
                                                         3, dim=-1)

        # apply attention
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
        )
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)

        # output
        x = self.proj(x)
        x = rearrange(x, '(b t) c h w-> b c t h w', t=t)
        return x + identity


class Encoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # downsample block
            if i != len(dim_mult) - 1:
                mode = 'downsample3d' if temperal_downsample[
                    i] else 'downsample2d'
                downsamples.append(Resample(out_dim, mode=mode))
                scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout), AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout))

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1))

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                        cache_x.device), cache_x
                ],
                    dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        # downsamples
        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # middle
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    # cache last frame of last two chunk
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                            cache_x.device), cache_x
                    ],
                        dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Decoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_upsample=[False, True, True],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2**(len(dim_mult) - 2)

        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout), AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout))

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if i == 1 or i == 2 or i == 3:
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # upsample block
            if i != len(dim_mult) - 1:
                mode = 'upsample3d' if temperal_upsample[i] else 'upsample2d'
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            CausalConv3d(out_dim, 3, 3, padding=1))

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        # conv1
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                        cache_x.device), cache_x
                ],
                    dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        # middle
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # upsamples
        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    # cache last frame of last two chunk
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                            cache_x.device), cache_x
                    ],
                        dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


def count_conv3d(model):
    count = 0
    for m in model.modules():
        if isinstance(m, CausalConv3d):
            count += 1
    return count


class WanVAE_(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]

        # modules
        self.encoder = Encoder3d(dim, z_dim * 2, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_downsample, dropout)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim, z_dim, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_upsample, dropout)
        self.clear_cache()
        self._zero_ss_cache = {}
        self._zero_ss_verified = False
        self._zero_ss_disabled = False
        self._zero_ss_hits = 0
        self._cone_cl3d_ready = False
        self._cone_ss_cache = {}

    def _ensure_cone_cl3d(self):
        if self._cone_cl3d_ready:
            return
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
            elif isinstance(m, nn.Conv2d):
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        self._cone_cl3d_ready = True

    @staticmethod
    def _c3d_cl(layer: CausalConv3d, x_cl: torch.Tensor) -> torch.Tensor:
        pw, _, ph, _, _, _ = layer._padding
        return F.conv3d(
            x_cl, layer.weight, layer.bias, layer.stride, (0, ph, pw), layer.dilation, layer.groups
        )

    @classmethod
    def _ss_c3d(cls, layer: CausalConv3d, ss_1f: torch.Tensor) -> torch.Tensor:
        if layer.kernel_size[0] == 1:
            return cls._c3d_cl(layer, ss_1f)
        x3 = ss_1f.expand(-1, -1, 3, -1, -1).contiguous(memory_format=torch.channels_last_3d)
        return cls._c3d_cl(layer, x3)

    def _build_cone_steady_state(self, h_pix: int, w_pix: int, dtype: torch.dtype, device: torch.device):
        enc = self.encoder
        ss = {}
        z1 = torch.empty(
            (1, 3, 1, h_pix, w_pix), dtype=dtype, device=device, memory_format=torch.channels_last_3d
        ).zero_()
        h = self._ss_c3d(enc.conv1, z1)
        ss["conv1"] = h
        last_ds3d_idx = -1
        for j, layer in enumerate(enc.downsamples):
            if isinstance(layer, Resample) and layer.mode == "downsample3d":
                last_ds3d_idx = j
        ss["last_ds3d_idx"] = last_ds3d_idx
        for j, layer in enumerate(enc.downsamples):
            if j > last_ds3d_idx:
                break
            if isinstance(layer, ResidualBlock):
                sc = self._c3d_cl(layer.shortcut, h) if not isinstance(layer.shortcut, nn.Identity) else h
                r = layer.residual
                a1 = vae_rms_silu_pad_cl3d(h, r[0], t_left=0)
                ss[f"ds{j}_a1"] = a1
                c1 = self._ss_c3d(r[2], a1)
                a2 = vae_rms_silu_pad_cl3d(c1, r[3], t_left=0)
                ss[f"ds{j}_a2"] = a2
                c2 = self._ss_c3d(r[6], a2)
                h = c2 + sc
                ss[f"ds{j}"] = h
                ss[f"ds{j}_sc"] = sc
            elif isinstance(layer, Resample):
                h2d = layer.resample(
                    h.squeeze(2).to(memory_format=torch.channels_last)
                ).unsqueeze(2).to(memory_format=torch.channels_last_3d)
                ss[f"ds{j}_2d"] = h2d
                h = self._ss_c3d(layer.time_conv, h2d) if layer.mode == "downsample3d" else h2d
                ss[f"ds{j}"] = h
        return ss

    def _encode_first_frame_cone_cl3d(self, first_frame, num_pixel_frames, scale):
        self._ensure_cone_cl3d()
        h_pix, w_pix = first_frame.shape[-2], first_frame.shape[-1]
        dev, dtype = first_frame.device, first_frame.dtype
        key = (h_pix, w_pix, dtype, dev)
        ss = self._cone_ss_cache.get(key)
        if ss is None:
            ss = self._build_cone_steady_state(h_pix, w_pix, dtype, dev)
            self._cone_ss_cache[key] = ss

        enc = self.encoder
        F_lat = 1 + (num_pixel_frames - 1) // 4
        last_ds3d_idx = ss["last_ds3d_idx"]

        # [0, 0, first_frame, 0, 0] in CL3D -> conv1 -> T=3 varying frames
        x0 = torch.empty(
            (1, 3, 5, h_pix, w_pix), dtype=dtype, device=dev, memory_format=torch.channels_last_3d
        ).zero_()
        x0[:, :, 2:3] = first_frame
        h = self._c3d_cl(enc.conv1, x0)

        for j, layer in enumerate(enc.downsamples):
            if isinstance(layer, ResidualBlock):
                r = layer.residual
                if j < last_ds3d_idx:
                    sc_var = self._c3d_cl(layer.shortcut, h) if not isinstance(layer.shortcut, nn.Identity) else h
                    a1 = vae_rms_silu_pad_cl3d(h, r[0], t_left=2, tail_1f_cl=ss[f"ds{j}_a1"], t_tail=2)
                    c1 = self._c3d_cl(r[2], a1)
                    a2 = vae_rms_silu_pad_cl3d(c1, r[3], t_left=2, tail_1f_cl=ss[f"ds{j}_a2"], t_tail=2)
                    c2 = self._c3d_cl(r[6], a2)
                    K = sc_var.shape[2]
                    c2[:, :, :K].add_(sc_var)
                    c2[:, :, K:].add_(ss[f"ds{j}_sc"])
                    h = c2
                else:
                    sc = self._c3d_cl(layer.shortcut, h) if not isinstance(layer.shortcut, nn.Identity) else h
                    c1 = self._c3d_cl(r[2], vae_rms_silu_pad_cl3d(h, r[0], t_left=2))
                    c2 = self._c3d_cl(r[6], vae_rms_silu_pad_cl3d(c1, r[3], t_left=2))
                    h = c2.add_(sc)
            elif isinstance(layer, Resample):
                # CL3D [1, C, T, H, W] -> zero-copy NHWC [T, C, H, W] -> resample -> zero-copy CL3D
                h_nhwc = h.squeeze(0).permute(1, 0, 2, 3)
                y_nhwc = layer.resample(h_nhwc)
                h2d = y_nhwc.permute(1, 0, 2, 3).unsqueeze(0)
                if not h2d.is_contiguous(memory_format=torch.channels_last_3d):
                    h2d = h2d.contiguous(memory_format=torch.channels_last_3d)
                if layer.mode == "downsample3d":
                    t = h2d.shape[2]
                    need_total = t + 2 if (t % 2 == 1) else t + 1
                    h2d_ext = torch.empty(
                        (1, h2d.shape[1], need_total, h2d.shape[3], h2d.shape[4]),
                        dtype=dtype, device=dev, memory_format=torch.channels_last_3d,
                    )
                    h2d_ext[:, :, :t].copy_(h2d)
                    h2d_ext[:, :, t:].copy_(ss[f"ds{j}_2d"])
                    h_down = self._c3d_cl(layer.time_conv, h2d_ext)
                    if j == last_ds3d_idx:
                        h_full = torch.empty(
                            (1, h_down.shape[1], F_lat, h_down.shape[3], h_down.shape[4]),
                            dtype=dtype, device=dev, memory_format=torch.channels_last_3d,
                        )
                        h_full[:, :, :1].copy_(h2d[:, :, :1])
                        k_d = min(h_down.shape[2], F_lat - 1)
                        if k_d > 0:
                            h_full[:, :, 1:1 + k_d].copy_(h_down[:, :, :k_d])
                        if 1 + k_d < F_lat:
                            h_full[:, :, 1 + k_d:].copy_(ss[f"ds{j}"])
                        h = h_full
                    else:
                        h = torch.empty(
                            (1, h_down.shape[1], 1 + h_down.shape[2], h_down.shape[3], h_down.shape[4]),
                            dtype=dtype, device=dev, memory_format=torch.channels_last_3d,
                        )
                        h[:, :, :1].copy_(h2d[:, :, :1])
                        h[:, :, 1:].copy_(h_down)
                else:
                    h = h2d

        for layer in enc.middle:
            if isinstance(layer, ResidualBlock):
                r = layer.residual
                sc = self._c3d_cl(layer.shortcut, h) if not isinstance(layer.shortcut, nn.Identity) else h
                c1 = self._c3d_cl(r[2], vae_rms_silu_pad_cl3d(h, r[0], t_left=2))
                c2 = self._c3d_cl(r[6], vae_rms_silu_pad_cl3d(c1, r[3], t_left=2))
                h = c2.add_(sc)
            else:
                h = layer(h).contiguous(memory_format=torch.channels_last_3d)

        h = self._c3d_cl(enc.head[2], vae_rms_silu_pad_cl3d(h, enc.head[0], t_left=2))
        mu, _ = self._c3d_cl(self.conv1, h).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        return mu.contiguous()

    def _decode_1f_cl3d(self, z, scale):
        self._ensure_cone_cl3d()
        dec = self.decoder
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        z_cl = z.contiguous(memory_format=torch.channels_last_3d)
        x = self._c3d_cl(self.conv2, z_cl)
        x_pad = torch.empty(
            (1, x.shape[1], 3, x.shape[3], x.shape[4]),
            dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d,
        ).zero_()
        x_pad[:, :, 2:3].copy_(x)
        x = self._c3d_cl(dec.conv1, x_pad)
        for layer in dec.middle:
            if isinstance(layer, ResidualBlock):
                r = layer.residual
                sc = self._c3d_cl(layer.shortcut, x) if not isinstance(layer.shortcut, nn.Identity) else x
                c1 = self._c3d_cl(r[2], vae_rms_silu_pad_cl3d(x, r[0], t_left=2))
                c2 = self._c3d_cl(r[6], vae_rms_silu_pad_cl3d(c1, r[3], t_left=2))
                x = c2.add_(sc)
            else:
                x = layer(x).contiguous(memory_format=torch.channels_last_3d)
        for layer in dec.upsamples:
            if isinstance(layer, ResidualBlock):
                r = layer.residual
                sc = self._c3d_cl(layer.shortcut, x) if not isinstance(layer.shortcut, nn.Identity) else x
                c1 = self._c3d_cl(r[2], vae_rms_silu_pad_cl3d(x, r[0], t_left=2))
                c2 = self._c3d_cl(r[6], vae_rms_silu_pad_cl3d(c1, r[3], t_left=2))
                x = c2.add_(sc)
            else:
                # 1-frame decode: Resample skips time_conv on the first frame (feat_cache[idx] is None)
                x_nhwc = x.squeeze(0).permute(1, 0, 2, 3)
                y_nhwc = layer.resample(x_nhwc)
                x = y_nhwc.permute(1, 0, 2, 3).unsqueeze(0).contiguous(memory_format=torch.channels_last_3d)
        x = self._c3d_cl(dec.head[2], vae_rms_silu_pad_cl3d(x, dec.head[0], t_left=2))
        return x.contiguous()

    def _run_encoder_stages(self, x_chunk, start_stage, feat_cache, feat_idx):
        enc = self.encoder
        h = x_chunk
        num_ds = len(enc.downsamples)
        if start_stage == 0:
            idx = feat_idx[0]
            cache_x = h[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                        cache_x.device), cache_x
                ], dim=2)
            h = enc.conv1(h, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        ds_start = max(0, start_stage - 1)
        for j in range(ds_start, num_ds):
            h = enc.downsamples[j](h, feat_cache, feat_idx)
        for layer in enc.middle:
            if isinstance(layer, ResidualBlock):
                h = layer(h, feat_cache, feat_idx)
            else:
                h = layer(h)
        for layer in enc.head:
            if isinstance(layer, CausalConv3d):
                idx = feat_idx[0]
                cache_x = h[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                            cache_x.device), cache_x
                    ], dim=2)
                h = layer(h, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                h = layer(h)
        return h

    def _build_zero_steady_state(self, h_pix, w_pix, dtype, device):
        """Precompute exact causal steady-state tensors for trailing all-zero 4-frame chunks."""
        enc = self.encoder
        num_ds = len(enc.downsamples)
        num_tracked = 1 + num_ds
        probe_chunks = 20

        stage_cache_start = [0] * (num_tracked + 1)
        slot = 1  # conv1 uses slot 0
        stage_cache_start[1] = slot
        for j, layer in enumerate(enc.downsamples):
            if isinstance(layer, ResidualBlock):
                slot += sum(1 for l in layer.residual if isinstance(l, CausalConv3d))
            elif isinstance(layer, Resample) and layer.mode == 'downsample3d':
                slot += 1
            stage_cache_start[j + 2] = slot

        zero_chunk4 = torch.zeros((1, 3, 4, h_pix, w_pix), dtype=dtype, device=device)

        def _trace_one(frame0):
            fc = [None] * count_conv3d(enc)
            outs = [[] for _ in range(num_tracked)]
            for i in range(probe_chunks):
                idx_box = [0]
                h = frame0 if i == 0 else zero_chunk4
                c_idx = idx_box[0]
                cache_x = h[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and fc[c_idx] is not None:
                    cache_x = torch.cat([
                        fc[c_idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ], dim=2)
                h = enc.conv1(h, fc[c_idx])
                fc[c_idx] = cache_x
                idx_box[0] += 1
                outs[0].append(h)
                for j, layer in enumerate(enc.downsamples):
                    h = layer(h, fc, idx_box)
                    outs[j + 1].append(h)
            return outs

        o0 = _trace_one(torch.zeros((1, 3, 1, h_pix, w_pix), dtype=dtype, device=device))
        o1 = _trace_one(torch.ones((1, 3, 1, h_pix, w_pix), dtype=dtype, device=device))

        steady_i = []
        for k in range(num_tracked):
            ref_t = o0[k][-1]
            si = probe_chunks
            for i in range(1, probe_chunks):
                if all(torch.equal(o0[k][m], ref_t) and torch.equal(o1[k][m], ref_t)
                       for m in range(i, probe_chunks)):
                    si = i
                    break
            steady_i.append(si)

        chunk_entry = {}
        ss_tensors = {}
        for i in range(1, 64):
            best_k = -1
            for k in range(num_tracked):
                if steady_i[k] <= i:
                    best_k = k
            if best_k >= 0:
                if best_k not in ss_tensors:
                    ss_tensors[best_k] = o0[best_k][-1].detach().clone()
                chunk_entry[i] = (best_k + 1, stage_cache_start[best_k + 1], ss_tensors[best_k])

        del o0, o1
        return {
            'zero_chunk4': zero_chunk4,
            'chunk_entry': chunk_entry,
            'steady_i': steady_i,
        }

    def encode_first_frame_padded(self, first_frame, num_pixel_frames, scale):
        """Fast path for encode([first_frame, zeros(num_pixel_frames-1)]).

        Dispatches to the cone-of-influence CL3D/Triton N1 path when
        FORGEWM_DMD_OPT_VAE_CONE=1, or the steady-state zero-padding prefix cache
        otherwise.
        """
        if (
            os.environ.get("FORGEWM_DMD_OPT_VAE_CONE", "0") == "1"
            and first_frame.is_cuda
            and first_frame.shape[0] == 1
            and first_frame.shape[2] == 1
            and (num_pixel_frames - 1) % 4 == 0
        ):
            return self._encode_first_frame_cone_cl3d(first_frame, num_pixel_frames, scale)
        if self._zero_ss_disabled or first_frame.shape[0] != 1 or first_frame.shape[2] != 1:
            b, c, _, h, w = first_frame.shape
            pad = torch.zeros((b, c, num_pixel_frames - 1, h, w),
                              dtype=first_frame.dtype, device=first_frame.device)
            return self.encode(torch.cat([first_frame, pad], dim=2), scale)

        h_pix, w_pix = first_frame.shape[-2], first_frame.shape[-1]
        key = (h_pix, w_pix, first_frame.dtype, first_frame.device)
        entry = self._zero_ss_cache.get(key)
        if entry is None:
            entry = self._build_zero_steady_state(h_pix, w_pix, first_frame.dtype, first_frame.device)
            self._zero_ss_cache[key] = entry

        self.clear_cache()
        iter_ = 1 + (num_pixel_frames - 1) // 4
        zero_chunk4 = entry['zero_chunk4']
        chunk_entry = entry['chunk_entry']
        fc = self._enc_feat_map
        outs = []
        for i in range(iter_):
            if i == 0:
                self._enc_conv_idx = [0]
                out_i = self._run_encoder_stages(first_frame, 0, fc, self._enc_conv_idx)
            else:
                ce = chunk_entry.get(i)
                if ce is not None:
                    start_stage, cache_pos, ss_in = ce
                    self._enc_conv_idx = [cache_pos]
                    out_i = self._run_encoder_stages(ss_in, start_stage, fc, self._enc_conv_idx)
                else:
                    self._enc_conv_idx = [0]
                    out_i = self._run_encoder_stages(zero_chunk4, 0, fc, self._enc_conv_idx)
            outs.append(out_i)
        out = torch.cat(outs, dim=2)
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(
                1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        self.clear_cache()

        if not self._zero_ss_verified:
            pad = torch.zeros((1, first_frame.shape[1], num_pixel_frames - 1, h_pix, w_pix),
                              dtype=first_frame.dtype, device=first_frame.device)
            ref_mu = self.encode(torch.cat([first_frame, pad], dim=2), scale)
            if not torch.equal(mu, ref_mu):
                logging.warning("[vae_fast] Live bitwise check failed; disabling zero steady-state cache.")
                self._zero_ss_disabled = True
                self._zero_ss_cache.clear()
                return ref_mu
            self._zero_ss_verified = True

        self._zero_ss_hits += 1
        return mu

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)
        return x_recon, mu, log_var

    def encode(self, x, scale):
        self.clear_cache()
        # cache
        t = x.shape[2]
        iter_ = 1 + (t - 1) // 4
        # 对encode输入的x，按时间拆分为1、4、4、4....
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0:
                out = self.encoder(
                    x[:, :, :1, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx)
            else:
                out_ = self.encoder(
                    x[:, :, 1 + 4 * (i - 1):1 + 4 * i, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx)
                out = torch.cat([out, out_], 2)
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(
                1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        self.clear_cache()
        return mu

    def decode(self, z, scale):
        if (
            os.environ.get("FORGEWM_DMD_OPT_VAE_CONE", "0") == "1"
            and z.is_cuda
            and z.shape[0] == 1
            and z.shape[2] == 1
        ):
            return self._decode_1f_cl3d(z, scale)
        self.clear_cache()
        # z: [b,c,t,h,w]
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(
                1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2]
        x = self.conv2(z)
        for i in range(iter_):
            self._conv_idx = [0]
            if i == 0:
                out = self.decoder(
                    x[:, :, i:i + 1, :, :],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx)
            else:
                out_ = self.decoder(
                    x[:, :, i:i + 1, :, :],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx)
                out = torch.cat([out, out_], 2)
        self.clear_cache()
        return out

    def cached_decode(self, z, scale):
        # z: [b,c,t,h,w]
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(
                1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2]
        x = self.conv2(z)
        for i in range(iter_):
            self._conv_idx = [0]
            if i == 0:
                out = self.decoder(
                    x[:, :, i:i + 1, :, :],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx)
            else:
                out_ = self.decoder(
                    x[:, :, i:i + 1, :, :],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx)
                out = torch.cat([out, out_], 2)
        return out

    def sample(self, imgs, deterministic=False):
        mu, log_var = self.encode(imgs)
        if deterministic:
            return mu
        std = torch.exp(0.5 * log_var.clamp(-30.0, 20.0))
        return mu + std * torch.randn_like(std)

    def clear_cache(self):
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        # cache encode
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num


def _video_vae(pretrained_path=None, z_dim=None, device='cpu', **kwargs):
    """
    Autoencoder3d adapted from Stable Diffusion 1.x, 2.x and XL.
    """
    # params
    cfg = dict(
        dim=96,
        z_dim=z_dim,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0)
    cfg.update(**kwargs)

    # init model
    with torch.device('meta'):
        model = WanVAE_(**cfg)

    # load checkpoint
    logging.info(f'loading {pretrained_path}')
    model.load_state_dict(
        torch.load(pretrained_path, map_location=device), assign=True)

    return model


class WanVAE:

    def __init__(self,
                 z_dim=16,
                 vae_pth='cache/vae_step_411000.pth',
                 dtype=torch.float,
                 device="cuda"):
        self.dtype = dtype
        self.device = device

        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=dtype, device=device)
        self.std = torch.tensor(std, dtype=dtype, device=device)
        self.scale = [self.mean, 1.0 / self.std]

        # init model
        self.model = _video_vae(
            pretrained_path=vae_pth,
            z_dim=z_dim,
        ).eval().requires_grad_(False).to(device)

    def encode(self, videos):
        """
        videos: A list of videos each with shape [C, T, H, W].
        """
        with amp.autocast(dtype=self.dtype):
            return [
                self.model.encode(u.unsqueeze(0), self.scale).float().squeeze(0)
                for u in videos
            ]

    def decode(self, zs):
        with amp.autocast(dtype=self.dtype):
            return [
                self.model.decode(u.unsqueeze(0),
                                  self.scale).float().clamp_(-1, 1).squeeze(0)
                for u in zs
            ]
