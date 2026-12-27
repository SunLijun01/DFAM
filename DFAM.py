import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
from functools import partial
from typing import Callable
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from einops import repeat
from thop import profile


# ==========================================
# 1. Supporting Basic Modules (LayerNorm...)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, num_feat, squeeze_factor=16):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid())

    def forward(self, x):
        return x * self.attention(x)


# ==========================================
# 2. DALS (Direction-Aware Learnable Scanning)
# ==========================================
class LocalDirectionEstimation(nn.Module):
    """局部方向估计 (LDE): 用结构张量估计每个像素的主方向"""

    def __init__(self):
        super().__init__()
        self.sobel_x = nn.Conv2d(1, 1, 3, padding=1, bias=False)  # 单通道3×3卷积作为算子
        self.sobel_y = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        with torch.no_grad():
            self.sobel_x.weight.copy_(torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=torch.float32))  # 权重矩阵固定 计算图像水平方向梯度变化
            self.sobel_y.weight.copy_(torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], dtype=torch.float32))  # 权重矩阵固定 计算图像垂直方向梯度变化
        self.sobel_x.weight.requires_grad_(False)  # 不参与训练
        self.sobel_y.weight.requires_grad_(False)

    def forward(self, x):
        gray = x.mean(dim=1, keepdim=True)  # 灰度化 输入是单通道
        gx = self.sobel_x(gray) # 每个像素在水平方向上的梯度
        gy = self.sobel_y(gray)

        gxx = F.avg_pool2d(gx * gx, 5, stride=1, padding=2) # 结构张量矩阵
        gyy = F.avg_pool2d(gy * gy, 5, stride=1, padding=2)
        gxy = F.avg_pool2d(gx * gy, 5, stride=1, padding=2)

        theta = 0.5 * torch.atan2(2 * gxy, gxx - gyy + 1e-6)  # 主方向
        theta = theta % math.pi

        coherence = torch.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2 + 1e-12)  # 置信度
        coherence = coherence / (gxx + gyy + 1e-3)
        coherence = coherence.clamp(0.0, 1.0)
        return theta, coherence


class DALS(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2., **kwargs):
        super().__init__()
        self.d_model = d_model # input_channel
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16)
        self.lde = LocalDirectionEstimation()

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2) # 利用线性层把通道数*2
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, groups=self.d_inner, bias=True,
                                kernel_size=d_conv, padding=(d_conv - 1) // 2)  # 深度可分离卷积
        self.act = nn.SiLU()

        self.x_proj_weight = nn.Parameter(torch.stack(
            [nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False).weight for _ in range(4)], dim=0))
        self.dt_projs_weight = nn.Parameter(
            torch.stack([self._dt_init(self.dt_rank, self.d_inner) for _ in range(4)], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([torch.zeros(self.d_inner) for _ in range(4)], dim=0))

        A = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner)
        self.A_logs = nn.Parameter(torch.stack([torch.log(A) for _ in range(4)], dim=0))
        self.Ds = nn.Parameter(torch.stack([torch.ones(self.d_inner) for _ in range(4)], dim=0))

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model)
        self._diag_cache = {}

    def _dt_init(self, dt_rank, d_inner):
        return nn.Linear(dt_rank, d_inner, bias=True).weight

    def forward(self, x):
        B, H, W, C = x.shape
        L = H * W

        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)

        x_conv = x_inner.permute(0, 3, 1, 2).contiguous()
        x_conv = self.act(self.conv2d(x_conv))

        theta, coherence = self.lde(x_conv)

        perm_main = self._diag_perm(H, W, False, x_conv.device)
        perm_anti = self._diag_perm(H, W, True, x_conv.device)
        x_flat = x_conv.flatten(2)

        seqs = [
            x_flat,
            x_conv.transpose(2, 3).contiguous().view(B, self.d_inner, L),
            x_flat.index_select(2, perm_main),
            x_flat.index_select(2, perm_anti)
        ]
        xs = torch.stack(seqs, dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        xs_flat = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, 4, -1, L)
        Cs = Cs.float().view(B, 4, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        out_y = selective_scan_fn(
            xs_flat, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias, delta_softplus=True, return_last_state=False
        ).view(B, 4, self.d_inner, L)

        out_0 = out_y[:, 0].view(B, self.d_inner, H, W)
        out_1 = out_y[:, 1].view(B, self.d_inner, W, H).transpose(2, 3)
        out_2 = self._unpack_diag(out_y[:, 2], perm_main, H, W)
        out_3 = self._unpack_diag(out_y[:, 3], perm_anti, H, W)

        weights = self._get_direction_weights(theta, coherence)
        self.last_direction_weights = weights.detach()
        self.last_theta = theta.detach()
        self.last_coherence = coherence.detach()

        y = (weights[:, 0:1] * out_0 + weights[:, 1:2] * out_1 +
             weights[:, 2:3] * out_2 + weights[:, 3:4] * out_3)

        y = y.permute(0, 2, 3, 1).contiguous()
        y = self.out_norm(y)
        y = y * F.silu(z)
        return self.out_proj(y)

    def _diag_perm(self, H, W, anti, device):
        key = (H, W, anti, str(device))
        if key not in self._diag_cache:
            rows = torch.arange(H, device=device).view(H, 1).expand(H, W)
            cols = torch.arange(W, device=device).view(1, W).expand(H, W)
            diag = rows + cols if anti else rows - cols
            diag = diag - diag.min()
            order = diag.flatten() * (H * W) + torch.arange(H * W, device=device)
            self._diag_cache[key] = torch.argsort(order)
        return self._diag_cache[key]

    @staticmethod
    def _unpack_diag(seq, perm, H, W):
        flat = torch.zeros_like(seq)
        flat.scatter_(2, perm.view(1, 1, -1).expand_as(flat), seq)
        return flat.view(seq.shape[0], seq.shape[1], H, W)

    def _get_direction_weights(self, theta, coherence):
        B, _, H, W = theta.shape
        angles = torch.tensor([0.0, math.pi / 2, math.pi / 4, 3 * math.pi / 4], device=theta.device)
        diff = torch.abs(theta - angles.view(1, 4, 1, 1))
        diff = torch.min(diff, math.pi - diff)
        directional = F.softmax(-diff * 2.0, dim=1)
        uniform = torch.full_like(directional, 0.25)
        return (1.0 - coherence) * uniform + coherence * directional


# ==========================================
# 3. FER (Frequency Expert Routing)
# ==========================================
class LocalFrequencyEnergyAnalysis(nn.Module):
    def __init__(self, window_size=8, low_ratio=0.15, high_ratio=0.35):
        super().__init__()
        self.window_size = window_size
        self.low_ratio = low_ratio
        self.high_ratio = high_ratio

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.window_size
        pad_h = (s - H % s) % s
        pad_w = (s - W % s) % s
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[2], x.shape[3]
        nH, nW = Hp // s, Wp // s

        x_win = x.view(B, C, nH, s, nW, s).permute(0, 1, 2, 4, 3, 5).contiguous().view(B, C, nH * nW, s, s)
        F_win = torch.fft.fft2(x_win, dim=(-2, -1))

        device = x.device
        fy = torch.fft.fftfreq(s, device=device)
        fx = torch.fft.fftfreq(s, device=device)
        gy, gx = torch.meshgrid(fy, fx, indexing='ij')
        radius = torch.sqrt(gy ** 2 + gx ** 2)
        r_max = radius.max()

        low_mask = (radius < self.low_ratio * r_max).float()
        high_mask = (radius >= self.high_ratio * r_max).float()
        mid_mask = 1.0 - low_mask - high_mask

        power = F_win.abs() ** 2
        E_low = (power * low_mask).sum(dim=(-2, -1))
        E_mid = (power * mid_mask).sum(dim=(-2, -1))
        E_high = (power * high_mask).sum(dim=(-2, -1))

        E = torch.stack([E_low, E_mid, E_high], dim=-1)
        E = E / (E.sum(dim=-1, keepdim=True) + 1e-6)
        E = E.mean(dim=1)

        E = E.view(B, nH, nW, 3).permute(0, 3, 1, 2).contiguous()
        E = F.interpolate(E, size=(H, W), mode='bilinear', align_corners=False)

        E_min = E.amin(dim=(2, 3), keepdim=True)
        E_max = E.amax(dim=(2, 3), keepdim=True)
        return (E - E_min) / (E_max - E_min + 1e-6)


class MultiScaleLFEA(nn.Module):
    def __init__(self, window_sizes=(8, 16), low_ratio=0.15, high_ratio=0.35, fuse_dim=16):
        super().__init__()
        self.branches = nn.ModuleList([
            LocalFrequencyEnergyAnalysis(window_size=s, low_ratio=low_ratio, high_ratio=high_ratio)
            for s in window_sizes
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(3 * len(window_sizes), fuse_dim, 1),
            nn.GELU(),
            nn.Conv2d(fuse_dim, 3, 1),
        )

    def forward(self, x):
        Es = [branch(x) for branch in self.branches]
        E = self.fuse(torch.cat(Es, dim=1))
        E_min = E.amin(dim=(2, 3), keepdim=True)
        E_max = E.amax(dim=(2, 3), keepdim=True)
        return (E - E_min) / (E_max - E_min + 1e-6)


def _make_fixed_average(dim, kernel_size):
    conv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False, padding_mode='replicate')
    with torch.no_grad():
        conv.weight.fill_(1.0 / (kernel_size * kernel_size))
    conv.weight.requires_grad_(False)
    return conv


class LowFreqExpert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return self.proj(x)


class MidFreqExpert(nn.Module): # 深度可分离卷积
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.SiLU()
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return self.proj(self.act(self.dwconv(x)))


class HighFreqExpert(nn.Module): # # 深度可分离卷积 + 残差连接
    def __init__(self, dim):

        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.SiLU()
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return self.proj(self.act(self.dwconv(x))) + x


class FrequencyExpertRouting(nn.Module):
    def __init__(self, dim, window_sizes=(8, 16)):
        super().__init__()
        self.lfea = MultiScaleLFEA(window_sizes=window_sizes)
        self.low_expert = LowFreqExpert(dim)
        self.mid_expert = MidFreqExpert(dim)
        self.high_expert = HighFreqExpert(dim)
        self.low3 = _make_fixed_average(dim, 3)
        self.low7 = _make_fixed_average(dim, 7)

        self.router = nn.Sequential(
            nn.Conv2d(3, 16, 1), nn.GELU(), nn.Conv2d(16, 3, 1)
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

        self.energy_scale = nn.Parameter(torch.ones(1))
        self.output_proj = nn.Conv2d(dim, dim, 1)
        with torch.no_grad():
            self.output_proj.weight.zero_()
            self.output_proj.bias.zero_()
            self.output_proj.weight[:, :, 0, 0].fill_(1.0)

    def forward(self, x):
        low = self.low7(x)
        low3 = self.low3(x)
        mid = low3 - low
        high = x - low3

        E = self.lfea(x)
        E_norm = E / (E.sum(dim=1, keepdim=True) + 1e-4)
        logits = self.router(E) + self.energy_scale * torch.log(E_norm + 1e-4)
        weights = F.softmax(logits, dim=1)
        self.last_weights = weights.detach()
        self.last_energy = E.detach()

        w_low, w_mid, w_high = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]
        out_low = self.low_expert(low)
        out_mid = self.mid_expert(mid)
        out_high = self.high_expert(high)

        out = w_low * out_low + w_mid * out_mid + w_high * out_high
        return self.output_proj(out)


# ==========================================
# 4. Direction–Frequency Adaptive Block
# ==========================================
class DFAB(nn.Module):
    def __init__(self, hidden_dim=0, drop_path=0., norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 attn_drop_rate=0, d_state=16, expand=2., **kwargs):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.global_op = DALS(d_model=hidden_dim, d_state=d_state, expand=expand)
        self.local_op = FrequencyExpertRouting(dim=hidden_dim, window_sizes=(8, 16))

        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(torch.ones(hidden_dim))
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.ones(hidden_dim))

        self.gamma_global = nn.Parameter(torch.ones(hidden_dim) * 0.1)
        self.gamma_local = nn.Parameter(torch.ones(hidden_dim) * 0.1)

    def forward(self, input, x_size):
        B, L, C = input.shape
        input = input.view(B, *x_size, C).contiguous()

        x = self.ln_1(input)
        x = input * self.skip_scale + self.gamma_global * self.drop_path(self.global_op(x))

        x_norm = self.ln_2(x).permute(0, 3, 1, 2).contiguous()
        local_out = self.local_op(x_norm).permute(0, 2, 3, 1).contiguous()
        x = x * self.skip_scale2 + self.gamma_local * local_out

        return x.view(B, -1, C).contiguous()


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, drop_path=0., d_state=16, mlp_ratio=2.,
                 norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            DFAB(hidden_dim=dim,
                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                 norm_layer=nn.LayerNorm, attn_drop_rate=0, d_state=d_state, expand=mlp_ratio)
            for i in range(depth)
        ])
        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample else None

    def forward(self, x, x_size):
        for blk in self.blocks:
            x = checkpoint.checkpoint(blk, x, x_size) if self.use_checkpoint else blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x
# ==========================================
# 4. DFAM (Direction–Frequency Adaptive Mamba)
# ==========================================
class DFAM(nn.Module):
    def __init__(self, img_size=64, patch_size=1, in_chans=3, embed_dim=96, depths=(6, 6, 6, 6, 6, 6),
                 drop_rate=0., d_state=16, mlp_ratio=2., drop_path_rate=0.1, norm_layer=nn.LayerNorm,
                 patch_norm=True, use_checkpoint=False, upscale=4, img_range=1.,
                 upsampler='pixelshuffle', resi_connection='1conv', **kwargs):
        super().__init__()
        num_in_ch, num_out_ch, num_feat = in_chans, in_chans, 64
        self.img_range, self.upscale, self.upsampler = img_range, upscale, upsampler

        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)
        self.num_layers, self.embed_dim = len(depths), embed_dim
        self.patch_norm, self.num_features = patch_norm, embed_dim

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
                                      embed_dim=embed_dim, norm_layer=norm_layer if patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
                                          embed_dim=embed_dim, norm_layer=norm_layer if patch_norm else None)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = ResidualGroup(
                dim=embed_dim, input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer], d_state=d_state, mlp_ratio=mlp_ratio,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint,
                img_size=img_size, patch_size=patch_size, resi_connection=resi_connection)
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(0.2, True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(0.2, True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        if self.upsampler == 'pixelshuffle':
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)
        else:
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.pos_drop(self.patch_embed(x))
        for layer in self.layers:
            x = layer(x, x_size)
        x = self.norm(x)
        return self.patch_unembed(x, x_size)

    def forward(self, x):
        lr_input = x
        x = self.conv_first(x)
        x = self.conv_after_body(self.forward_features(x)) + x

        if self.upsampler == 'pixelshuffle':
            x = self.conv_last(self.upsample(self.conv_before_upsample(x)))
            base = F.interpolate(lr_input, scale_factor=self.upscale, mode='bicubic', align_corners=False)
            x = base + x
        elif self.upsampler == 'pixelshuffledirect':
            x = self.upsample(x)
            base = F.interpolate(lr_input, scale_factor=self.upscale, mode='bicubic', align_corners=False)
            x = base + x
        else:
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            x = x + self.conv_last(res)
        return x


class ResidualGroup(nn.Module):
    def __init__(self, dim, input_resolution, depth, d_state=16, mlp_ratio=4., drop_path=0.,
                 norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False, img_size=None,
                 patch_size=None, resi_connection='1conv'):
        super().__init__()
        self.dim, self.input_resolution = dim, input_resolution
        self.residual_group = BasicLayer(dim=dim, input_resolution=input_resolution, depth=depth,
                                         d_state=d_state, mlp_ratio=mlp_ratio, drop_path=drop_path,
                                         norm_layer=norm_layer, downsample=downsample, use_checkpoint=use_checkpoint)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(0.2, True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(0.2, True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
                                      norm_layer=None)
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
                                          norm_layer=None)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size, patch_size = to_2tuple(img_size), to_2tuple(patch_size)
        self.img_size, self.patch_size = img_size, patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.embed_dim = embed_dim
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x) if self.norm is not None else x


class PatchUnEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        return x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])


class UpsampleOneStep(nn.Sequential):
    def __init__(self, scale, num_feat, num_out_ch):
        super().__init__(
            nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1),
            nn.PixelShuffle(scale)
        )


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported.')
        super().__init__(*m)


if __name__ == '__main__':
    import os

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    size = 64
    input = torch.rand(1, 3, size, size).cuda()

    print(f"\n--- Testing DFAM (Ours) ---")
    model = DFAM().cuda()
    out = model(input)

    flops, params = profile(model, inputs=(input,))
    print('flops: %.4f G, params: %.4f M' % (flops / 1e9, params / 1000000.0))
    print('Output shape:', out.size())
