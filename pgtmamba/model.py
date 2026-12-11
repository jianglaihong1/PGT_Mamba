"""PGT-Mamba for single-channel EEG sleep staging.

Twelve spindle-band and slow-wave descriptors condition the Mamba step size
within epochs and across the input sequence. The classifier stages its last epoch.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    selective_scan_fn = None
try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None


class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        scale = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * scale)
        pe[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class RawMultiScaleStem(nn.Module):
    def __init__(self, dim, stride, kernels, dropout):
        super().__init__()
        kernels = [max(3, int(k) | 1) for k in kernels]
        channels = max(8, dim // len(kernels))
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(1, channels, k, stride=stride, padding=k // 2),
                          nn.GELU(), nn.Conv1d(channels, channels, 1))
            for k in kernels
        ])
        self.fuse = nn.Sequential(nn.Linear(channels * len(kernels), dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, num_tokens):
        features = []
        for branch in self.branches:
            y = branch(x)
            if y.size(-1) != num_tokens:
                y = F.adaptive_avg_pool1d(y, num_tokens)
            features.append(y.transpose(1, 2))
        return self.norm(self.fuse(torch.cat(features, dim=-1)))


class TokenMultiScaleEncoder(nn.Module):
    def __init__(self, dim, kernels, dropout):
        super().__init__()
        kernels = [max(1, int(k) | 1) for k in kernels]
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim),
                          nn.GELU(), nn.Conv1d(dim, dim, 1)) for k in kernels
        ])
        self.gate = nn.Parameter(torch.zeros(len(kernels)))
        self.fuse = nn.Sequential(nn.Linear(dim * len(kernels), dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, z):
        branches = [branch(z.transpose(1, 2)).transpose(1, 2) for branch in self.branches]
        weights = torch.softmax(self.gate, dim=0)
        features = [weights[i] * branch for i, branch in enumerate(branches)]
        return self.norm(self.fuse(torch.cat(features, dim=-1)) + z)


def bandpass(x, lo, hi, sample_rate):
    spectrum = torch.fft.rfft(x.float(), dim=-1)
    frequencies = torch.fft.rfftfreq(x.size(-1), d=1.0 / sample_rate).to(
        device=x.device, dtype=spectrum.real.dtype)
    mask = (frequencies >= lo) & (frequencies < hi)
    return torch.fft.irfft(spectrum * mask.to(spectrum.dtype), n=x.size(-1), dim=-1)


def centered_windows(x, tokens, stride, patch_size, window):
    centers = torch.arange(tokens, device=x.device, dtype=torch.long) * stride + patch_size // 2
    padded = F.pad(x, (window // 2, window // 2), mode="reflect")
    indices = (centers[:, None] + torch.arange(window, device=x.device)[None, :]).clamp(
        0, padded.size(-1) - 1)
    return padded[:, indices]


class EventPrior(nn.Module):
    """Twelve heuristic spindle/slow-wave features, standardized across tokens.

    These are not calibrated event probabilities. The historical negative
    half-sine K template is retained exactly; it is not a biphasic detector.
    """
    def __init__(self, sample_rate, patch_size, stride, spindle_seconds, k_seconds):
        super().__init__()
        self.sample_rate, self.patch_size, self.stride = sample_rate, patch_size, stride
        self.spindle_window = max(16, int(round(spindle_seconds * sample_rate)))
        self.k_window = max(16, int(round(k_seconds * sample_rate)))
        self.eps = 1e-6
        self.spindle_bias = nn.Parameter(torch.tensor(0.0))
        self.k_bias = nn.Parameter(torch.tensor(0.0))
        self.env_smooth = nn.Conv1d(2, 2, 9, padding=4, groups=2, bias=False)
        nn.init.constant_(self.env_smooth.weight, 1.0 / 9.0)
        template = -torch.sin(torch.linspace(0, math.pi, self.k_window))
        self.register_buffer("k_template", template / (template.norm() + self.eps), persistent=False)

    def windows(self, x, tokens, width):
        return centered_windows(x, tokens, self.stride, self.patch_size, width)

    def forward(self, x, tokens):
        x = x.squeeze(1)
        sigma = bandpass(x, 11.0, 16.0, self.sample_rate)
        slow = bandpass(x, 0.5, 2.0, self.sample_rate)
        broad = bandpass(x, 0.5, 30.0, self.sample_rate)
        envelope = self.env_smooth(torch.stack([sigma.abs(), slow.abs()], dim=1))
        spindle = self.windows(sigma, tokens, self.spindle_window)
        env = self.windows(envelope[:, 0], tokens, self.spindle_window)
        broad_s = self.windows(broad, tokens, self.spindle_window)
        power_s = spindle.square().mean(-1)
        ratio_s = power_s / broad_s.square().mean(-1).clamp_min(self.eps)
        mean_s, max_s = env.mean(-1), env.amax(-1)
        burst_s = (max_s - mean_s) / env.std(-1).clamp_min(self.eps)
        presence_s = torch.sigmoid(torch.log1p(ratio_s) + 0.5 * burst_s + self.spindle_bias)

        slow_w = self.windows(slow, tokens, self.k_window)
        broad_k = self.windows(broad, tokens, self.k_window)
        power_k = slow_w.square().mean(-1)
        ratio_k = power_k / broad_k.square().mean(-1).clamp_min(self.eps)
        peak_to_peak = slow_w.amax(-1) - slow_w.amin(-1)
        negative_depth = (-slow_w.amin(-1)).clamp_min(0.0)
        flat = slow_w.reshape(-1, self.k_window)
        normalized = flat / (flat.norm(dim=-1, keepdim=True) + self.eps)
        correlation = (normalized * self.k_template).sum(-1).view(x.size(0), tokens)
        presence_k = torch.sigmoid(torch.log1p(peak_to_peak) + correlation + self.k_bias)
        features = torch.stack([
            torch.log1p(power_s), torch.log1p(mean_s), torch.log1p(max_s),
            torch.log1p(ratio_s), burst_s, presence_s, torch.log1p(power_k),
            torch.log1p(peak_to_peak), correlation, torch.log1p(ratio_k),
            torch.log1p(negative_depth), presence_k,
        ], dim=-1)
        features = (features - features.mean(1, keepdim=True)) / features.std(
            1, keepdim=True).clamp_min(self.eps)
        return features.to(dtype=x.dtype)


class PriorEncoder(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.band_mlp = nn.Sequential(nn.Linear(12, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.ctx_proj = nn.Linear(dim, dim)
        self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.SiLU(), nn.Dropout(dropout),
                                  nn.Linear(dim, dim), nn.LayerNorm(dim))
        nn.init.zeros_(self.ctx_proj.weight)
        nn.init.zeros_(self.ctx_proj.bias)

    def forward(self, events, context):
        return self.fuse(torch.cat([self.band_mlp(events), self.ctx_proj(context)], dim=-1))


class DeltaGenerator(nn.Module):
    """Content and physiology jointly parameterize the selective-scan step."""
    def __init__(self, dim, inner):
        super().__init__()
        hidden = max(inner, dim)
        self.content_mlp = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, inner))
        self.phys_mlp = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, inner))
        self.phys_scale = nn.Parameter(torch.tensor(1.0))
        dt = torch.exp(torch.rand(inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        for layer, std in [(self.content_mlp[0], .02), (self.content_mlp[-1], .02),
                           (self.phys_mlp[0], .02), (self.phys_mlp[-1], .05)]:
            nn.init.trunc_normal_(layer.weight, std=std)
            nn.init.zeros_(layer.bias)

    def forward(self, content, prior):
        delta = self.content_mlp(content) + self.phys_scale * self.phys_mlp(prior) + self.dt_bias
        return delta.transpose(1, 2).contiguous()


class GuidedMamba(nn.Module):
    # Selective-scan layout adapted from state-spaces/mamba (Apache-2.0).
    # Copyright (c) 2023, Tri Dao, Albert Gu. Modified: physiology-guided delta,
    # no inference cache or alternate fast path. See licenses/Mamba-LICENSE.
    def __init__(self, dim, state, convolution, expand):
        super().__init__()
        inner = int(expand * dim)
        self.state = state
        self.in_proj = nn.Linear(dim, inner * 2, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, convolution, groups=inner, padding=convolution - 1)
        self.x_proj = nn.Linear(inner, state * 2, bias=False)
        self.delta_gen = DeltaGenerator(dim, inner)
        a = torch.arange(1, state + 1, dtype=torch.float32).unsqueeze(0).expand(inner, -1).contiguous()
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, h, prior):
        if selective_scan_fn is None or not h.is_cuda:
            raise RuntimeError("PGTMamba training/inference requires CUDA and mamba-ssm.")
        length = h.size(1)
        xz = rearrange(self.in_proj.weight @ rearrange(h, "b l d -> d (b l)"),
                       "d (b l) -> b d l", l=length)
        x, z = xz.chunk(2, dim=1)
        if causal_conv1d_fn is not None:
            x = causal_conv1d_fn(x=x, weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                                bias=self.conv1d.bias, activation="silu")
        else:
            x = F.silu(self.conv1d(x)[..., :length])
        packed = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        b, c = torch.split(packed, [self.state, self.state], dim=-1)
        b = rearrange(b, "(b l) n -> b n l", l=length).contiguous()
        c = rearrange(c, "(b l) n -> b n l", l=length).contiguous()
        y = selective_scan_fn(x, self.delta_gen(h, prior), -torch.exp(self.A_log.float()),
                              b, c, self.D.float(), z=z, delta_bias=None,
                              delta_softplus=True, return_last_state=False)
        return self.out_proj(rearrange(y, "b d l -> b l d"))


class BiMambaBlock(nn.Module):
    def __init__(self, dim, state, convolution, expand):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fwd = GuidedMamba(dim, state, convolution, expand)
        self.bwd = GuidedMamba(dim, state, convolution, expand)
        self.merge_norm = nn.LayerNorm(dim)

    def forward(self, x, prior):
        h = self.norm(x)
        forward = self.fwd(h, prior)
        backward = self.bwd(h.flip([1]), prior.flip([1])).flip([1])
        return x + self.merge_norm(0.5 * (forward + backward))


def _preserve_initialization_rng(dim):
    # F allocated an unused residual projection/gate before its Mamba blocks.
    # Consume exactly those initialization draws without retaining dead parameters.
    projection = nn.Linear(dim, dim)
    nn.Linear(dim, 1)
    nn.init.trunc_normal_(projection.weight, std=.02)


class EpochSequenceEncoder(nn.Module):
    def __init__(self, config, attention_layers):
        super().__init__()
        dim, dropout = config["dim"], config["dropout"]
        self.dim = dim
        self.patch_embed = nn.Conv1d(1, dim, config["patch_size"], stride=config["patch_stride"])
        self.post_patch_norm = nn.LayerNorm(dim)
        self.pos = PositionalEncoding(dim, 2048)
        self.raw_ms = RawMultiScaleStem(dim, config["patch_stride"], config["raw_kernels"], dropout)
        self.ms_encoder = TokenMultiScaleEncoder(dim, config["token_kernels"], dropout)
        self.ms_fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.phys_prior = EventPrior(config["sample_rate"], config["patch_size"], config["patch_stride"],
                                    config["spindle_seconds"], config["k_seconds"])
        self.prior_encoder = PriorEncoder(dim, dropout)
        _preserve_initialization_rng(dim)
        block_args = (dim, config["state"], config["convolution"], config["expand"])
        self.trunk = nn.ModuleList([BiMambaBlock(*block_args) for _ in range(config["epoch_layers"])])
        self.pool_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 5)
        self.seq_trunk = nn.ModuleList([BiMambaBlock(*block_args) for _ in range(config["sequence_layers"])])
        self.seq_attn = None
        self.seq_pos = None
        if attention_layers:
            layer = nn.TransformerEncoderLayer(dim, config["attention_heads"], dim_feedforward=dim * 4,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            self.seq_attn = nn.TransformerEncoder(layer, num_layers=attention_layers)
            self.seq_pos = PositionalEncoding(dim, 128)
        nn.init.kaiming_normal_(self.patch_embed.weight, nonlinearity="relu")
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.trunc_normal_(self.head.weight, std=.02)
        nn.init.zeros_(self.head.bias)

    def encode_epochs(self, x):
        z = self.pos(self.post_patch_norm(self.patch_embed(x).transpose(1, 2)))
        events = self.phys_prior(x, z.size(1))
        token, raw = self.ms_encoder(z), self.raw_ms(x, z.size(1))
        h = self.ms_fuse(torch.cat([token, raw], dim=-1)) + z
        prior = self.prior_encoder(events, h)
        for block in self.trunk:
            h = block(h, prior)
        return self.pool_norm(h.mean(dim=1)), prior.mean(dim=1)

    def forward(self, x):
        batch, epochs, samples = x.shape
        features, prior = self.encode_epochs(x.reshape(batch * epochs, 1, samples))
        h, p = features.view(batch, epochs, self.dim), prior.view(batch, epochs, self.dim)
        for block in self.seq_trunk:
            h = block(h, p)
        if self.seq_attn is not None:
            h = self.seq_attn(self.seq_pos(h))
        return h


class PGTMamba(nn.Module):
    """Input [B,K,3000] or [B,1,K*3000]; last-epoch logits or SupCon vectors."""
    def __init__(self, config, pretrain=False):
        super().__init__()
        self.pretrain = pretrain
        self.epochs = config["sequence_epochs"]
        attention = 0 if pretrain else config["attention_layers"]
        self.backbone = EpochSequenceEncoder(config, attention)
        if pretrain:
            dim, projected = config["dim"], config["projection_dim"]
            self.proj = nn.Sequential(nn.Linear(dim, max(dim, projected)), nn.ReLU(inplace=True),
                                      nn.Linear(max(dim, projected), projected))

    def forward(self, x):
        if x.ndim not in (2, 3) or x[0].numel() != self.epochs * 3000:
            raise ValueError(f"Expected {self.epochs} single-channel epochs of 3000 samples.")
        h = self.backbone(x.reshape(x.size(0), self.epochs, 3000))
        if self.pretrain:
            return F.normalize(self.proj(h[:, -1]), dim=-1)
        # Keep the historical head's B*K matrix multiplication before target selection.
        return self.backbone.head(h)[:, -1]

    def finetune_mode(self, last_layers=2):
        self.train()
        self.backbone.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        modules = [self.backbone.head, self.backbone.seq_trunk, self.backbone.seq_attn,
                   self.backbone.seq_pos]
        modules += [self.backbone.pool_norm, *self.backbone.trunk[-last_layers:]] if last_layers else []
        for module in modules:
            if module is not None:
                module.train()
                for p in module.parameters():
                    p.requires_grad_(True)


def canonical_state(state):
    """Import old DataParallel checkpoints; reject conflicting duplicate aliases."""
    canonical = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        key = key.replace("backbone.band_prior.", "backbone.phys_prior.")
        key = key.replace("backbone.prior_proj.", "backbone.prior_encoder.band_mlp.")
        key = key.replace("backbone.prior_encoder.net.", "backbone.prior_encoder.band_mlp.")
        key = key.replace(".mamba.", ".fwd.").replace(".delta_gen.mlp.", ".delta_gen.phys_mlp.")
        if key.startswith(("backbone.prior_to_feat.", "backbone.prior_gate.")) or key in (
            "backbone.phys_prior.swa_bias", "backbone.phys_prior.theta_bias"):
            continue
        if key in canonical and not torch.equal(canonical[key], value):
            raise ValueError(f"Conflicting historical checkpoint aliases: {key}")
        canonical[key] = value
    return canonical
