"""Target-channel reconstruction networks adapted from the Gateformer design.

The original project defines the independent-token and cross-variate models in
GateformerBNoInteraction and GateformerB. This implementation shares their
common stages and preserves module names for loading model state dictionaries.
"""

from dataclasses import dataclass
from numbers import Integral

import torch
from torch import nn

from .layers import PatchEmbedding, SequenceCompressor, WindowEmbedding

__all__ = ["make_model", "VARIANTS"]

VARIANTS = (
    "full_retrain", "full_attention", "no_temporal_attention",
    "no_compression", "no_temporal", "no_global", "fixed_gate1", "fixed_gate2",
    "linear_refiner", "linear_refiner_fixed_gate2", "h_only",
    "tail_inclusive", "adaptive_pool", "univariate_linear", "univariate_mlp",
)
_ATTENTION = {"full_attention", "no_temporal_attention"}
_NO_TEMPORAL = {"no_temporal", "no_temporal_attention"}
_FIXED_SECOND = {"fixed_gate2", "linear_refiner_fixed_gate2"}
_POOL_CONTROLS = {"tail_inclusive", "adaptive_pool"}


@dataclass(frozen=True)
class ModelConfig:
    enc_in: int
    seq_len: int = 100
    d_model: int = 128
    n_heads: int = 4
    e_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    patch_len: int = 8
    stride: int = 8
    use_seq_compression: bool = True
    compression_stride: int = 2
    c_out: int = 1

    def __post_init__(self):
        for name in ("enc_in", "seq_len", "d_model", "n_heads", "e_layers",
                     "d_ff", "patch_len", "stride", "compression_stride"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % 2 or self.d_model % self.n_heads:
            raise ValueError("d_model must be even and divisible by n_heads")
        if self.c_out != 1:
            raise ValueError("Only target column 0 is reconstructed")


def _normalise(x, length):
    if x.ndim != 3 or x.size(1) != length or x.size(2) < 1:
        raise ValueError(f"Expected [batch, {length}, variables]")
    mean = x.mean(1, keepdim=True).detach()
    centred = x - mean
    scale = torch.sqrt(centred.var(1, keepdim=True, unbiased=False) + 1e-5) + 1e-5
    return centred / scale, scale[:, :, :1], mean[:, :, :1]


def _encoder(cfg):
    layer = nn.TransformerEncoderLayer(
        d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
        dropout=cfg.dropout, batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(layer, cfg.e_layers, enable_nested_tensor=False)


class GatedReconstructor(nn.Module):
    """Gate 1 combines paths. Gate 2 combines the fused and refined tokens."""

    def __init__(self, cfg, variant):
        super().__init__()
        self.configs = cfg
        self.variant = variant
        self.seq_len = cfg.seq_len
        self.d_model = width = cfg.d_model
        self.patch_num = (cfg.seq_len - cfg.patch_len) // cfg.stride + 2
        self.use_seq_compression = cfg.use_seq_compression
        factor = cfg.compression_stride if cfg.use_seq_compression else 1
        self.nominal_patches = self.patch_num // factor
        if self.nominal_patches < 1 or self.patch_num > 5000:
            raise ValueError("Patch count out of range for this window and pooling stride")
        if variant in _POOL_CONTROLS and (self.patch_num, factor) != (13, 2):
            raise ValueError("Pooling controls require 13 patches and compression stride 2")

        self.patch_embedding = PatchEmbedding(cfg)
        self.global_embedding = WindowEmbedding(cfg.seq_len, width)
        if cfg.use_seq_compression:
            self.seq_compressor = SequenceCompressor(width, factor, variant)

        # The two reference networks initialise the temporal head in different
        # orders. Keep these orders when constructing the ablations.
        if variant in _ATTENTION:
            self.enc_temporal = _encoder(cfg)
            self.enc_variate = _encoder(cfg)
        self.temporal_head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(width * self.nominal_patches, width),
            nn.Dropout(cfg.dropout),
        )
        if variant not in _ATTENTION:
            self.enc_temporal = _encoder(cfg)

        self.gate_w1 = nn.Linear(width, width)
        self.gate_w2 = nn.Linear(width, width)
        self.gate_sigmoid = nn.Sigmoid()
        if variant not in _ATTENTION:
            self.token_mlp = nn.Sequential(
                nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(2 * width, width),
            )
        self.gate_w3 = nn.Linear(width, width)
        self.gate_w4 = nn.Linear(width, width)
        self.reconstruction_proj = nn.Linear(width, cfg.seq_len)
        self._apply_ablation()

    def _apply_ablation(self):
        # Remove unused modules after initialisation so shared weights match.
        variant = self.variant
        if variant in _NO_TEMPORAL:
            del self.patch_embedding, self.enc_temporal, self.temporal_head
            if self.use_seq_compression:
                del self.seq_compressor
        if variant == "no_global":
            del self.global_embedding
        if variant in _NO_TEMPORAL or variant in ("no_global", "fixed_gate1"):
            del self.gate_w1, self.gate_w2
        if variant.startswith("linear_refiner"):
            self.token_mlp = nn.Linear(self.d_model, self.d_model)
        if variant in _FIXED_SECOND or variant == "h_only":
            del self.gate_w3, self.gate_w4
        if variant == "h_only":
            del self.token_mlp

    def _temporal_branch(self, x):
        batch, _, variables = x.shape
        patches = self.patch_embedding(x)
        if self.use_seq_compression:
            patches = self.seq_compressor(patches)
        encoded = self.enc_temporal(patches)
        tokens = encoded.reshape(batch, variables, self.nominal_patches, self.d_model)
        return self.temporal_head(tokens.transpose(2, 3))

    def forward(self, x):
        norm, scale, mean = _normalise(x, self.seq_len)
        variant = self.variant
        whole = None if variant == "no_global" else self.global_embedding(norm)
        temporal = None if variant in _NO_TEMPORAL else self._temporal_branch(norm)
        gate1 = None
        if temporal is None:
            fused = whole
        elif whole is None:
            fused = temporal
        else:
            if variant == "fixed_gate1":
                gate1 = torch.full_like(whole, 0.5)
            else:
                gate1 = self.gate_sigmoid(self.gate_w1(whole) + self.gate_w2(temporal))
            fused = gate1 * whole + (1 - gate1) * temporal

        refined = gate2 = None
        if variant == "h_only":
            output = fused
        else:
            refined = self.enc_variate(fused) if variant in _ATTENTION else self.token_mlp(fused)
            if variant in _FIXED_SECOND:
                gate2 = torch.full_like(fused, 0.5)
            else:
                gate2 = self.gate_sigmoid(self.gate_w3(fused) + self.gate_w4(refined))
            output = gate2 * fused + (1 - gate2) * refined

        recon = self.reconstruction_proj(output[:, 0, :]).unsqueeze(-1) * scale + mean
        return {
            "recon": recon, "enc_out": output, "global_emb": whole,
            "temporal_emb": temporal, "gate1": gate1, "gate2": gate2,
            "variate_out" if variant in _ATTENTION else "token_local": refined,
        }


class Ablation(nn.Module):
    """Preserve the core.* namespace of the original ablation checkpoints."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.variant = core.variant

    def forward(self, x):
        return self.core(x)


class UniAE(nn.Module):
    """Target-only autoencoder with the same window scaling and a width-16 code."""

    def __init__(self, length, nonlinear):
        super().__init__()
        self.seq_len = length
        if nonlinear:
            self.net = nn.Sequential(
                nn.Linear(length, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(),
                nn.Linear(16, 32), nn.GELU(), nn.Linear(32, length),
            )
        else:
            self.net = nn.Sequential(nn.Linear(length, 16), nn.Linear(16, length))

    def forward(self, x):
        norm, scale, mean = _normalise(x[:, :, :1], self.seq_len)
        recon = self.net(norm[:, :, 0]).unsqueeze(-1) * scale + mean
        return {"recon": recon, "gate1": None, "gate2": None}


def make_model(variant, dims, device="cpu", overrides=None):
    """Build a fresh network. Input [B, L, D], output['recon'] [B, L, 1]."""
    if variant == "full":
        variant = "full_retrain"
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}")
    settings = dict(overrides or {})
    if variant == "no_compression":
        settings["use_seq_compression"] = False
    cfg = ModelConfig(enc_in=dims, **settings)
    if variant.startswith("univariate_"):
        model = UniAE(cfg.seq_len, nonlinear=variant == "univariate_mlp")
    else:
        model = GatedReconstructor(cfg, variant)
        if variant not in _POOL_CONTROLS and variant not in ("full_retrain", "full_attention"):
            model = Ablation(model)
    return model.float().to(device)
