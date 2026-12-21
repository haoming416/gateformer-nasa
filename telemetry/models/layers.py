"""Window and patch embeddings for the Gateformer reconstruction adapter."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class WindowEmbedding(nn.Module):
    """Project each variable's complete time series with shared weights."""

    def __init__(self, length, width):
        super().__init__()
        self.value_embedding = nn.Linear(length, width)
        # The original global path uses a fixed dropout, independent of the encoder.
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        values = self.value_embedding(x.transpose(1, 2))
        return self.dropout(F.relu(values))


class SinusoidalPositions(nn.Module):
    def __init__(self, width, capacity=5000):
        super().__init__()
        times = torch.arange(capacity).float().unsqueeze(1)
        rates = torch.arange(0, width, 2).float() * (-math.log(10000.0) / width)
        angles = times * rates.exp()
        table = torch.empty(1, capacity, width)
        table[0, :, 0::2] = angles.sin()
        table[0, :, 1::2] = angles.cos()
        self.register_buffer("pe", table)

    def forward(self, tokens):
        return self.pe[:, :tokens.size(1)]


class PatchEmbedding(nn.Module):
    """Append one stride of replicated samples and unfold per variable."""

    def __init__(self, cfg):
        super().__init__()
        self.stride = cfg.stride
        self.patch_len = cfg.patch_len
        self.value_embedding = nn.Linear(cfg.patch_len, cfg.d_model, bias=False)
        self.position_embedding = SinusoidalPositions(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        padded = F.pad(x.transpose(1, 2), (0, self.stride), mode="replicate")
        patches = padded.unfold(-1, self.patch_len, self.stride)
        tokens = self.value_embedding(patches.flatten(0, 1))
        return self.dropout(tokens + self.position_embedding(tokens))


class SequenceCompressor(nn.Module):
    """Pool adjacent tokens, optionally including the final unpaired patch."""

    def __init__(self, width, stride, variant):
        super().__init__()
        self.stride = stride
        self.variant = variant
        self.projection = nn.Linear(width, width)

    def forward(self, x):
        if self.variant == "tail_inclusive":
            # Five pairs followed by one triple. Every token belongs to one group.
            pairs = x[:, :10].reshape(x.size(0), 5, 2, x.size(-1)).mean(2)
            pooled = torch.cat((pairs, x[:, 10:].mean(1, keepdim=True)), dim=1)
        elif self.variant == "adaptive_pool":
            pooled = F.adaptive_avg_pool1d(x.transpose(1, 2), 6).transpose(1, 2)
        else:
            pooled = F.avg_pool1d(x.transpose(1, 2), self.stride).transpose(1, 2)
        return self.projection(pooled)
