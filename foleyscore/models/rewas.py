"""ReWaS-style energy regressor (baseline).

ReWaS (Jeong et al., AAAI'25) predicts a frame-level energy curve from frozen
Synchformer tokens with two Transformer blocks and an MLP, trained with L2. Here the
same design predicts our target (µ-law RMS at 125 fps) so it is scored with exactly
the same protocol: token states are placed at their times, interpolated to the RMS
frame times, and an MLP gives one value per RMS frame.

For the class-based metrics the value is turned into logits peaked at the nearest
µ-law bin (argmax = nearest bin, expectation ~= the regressed value).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .. import rms as R
from ..streams import STREAM_TIMES, interp_batch, interp_matrix, native_stream_times
from .envformer import Block, rope_cache


class ReWaSLike(nn.Module):
    def __init__(self, streams: dict[str, int], d: int = 384, n_layers: int = 2, heads: int = 6,
                 dropout: float = 0.1, sigma: float = 0.01, duration: float = R.DURATION):
        super().__init__()
        self.names = sorted(streams)
        assert len(self.names) == 1, "ReWaS-style baseline uses a single stream (sync)"
        n = self.names[0]
        self.proj = nn.Sequential(nn.LayerNorm(streams[n]), nn.Linear(streams[n], d))
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.heads, self.sigma = heads, sigma
        t_rms = R.rms_frame_times(R.N_RMS)
        self.register_buffer("t_rms", torch.tensor(t_rms, dtype=torch.float32), persistent=False)
        self.register_buffer("M", torch.tensor(interp_matrix(STREAM_TIMES[n](duration), t_rms)), persistent=False)
        self.register_buffer("bins_mu", R.bin_values_mu(R.NUM_BINS).float(), persistent=False)

    def forward(self, feats: dict) -> dict:
        n = self.names[0]
        x = self.proj(feats[n].float())
        cos, sin = rope_cache(x.shape[1], x.shape[2] // self.heads, x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.norm(x)
        if feats.get("vid_t") is None:
            x = torch.einsum("ns,bsd->bnd", self.M, x)
        else:
            x = interp_batch(x, native_stream_times(n, feats["vid_t"], feats.get("sync_t")), self.t_rms)
        reg = torch.sigmoid(self.mlp(x).squeeze(-1).float())                    # (B, 1250) µ-law RMS
        logits = -((self.bins_mu[None, :, None] - reg[:, None, :]) ** 2) / (2 * self.sigma ** 2)
        return {"reg_mu": reg, "logits": logits}
