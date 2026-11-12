"""Turn per-frame class logits (B, C, T) into an RMS curve.

argmax       : Video-Foley's choice (used for the official metrics)
expectation  : probability-weighted µ-law value -> smooth continuous curve
viterbi      : most likely class path with a penalty on large jumps between
               neighbouring frames (removes per-frame jitter; no training)
"""
from __future__ import annotations

import torch

from . import rms as R


def argmax(logits: torch.Tensor) -> torch.Tensor:
    return logits.argmax(dim=1)


def expectation_mu(logits: torch.Tensor) -> torch.Tensor:
    """(B, C, T) -> (B, T) expected µ-law value."""
    p = torch.softmax(logits.float(), dim=1)
    v = R.bin_values_mu(logits.shape[1]).to(logits.device)
    return (p * v[None, :, None]).sum(1)


def expectation_cls(logits: torch.Tensor) -> torch.Tensor:
    """Expected value mapped back to the nearest class (for metric comparison)."""
    mu_val = expectation_mu(logits)
    lin = R.inverse_mu_law(mu_val.cpu())
    return R.discretize(lin).to(logits.device)


@torch.no_grad()
def viterbi(logits: torch.Tensor, jump_penalty: float = 0.3, silence_bonus: float = 0.0) -> torch.Tensor:
    """Max-sum decoding over C states per frame.

    score(path) = sum_t log p_t(c_t) - jump_penalty * sum_t |c_t - c_{t-1}| / 8
    (a jump of 8 bins ≈ 6 dB costs `jump_penalty`). Vectorised over the batch.
    """
    B, C, T = logits.shape
    logp = torch.log_softmax(logits.float(), dim=1)               # (B, C, T)
    if silence_bonus:
        logp[:, 0] += silence_bonus
    idx = torch.arange(C, device=logits.device, dtype=torch.float32)
    trans = -jump_penalty * torch.abs(idx[:, None] - idx[None, :]) / 8.0   # (C_prev, C_cur)
    score = logp[:, :, 0]                                          # (B, C)
    back = torch.zeros(B, C, T, dtype=torch.long, device=logits.device)
    for t in range(1, T):
        cand = score[:, :, None] + trans[None]                     # (B, C_prev, C_cur)
        best, arg = cand.max(dim=1)                                # (B, C_cur)
        score = best + logp[:, :, t]
        back[:, :, t] = arg
    path = torch.zeros(B, T, dtype=torch.long, device=logits.device)
    path[:, -1] = score.argmax(dim=1)
    for t in range(T - 1, 0, -1):
        path[:, t - 1] = back[torch.arange(B), path[:, t], t]
    return path


def decode(logits: torch.Tensor, method: str = "argmax", **kw) -> torch.Tensor:
    if method == "argmax":
        return argmax(logits)
    if method == "expectation":
        return expectation_cls(logits)
    if method == "viterbi":
        return viterbi(logits, **kw)
    raise ValueError(method)
