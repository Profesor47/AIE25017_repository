"""Losses.

CEGaussianSmoothed reproduces Video-Foley's CE_GLS exactly
(external/video-foley/criterion.py, CrossEntropyLossWithGaussianSmoothedLabels
with set_decayed_values_except_0), including its details:
  * decay value for distance d is exp(-2**d / (2 * 2**sigma)), sigma=1
  * the true class gets 1.0, neighbours within W get the decay values
  * class 0 (silence) targets are NOT smoothed, and neighbours never spill into class 0
  * the smoothed target is not renormalised
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CEGaussianSmoothed(nn.Module):
    def __init__(self, num_classes: int = 64, blur_range: int = 2, sigma: float = 1.0):
        super().__init__()
        self.C = num_classes
        self.W = blur_range
        decays = [math.exp(-math.pow(2, d) / (2 * math.pow(2, sigma))) for d in range(blur_range + 1)]
        self.register_buffer("decays", torch.tensor(decays), persistent=False)

    @torch.no_grad()
    def smoothed_targets(self, target: torch.Tensor) -> torch.Tensor:
        """target (B, T) long -> (B, T, C) float."""
        B, T = target.shape
        out = torch.zeros(B, T, self.C, device=target.device)
        for d in range(self.W, -1, -1):
            for direction in (1, -1):
                idx = torch.clamp(target + direction * d, min=1, max=self.C - 1)
                out.scatter_(2, idx.unsqueeze(2), float(self.decays[d]))
        out.masked_fill_((target == 0).unsqueeze(2), 0.0)
        out.scatter_(2, target.unsqueeze(2), 1.0)
        return out

    def forward(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """logits (B, C, T), target (B, T). Optional mask (B, T) of frames to use."""
        logp = F.log_softmax(logits.transpose(1, 2).float(), dim=-1)
        tgt = self.smoothed_targets(target)
        loss = -(logp * tgt).sum(-1)                     # (B, T)
        if mask is None:
            return loss.mean()
        mask = mask.float()
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def focal_bce(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.75) -> torch.Tensor:
    """Binary focal loss with soft targets (events are rare)."""
    logits = logits.float()
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return (a_t * (1 - p_t) ** gamma * ce).mean()


def event_loss(out: dict, batch: dict, w_reg: float = 1.0) -> dict:
    """Event-head losses. out: logits (B,T), offset (B,T) in (0,1), amp_mu (B,T),
    log_tau (B,T). Regression terms only on frames that contain an onset."""
    det = focal_bce(out["ev_logit"], batch["ev_soft"])
    pos = batch["ev_y"].float()
    n = pos.sum().clamp_min(1.0)
    off_term = 0.0 if out.get("fixed_offset") else (torch.abs(out["ev_off"] - batch["ev_off"]) * pos).sum()
    reg = (
        off_term
        + (torch.abs(out["ev_amp"] - batch["ev_amp"]) * pos).sum()
        + 0.5 * (torch.abs(out["ev_logtau"] - batch["ev_logtau"]) * pos).sum()
    ) / n
    return {"ev_det": det, "ev_reg": w_reg * reg}


@torch.no_grad()
def vote_targets(ev_y: torch.Tensor, ev_off: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For every frame j: signed distance r* = u - j (frames) from the frame's start to the
    nearest onset u = i + offset_i, and whether that onset lies within K frames.
    Built from the stored event targets, so old feature files need no re-extraction."""
    B, T = ev_y.shape
    idx = torch.arange(T, device=ev_y.device, dtype=torch.float32)
    u = idx[None] + ev_off.float()                                  # onset position if frame is positive
    d = u[:, None, :] - idx[None, :, None]                          # (B, j, i) = u_i - j
    d = d.masked_fill(~(ev_y > 0.5)[:, None, :], float("inf"))
    near = d.abs().argmin(-1, keepdim=True)
    r = d.gather(-1, near).squeeze(-1)                              # (B, T)
    valid = torch.isfinite(r) & (r >= -K) & (r < K + 1)
    return torch.where(valid, r, torch.zeros_like(r)), valid.float()


def vote_loss(out: dict, batch: dict, K: int, beta: float = 1.0) -> dict:
    """Votes from every frame near an onset:
    BCE on 'an onset is within K frames', Laplace NLL on the signed distance
    (|r - r*| / b + log b, so uninformative frames learn a large b and lose weight),
    and L1 on the merged onset position at onset frames.
    beta-NLL (Seitzer et al., ICLR 2022): each term is scaled by b.detach()**beta, so a
    confident frame (small b) does not get a 1/b-amplified gradient that would swamp the
    shared trunk; beta=1 gives the distance an L1-sized gradient, beta=0 is plain NLL."""
    r_star, valid = vote_targets(batch["ev_y"], batch["ev_off"], K)
    cls = F.binary_cross_entropy_with_logits(out["vote_logit"].float(), valid)
    nv = valid.sum().clamp_min(1.0)
    b = out["vote_b"].float()
    term = (out["ev_off"].float() - r_star).abs() / b + torch.log(b)
    if beta:
        term = term * b.detach() ** beta
    nll = (term * valid).sum() / nv
    pos = batch["ev_y"].float()
    agg = ((out["ev_t"].float() - batch["ev_off"].float()).abs() * pos).sum() / pos.sum().clamp_min(1.0)
    return {"vote_cls": cls, "vote_nll": nll, "vote_agg": agg}


def render_loss(env_mu: torch.Tensor, target_cont: torch.Tensor, mu: int = 63) -> torch.Tensor:
    """L1 between the rendered event envelope and the target, both in µ-law domain."""
    tgt = torch.sign(target_cont) * torch.log1p(mu * target_cont.abs()) / math.log1p(mu)
    return torch.abs(env_mu.float() - tgt.float()).mean()
