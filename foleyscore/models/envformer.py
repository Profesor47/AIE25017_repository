"""ImpactFormer: event-aware, sub-frame envelope prediction from video.

Streams (frozen features, any subset) -> one token per video frame ->
Conv + RoPE Transformer -> two heads:
  * event head (per video frame): onset logit, sub-frame offset, peak (µ-law),
    log decay. A differentiable renderer turns events into an RMS curve.
  * dense head (125 fps): 64 µ-law classes (Video-Foley's output format),
    optionally given the rendered event curve as a prior.

Timing. With data version 2 the batch carries the true time of every video frame
(feats["vid_t"], 29.97 fps) and of every Synchformer token (feats["sync_t"]): the tokens
are the real frames, Synchformer is interpolated to their times, the event offset is
measured from the frame's true time, and the 125 fps head reads the trunk at the true
times. Without them (version 1 files) frame i is assumed at i/30 s.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import rms as R
from ..streams import NATIVE_PERIOD, STREAM_TIMES, frame_times, interp_batch, interp_matrix, native_stream_times


# ----------------------------------------------------------------- building blocks

def rope_cache(T: int, dim: int, device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    ang = torch.arange(T, device=device).float()[:, None] * inv[None]
    return ang.cos(), ang.sin()                                 # (T, dim/2)


def apply_rope(x, cos, sin):                                    # x (B, H, T, D)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.attn_drop = dropout

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.n2(x)))


class ConvBlock(nn.Module):
    def __init__(self, d, k=5, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=k // 2)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                       # (B, T, D)
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.gelu(self.norm(y)))


# ----------------------------------------------------------------- renderer

class EnvelopeRenderer(nn.Module):
    """Events -> RMS envelope at 125 fps (µ-law), smoothed exactly like the target.

    e_i(t) = A_i * sigmoid((t - t_i)/attack) * exp(-relu(t - t_i)/tau_i)
    E(t)   = sqrt(sum_i p_i * e_i(t)^2)          (energies of events add)
    out    = mu_law( filtfilt_kernel * E )
    """

    def __init__(self, n_video=R.N_VIDEO, fps=R.VIDEO_FPS, n_rms=R.N_RMS, attack=0.004):
        super().__init__()
        self.fps, self.attack = fps, attack
        self.register_buffer("t_rms", torch.tensor(R.rms_frame_times(n_rms), dtype=torch.float32), persistent=False)
        self.register_buffer("frame_idx", torch.arange(n_video, dtype=torch.float32), persistent=False)
        k = torch.tensor(R.filtfilt_kernel(n_rms))
        self.register_buffer("kernel", k.view(1, 1, -1), persistent=False)

    def forward(self, p, off, amp_mu, log_tau, frame_t=None, period=None):   # all (B, T_video)
        p, off, amp_mu, log_tau = (t.float() for t in (p, off, amp_mu, log_tau))
        if frame_t is None:
            t_on = (self.frame_idx[None] + off) / self.fps      # (B, T)
        else:
            t_on = frame_t.float() + off * period
        A = R.inverse_mu_law(amp_mu.clamp(0, 1))
        tau = log_tau.exp().clamp(0.005, 3.0)
        u = self.t_rms[None, None, :] - t_on[:, :, None]        # (B, T, N)
        e = A[..., None] * torch.sigmoid(u / self.attack) * torch.exp(-F.relu(u) / tau[..., None])
        E = torch.sqrt((p[..., None] * e.pow(2)).sum(1) + 1e-10)  # (B, N)
        K = self.kernel.shape[-1]
        Ef = F.conv1d(F.pad(E[:, None], (K // 2, K // 2), mode="reflect"), self.kernel).squeeze(1)
        return R.mu_law(Ef.clamp_min(0.0))


# ----------------------------------------------------------------- model

class ImpactFormer(nn.Module):
    def __init__(self, streams: dict[str, int], d: int = 384, n_conv: int = 2, n_layers: int = 6,
                 heads: int = 6, dropout: float = 0.1, stream_dropout: float = 0.1,
                 num_bins: int = R.NUM_BINS, dense_dim: int = 256, use_events: bool = True,
                 use_prior: bool = True, detach_prior: bool = True, bright_bins: int = 32,
                 use_votes: bool = False, vote_k: int = 3, vote_bw: float = 0.35, vote_iters: int = 2,
                 use_offset: bool = True,
                 duration: float = R.DURATION, fps: int = R.VIDEO_FPS):
        super().__init__()
        self.stream_names = sorted(streams)
        self.use_events, self.use_prior = use_events, use_events and use_prior
        self.use_offset = use_offset            # False: frame-level events, placed at the frame centre
        self.use_votes = use_events and use_votes and use_offset
        self.vote_k, self.vote_bw, self.vote_iters = vote_k, vote_bw, vote_iters
        self.detach_prior, self.stream_dropout = detach_prior, stream_dropout
        n_video = int(duration * fps)
        dst = frame_times(duration, fps)
        self.proj = nn.ModuleDict({n: nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d)) for n, dim in streams.items()})
        self.stream_emb = nn.ParameterDict({n: nn.Parameter(torch.zeros(d)) for n in streams})
        for n in streams:
            M = interp_matrix(STREAM_TIMES[n](duration), dst)
            self.register_buffer(f"M_{n}", torch.tensor(M), persistent=False)
        self.in_drop = nn.Dropout(dropout)
        self.convs = nn.Sequential(*[ConvBlock(d, 5, dropout) for _ in range(n_conv)])
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.heads = heads

        # 30 fps -> 125 fps upsampling by time interpolation (translation-equivariant)
        U = interp_matrix(dst, R.rms_frame_times(R.N_RMS))
        self.register_buffer("U", torch.tensor(U), persistent=False)
        self.register_buffer("t_rms", torch.tensor(R.rms_frame_times(R.N_RMS), dtype=torch.float32),
                             persistent=False)
        self.fps = fps
        self.up = nn.Linear(d, dense_dim)
        prior_ch = 2 if self.use_prior else 0
        self.dense = nn.Sequential(
            nn.Conv1d(dense_dim + prior_ch, dense_dim, 5, padding=2), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(dense_dim, dense_dim, 5, padding=2), nn.GELU(),
        )
        self.cls_out = nn.Conv1d(dense_dim, num_bins, 1)
        self.bright_out = nn.Conv1d(dense_dim, bright_bins, 1) if bright_bins else None

        if use_events:
            # outputs: onset logit, offset, peak, log decay (+ vote logit, vote uncertainty)
            n_out = 6 if self.use_votes else 4
            self.ev_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_out))
            with torch.no_grad():                    # start with rare events, 50 ms decay
                self.ev_head[-1].bias.copy_(torch.tensor([-3.0, 0.0, 0.0, 0.0, 0.0, 0.0][:n_out]))
            self.renderer = EnvelopeRenderer(n_video=n_video, fps=fps)

    # ------------------------------------------------------------------
    def aggregate_votes(self, r, vote_logit, b):
        """Every frame j votes for the onset at v_j = j + r_j (in frames). For each frame i,
        start at its own vote and run a few mean-shift steps over the votes of frames
        i-K..i+K, weighted by confidence / uncertainty. Returns the merged onset position
        relative to frame i (differentiable). All inputs (B, T)."""
        K = self.vote_k
        B, T = r.shape
        idx = torch.arange(T, device=r.device, dtype=r.dtype)
        v = idx[None] + r                                           # absolute vote positions
        w = torch.sigmoid(vote_logit) / b                           # confidence / uncertainty
        pad = lambda x: F.pad(x, (K, K)).unfold(1, 2 * K + 1, 1)    # (B, T, 2K+1)
        vw, ww = pad(v), pad(w)                                     # padded slots get weight 0
        m = v
        for _ in range(self.vote_iters):
            k = torch.exp(-0.5 * ((vw - m[..., None]) / self.vote_bw) ** 2)
            a = ww * k
            m = (a * vw).sum(-1) / (a.sum(-1) + 1e-6)
        return m - idx[None]

    # ------------------------------------------------------------------
    def encode(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        x = 0.0
        names = [n for n in self.stream_names if n in feats]
        keep = {n: 1.0 for n in names}
        if self.training and self.stream_dropout > 0 and len(names) > 1:
            drop = torch.rand(len(names)) < self.stream_dropout
            if drop.all():
                drop[torch.randint(len(names), (1,))] = False
            keep = {n: float(not drop[i]) for i, n in enumerate(names)}
        vid_t = feats.get("vid_t")
        for n in names:
            h = self.proj[n](feats[n].float())                 # (B, T_src, d)
            if vid_t is None:
                h = torch.einsum("ts,bsd->btd", getattr(self, f"M_{n}"), h)
            else:                                              # true times: frames are the tokens
                src = native_stream_times(n, vid_t, feats.get("sync_t"))
                h = h if src is vid_t else interp_batch(h, src, vid_t)
            x = x + keep[n] * (h + self.stream_emb[n])
        x = self.in_drop(x)
        x = self.convs(x)
        cos, sin = rope_cache(x.shape[1], x.shape[2] // self.heads, x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.norm(x)                                    # (B, 300, d)

    def forward(self, feats: dict[str, torch.Tensor]) -> dict:
        h = self.encode(feats)
        vid_t = feats.get("vid_t")
        out = {}
        if vid_t is not None:
            out["frame_t"], out["period"] = vid_t.float(), NATIVE_PERIOD
        prior = None
        if self.use_events:
            ev = self.ev_head(h).float()
            out["ev_logit"] = ev[..., 0]
            out["ev_amp"] = torch.sigmoid(ev[..., 2])
            out["ev_logtau"] = ev[..., 3] + math.log(0.05)
            if self.use_votes:
                # signed distance (frames) from this frame's start to the nearest onset, in (-K, K+1);
                # on the onset's own frame it equals the sub-frame offset
                K = self.vote_k
                out["ev_off"] = 0.5 + (K + 0.5) * torch.tanh(ev[..., 1])
                out["vote_logit"] = ev[..., 4]
                out["vote_b"] = F.softplus(ev[..., 5]) + 0.05
                out["ev_t"] = self.aggregate_votes(out["ev_off"], out["vote_logit"], out["vote_b"])
            elif self.use_offset:
                out["ev_off"] = torch.sigmoid(ev[..., 1])
            else:                                               # frame-level baseline
                out["ev_off"] = torch.full_like(ev[..., 1], 0.5)
                out["fixed_offset"] = True
            t_off = out.get("ev_t", out["ev_off"])
            env = self.renderer(torch.sigmoid(out["ev_logit"]), t_off, out["ev_amp"], out["ev_logtau"],
                                out.get("frame_t"), out.get("period"))
            out["env_mu"] = env
            if self.use_prior:
                pr = env.detach() if self.detach_prior else env
                prior = torch.stack([pr, F.pad(pr[:, 1:] - pr[:, :-1], (1, 0))], dim=1)  # (B, 2, N)
        if vid_t is None:
            z = torch.einsum("nt,btd->bnd", self.U, self.up(h))
        else:
            z = interp_batch(self.up(h), vid_t, self.t_rms)
        z = z.transpose(1, 2)                                                             # (B, dense, 1250)
        if prior is not None:
            z = torch.cat([z, prior.to(z.dtype)], dim=1)
        z = self.dense(z)
        out["logits"] = self.cls_out(z)
        if self.bright_out is not None:
            out["bright_logits"] = self.bright_out(z)
        return out

    @torch.no_grad()
    def events(self, out: dict, thresh: float = 0.5, nms_frames: int = 2, fps: int = R.VIDEO_FPS):
        """Readable event list per clip: [(time_s, prob, peak_rms, decay_s), ...]."""
        res = []
        p = torch.sigmoid(out["ev_logit"])
        pm = F.max_pool1d(p[:, None], 2 * nms_frames + 1, 1, nms_frames)[:, 0]
        t_off = out.get("ev_t", out["ev_off"])                      # merged votes if available
        for b in range(p.shape[0]):
            idx = torch.nonzero((p[b] >= thresh) & (p[b] == pm[b])).flatten()
            ev = []
            for i in idx.tolist():
                if "frame_t" in out:
                    t = float(out["frame_t"][b, i]) + float(t_off[b, i]) * out["period"]
                else:
                    t = (i + float(t_off[b, i])) / fps
                ev.append((t, float(p[b, i]), float(R.inverse_mu_law(out["ev_amp"][b, i].cpu())),
                           float(out["ev_logtau"][b, i].exp())))
            res.append(ev)
        return res


# Working name used in older runs, notebooks and checkpoints.
EnvFormer = ImpactFormer
