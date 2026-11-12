"""Time stamps (seconds) of each visual feature stream for a 10 s clip.

Every stream is stored at its own rate; the model resamples them to the 30 fps
video-frame grid using these times, so no information is lost in storage.
"""
from __future__ import annotations

import numpy as np

DURATION = 10.0


def sync_times(duration: float = DURATION, fps: float = 25.0, seg: int = 16, step: int = 8, tubelet: int = 2):
    """Synchformer: 16-frame windows (stride 8) at 25 fps, 8 tokens per window
    (temporal tubelet 2). Tokens from overlapping windows that cover the same
    two frames are averaged at extraction time, leaving one token per position
    p with centre time (tubelet*p + 1)/fps (≈ 12.5 tokens/s, 80 ms each)."""
    n_frames = int(round(duration * fps))
    n_seg = (n_frames - seg) // step + 1
    n_pos = (step // tubelet) * (n_seg - 1) + seg // tubelet
    return (tubelet * np.arange(n_pos) + 1) / fps


def frame_times(duration: float = DURATION, fps: float = 30.0):
    return np.arange(int(round(duration * fps))) / fps


def framediff_times(duration: float = DURATION, fps: float = 30.0):
    """Difference between frame i-1 and i describes motion around (i-0.5)/fps."""
    return np.maximum(frame_times(duration, fps) - 0.5 / fps, 0.0)


def clip_times(duration: float = DURATION, fps: float = 8.0):
    return np.arange(int(round(duration * fps))) / fps


STREAM_TIMES = {
    "sync": sync_times,
    "dino": frame_times,
    "fdiff": framediff_times,
    "clip": clip_times,
    "tsn": frame_times,       # BN-Inception RGB+flow (baseline reproduction)
}


def interp_matrix(src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """(len(dst), len(src)) linear-interpolation weights, clamped at the ends."""
    src_t = np.asarray(src_t, float)
    dst_t = np.clip(np.asarray(dst_t, float), src_t[0], src_t[-1])
    j = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, len(src_t) - 2)
    w = (dst_t - src_t[j]) / np.maximum(src_t[j + 1] - src_t[j], 1e-9)
    M = np.zeros((len(dst_t), len(src_t)), np.float32)
    M[np.arange(len(dst_t)), j] = 1 - w
    M[np.arange(len(dst_t)), j + 1] += w
    return M


# ------------------------------------------------------------------ per-clip times (data version 2)
# Clip files from the native-timing pipeline store the true time of every video frame
# ("vid_t", 29.97 fps, starting 0-33 ms after the clip start) and of every Synchformer
# token ("sync_t"). Models then place each stream by these times instead of fixed ones.

NATIVE_PERIOD = 1001 / 30000


def native_stream_times(name: str, vid_t, sync_t=None):
    """(B, T) times of stream `name` given per-clip frame times (torch tensors).
    dino describes frame j; fdiff the change from frame j-1 to j (time of frame j, so that
    it lines up one-to-one with the frames); sync uses its stored token times."""
    if name in ("dino", "fdiff", "tsn"):
        return vid_t
    if name == "sync":
        return sync_t
    raise KeyError(f"no per-clip times for stream {name}")


def interp_batch(h, src_t, dst_t):
    """Linear interpolation in time, per clip.
    h (B, S, D) values at src_t (B, S) increasing -> (B, N, D) at dst_t ((B, N) or (N,)).
    Clamped at the ends, like interp_matrix."""
    import torch
    B, S, _ = h.shape
    src_t = src_t.float()                         # times stay float32 (fp16 would round 10 s to 8 ms)
    if dst_t.dim() == 1:
        dst_t = dst_t[None].expand(B, -1)
    dst_t = dst_t.to(src_t.device).float()
    dst_c = torch.minimum(torch.maximum(dst_t, src_t[:, :1]), src_t[:, -1:])
    j = (torch.searchsorted(src_t.contiguous(), dst_c.contiguous(), right=True) - 1).clamp(0, S - 2)
    t0, t1 = src_t.gather(1, j), src_t.gather(1, j + 1)
    w = ((dst_c - t0) / (t1 - t0).clamp_min(1e-9)).unsqueeze(-1).to(h.dtype)
    idx = j.unsqueeze(-1).expand(-1, -1, h.shape[-1])
    return h.gather(1, idx) * (1 - w) + h.gather(1, idx + 1) * w
