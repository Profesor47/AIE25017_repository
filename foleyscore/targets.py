"""Training targets computed from the clip's own audio (no human labels).

- RMS envelope (exact Video-Foley target) and its 64 µ-law classes
- Sound events: onset time (with sub-frame offset w.r.t. 30 fps video), peak RMS
  and exponential decay time, found by spectral-flux onset detection
- Brightness: spectral centroid per RMS frame, 32 log-frequency classes
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

from . import rms as R

ONSET_HOP = 64          # 4 ms resolution for onset detection
ONSET_NFFT = 1024
BRIGHT_BINS = 32
BRIGHT_FMIN, BRIGHT_FMAX = 50.0, 8000.0
TAU_MIN, TAU_MAX = 0.01, 2.0


def _stft_mag(wav: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """|STFT| with centred Hann frames (like librosa center=True, reflect pad)."""
    pad = n_fft // 2
    y = np.pad(wav.astype(np.float32), (pad, pad), mode="reflect")
    n = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = y[idx] * np.hanning(n_fft + 1)[:-1].astype(np.float32)
    return np.abs(np.fft.rfft(frames, axis=1))  # (frames, n_fft//2+1)


def onset_strength(wav: np.ndarray, sr: int = R.SR, hop: int = ONSET_HOP, n_fft: int = ONSET_NFFT):
    """Log-compressed spectral flux. Returns (strength, frame_times)."""
    mag = _stft_mag(wav, n_fft, hop)
    logmag = np.log1p(100.0 * mag)
    flux = np.maximum(0.0, np.diff(logmag, axis=0, prepend=logmag[:1])).sum(axis=1)
    times = np.arange(len(flux)) * hop / sr
    return flux.astype(np.float32), times


def fine_envelope(wav: np.ndarray, win: int = 64, hop: int = 16, sr: int = R.SR):
    """Log energy with 4 ms windows every 1 ms; returns (log_env, frame_centre_times)."""
    n = 1 + (len(wav) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    env = np.sqrt(np.mean(wav[idx].astype(np.float32) ** 2, axis=1))
    return np.log(env + 1e-6), (hop * np.arange(n) + win / 2) / sr


def refine_onset(log_env: np.ndarray, env_t: np.ndarray, t_c: float, before: float = 0.015,
                 after: float = 0.045) -> float:
    """Steepest energy rise near a coarse onset estimate (spectral flux with a
    64 ms window fires ~20-30 ms early; this fixes it to a few ms)."""
    d = np.diff(log_env)                                   # d[n]: between frames n and n+1
    t_d = 0.5 * (env_t[:-1] + env_t[1:])
    lo, hi = np.searchsorted(t_d, t_c - before), np.searchsorted(t_d, t_c + after)
    if hi - lo < 2:
        return t_c
    return float(t_d[lo + int(np.argmax(d[lo:hi]))])


def detect_onsets(wav: np.ndarray, sr: int = R.SR, hop: int = ONSET_HOP,
                  delta: float = 0.07, min_gap_s: float = 0.05, min_rms: float = R.RMS_MIN) -> np.ndarray:
    """Onset times (s): adaptive peak picking on spectral flux, then refinement
    to the steepest rise of a 1 ms energy envelope. Peaks in near-silent audio are dropped."""
    env, times = onset_strength(wav, sr, hop)
    if env.max() <= 0:
        return np.zeros(0, dtype=np.float32)
    env = env / env.max()
    w = max(1, int(round(min_gap_s * sr / hop)))
    local_max = env == maximum_filter1d(env, size=2 * w + 1, mode="nearest")
    thresh = median_filter(env, size=4 * w + 1, mode="nearest") + delta
    cand = np.nonzero(local_max & (env > thresh))[0]
    out = []
    frame_rms = R.frame_rms(wav)
    rms_t = R.rms_frame_times(len(frame_rms))
    log_env, env_t = fine_envelope(wav, sr=sr)
    for k in cand:
        t = refine_onset(log_env, env_t, k * hop / sr)
        # require some energy just after the onset
        j = np.searchsorted(rms_t, t)
        if frame_rms[j: j + 6].max(initial=0.0) >= min_rms:
            out.append(t)
    out = np.unique(np.round(np.asarray(out, dtype=np.float64), 4))
    if len(out) > 1:                                       # refinement can merge neighbours
        out = out[np.concatenate([[True], np.diff(out) >= min_gap_s * 0.5])]
    return out.astype(np.float32)


@dataclass
class EventTargets:
    y: np.ndarray        # (300,) 1 if an onset falls in video frame i (frame i shown until frame i+1)
    y_soft: np.ndarray   # (300,) Gaussian-smoothed version for BCE
    offset: np.ndarray   # (300,) sub-frame offset in [0,1)
    amp_mu: np.ndarray   # (300,) µ-law peak RMS (unfiltered)
    log_tau: np.ndarray  # (300,) log decay time (s)
    onset_times: np.ndarray  # (K,) raw onset times (s)


def fit_decay(rms_lin: np.ndarray, rms_t: np.ndarray, t0: float, t_end: float) -> tuple[float, float]:
    """Peak RMS after onset t0 and exponential decay time from log-RMS slope."""
    i0 = int(np.searchsorted(rms_t, t0))
    i_pk_end = min(len(rms_lin), i0 + 6)            # peak within ~48 ms
    if i0 >= len(rms_lin):
        return 0.0, 0.05
    ipk = i0 + int(np.argmax(rms_lin[i0:i_pk_end]))
    peak = float(rms_lin[ipk])
    i1 = min(len(rms_lin), int(np.searchsorted(rms_t, min(t_end, t0 + 0.5))))
    seg = rms_lin[ipk:i1]
    floor = max(R.RMS_MIN * 0.5, 0.01 * peak)
    valid = seg > floor
    # stop at the first frame below the floor
    if not valid.all():
        stop = int(np.argmin(valid))
        seg = seg[:max(stop, 1)]
    if len(seg) < 3 or peak <= 0:
        return peak, 0.05
    tt = rms_t[ipk: ipk + len(seg)] - rms_t[ipk]
    slope = np.polyfit(tt, np.log(seg + 1e-8), 1)[0]
    tau = -1.0 / slope if slope < -1e-6 else TAU_MAX
    return peak, float(np.clip(tau, TAU_MIN, TAU_MAX))


def event_targets(wav: np.ndarray, fps: int = R.VIDEO_FPS, n_video: int = R.N_VIDEO,
                  onsets: np.ndarray | None = None, soft_sigma: float = 0.6,
                  frame_t: np.ndarray | None = None) -> EventTargets:
    """frame_t: true time of every video frame (data version 2). An onset belongs to the
    last frame shown at or before it, and its offset is measured from that frame's time
    in frame periods. Without frame_t, frame i is assumed at i/fps (old pipeline)."""
    wav = R.pad_or_trim(wav)
    if frame_t is not None:
        frame_t = np.asarray(frame_t, np.float64)
        n_video = len(frame_t)
        period = float(np.median(np.diff(frame_t)))
    if onsets is None:
        onsets = detect_onsets(wav)
    rms_lin = R.frame_rms(wav)                 # unfiltered; renderer filters later
    rms_t = R.rms_frame_times(len(rms_lin))
    y = np.zeros(n_video, np.float32)
    off = np.zeros(n_video, np.float32)
    amp = np.zeros(n_video, np.float32)
    ltau = np.full(n_video, np.log(0.05), np.float32)
    for k, t in enumerate(onsets):
        if frame_t is None:
            i, pos = int(np.floor(t * fps)), t * fps
        else:
            i = int(np.searchsorted(frame_t, t, side="right")) - 1
            pos = i + (t - frame_t[max(i, 0)]) / period
        if not 0 <= i < n_video:
            continue
        t_end = onsets[k + 1] if k + 1 < len(onsets) else R.DURATION
        peak, tau = fit_decay(rms_lin, rms_t, float(t), float(t_end))
        a_mu = float(R.mu_law(peak))
        if y[i] and a_mu <= amp[i]:
            continue                         # keep the stronger onset in a frame
        y[i], off[i], amp[i], ltau[i] = 1.0, min(pos - i, 0.9999), a_mu, np.log(tau)
    # soft labels: Gaussian bump around each positive frame
    idx = np.nonzero(y)[0]
    grid = np.arange(n_video)[:, None]
    y_soft = np.exp(-0.5 * ((grid - idx[None, :]) / soft_sigma) ** 2).max(axis=1) if len(idx) else np.zeros(n_video)
    return EventTargets(y, y_soft.astype(np.float32), off, amp, ltau, np.asarray(onsets, np.float32))


def brightness_targets(wav: np.ndarray, rms_cls: np.ndarray, n_bins: int = BRIGHT_BINS) -> np.ndarray:
    """Spectral-centroid class per RMS frame (125 fps). -1 where silent (ignored)."""
    wav = R.pad_or_trim(wav)
    mag = _stft_mag(wav, 1024, R.RMS_HOP)[: R.N_RMS]
    freqs = np.fft.rfftfreq(1024, 1.0 / R.SR)
    cen = (mag * freqs[None]).sum(1) / (mag.sum(1) + 1e-8)
    z = np.log2(np.clip(cen, BRIGHT_FMIN, BRIGHT_FMAX) / BRIGHT_FMIN) / np.log2(BRIGHT_FMAX / BRIGHT_FMIN)
    cls = np.clip((z * n_bins).astype(np.int64), 0, n_bins - 1)
    n = min(len(cls), len(rms_cls))
    out = np.full(R.N_RMS, -1, np.int64)
    out[:n] = np.where(np.asarray(rms_cls[:n]) > 0, cls[:n], -1)
    return out


def all_targets(wav: np.ndarray, onsets: np.ndarray | None = None, frame_t: np.ndarray | None = None) -> dict:
    """Everything Stage 1 needs, as numpy arrays (saved into the clip .npz)."""
    wav = R.pad_or_trim(wav)
    rms_cont = R.rms_target(wav)
    rms_cls = R.discretize(rms_cont).numpy().astype(np.int64)
    ev = event_targets(wav, onsets=onsets, frame_t=frame_t)
    return dict(
        rms_cont=rms_cont, rms_cls=rms_cls,
        ev_y=ev.y, ev_soft=ev.y_soft, ev_off=ev.offset, ev_amp=ev.amp_mu, ev_logtau=ev.log_tau,
        auto_onsets=ev.onset_times,
        bright_cls=brightness_targets(wav, rms_cls),
    )


def shift_targets(d: dict, delta: float, fps: float = R.VIDEO_FPS, soft_sigma: float = 0.6) -> dict:
    """Move a clip's sound targets later by delta seconds (re-synced training).

    Works on the stored arrays (no audio needed): events are re-placed on the true frame
    times (vid_t, else i/fps), the RMS curve is resampled, brightness classes move by the
    nearest whole RMS step. Peak and decay of each event are kept."""
    out = dict(d)
    if "ev_y" in d:
        y = np.asarray(d["ev_y"])
        n = len(y)
        ft = np.asarray(d["vid_t"], np.float64) if "vid_t" in d else np.arange(n) / fps
        period = float(np.median(np.diff(ft)))
        idx = np.nonzero(y > 0.5)[0]
        t = ft[idx] + np.asarray(d["ev_off"], np.float64)[idx] * period + delta
        ny, noff = np.zeros(n, np.float32), np.zeros(n, np.float32)
        namp, nlt = np.zeros(n, np.float32), np.full(n, np.log(0.05), np.float32)
        for k, tk in zip(idx, t):
            i = int(np.searchsorted(ft, tk, side="right")) - 1
            if not 0 <= i < n or tk >= ft[-1] + period:
                continue
            a = float(d["ev_amp"][k])
            if ny[i] and a <= namp[i]:
                continue
            ny[i], noff[i], namp[i], nlt[i] = 1.0, min(max((tk - ft[i]) / period, 0.0), 0.9999), a, d["ev_logtau"][k]
        j = np.nonzero(ny)[0]
        g = np.arange(n)[:, None]
        soft = np.exp(-0.5 * ((g - j[None, :]) / soft_sigma) ** 2).max(axis=1) if len(j) else np.zeros(n)
        out.update(ev_y=ny, ev_off=noff, ev_amp=namp, ev_logtau=nlt, ev_soft=soft.astype(np.float32))
    if "rms_cont" in d:
        rc = np.asarray(d["rms_cont"], np.float64)
        tt = np.arange(len(rc)) / R.RMS_FPS
        rc2 = np.interp(tt - delta, tt, rc).astype(np.float32)
        out["rms_cont"] = rc2
        out["rms_cls"] = R.discretize(rc2).numpy().astype(np.int64)
        if "bright_cls" in d:
            s = int(round(delta * R.RMS_FPS))
            b = np.asarray(d["bright_cls"])
            b2 = np.roll(b, s)
            if s > 0:
                b2[:s] = b[0]
            elif s < 0:
                b2[s:] = b[-1]
            out["bright_cls"] = np.where(out["rms_cls"] > 0, np.maximum(b2, 0), -1).astype(np.int64)
    if "auto_onsets" in d:
        out["auto_onsets"] = (np.asarray(d["auto_onsets"]) + delta).astype(np.float32)
    return out
