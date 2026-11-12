"""RMS targets and µ-law binning, matching Video-Foley (TASLP 2025) exactly.

Reference: external/video-foley/data_utils.py (class RMS) and config.py.
We re-implement librosa.feature.rms(center=False) in numpy so that no librosa
install is needed; the maths is identical.
"""
from __future__ import annotations

import functools

import numpy as np
import torch
from scipy.signal import ellip, filtfilt

# Video-Foley Stage-1 settings (opts.yml of the released checkpoint)
SR = 16000
DURATION = 10
N_SAMPLES = SR * DURATION          # 160000
RMS_NFRAMES = 512                  # window
RMS_HOP = 128                      # hop  -> 125 frames per second
N_RMS = 1250                       # frames per 10 s clip
RMS_FPS = SR / RMS_HOP             # 125.0
NUM_BINS = 64
MU = NUM_BINS - 1                  # 63
RMS_MIN = 0.01
VIDEO_FPS = 30
N_VIDEO = VIDEO_FPS * DURATION     # 300


def pad_or_trim(wav: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    """Zero-pad or cut a waveform to n samples (as in extract_mel_spectrogram.py)."""
    out = np.zeros(n, dtype=np.float32)
    m = min(n, len(wav))
    out[:m] = wav[:m]
    return out


def frame_rms(wav: np.ndarray, nframes: int = RMS_NFRAMES, hop: int = RMS_HOP) -> np.ndarray:
    """Frame-level RMS = RMS.get_rms in Video-Foley (reflect pad, librosa rms center=False)."""
    pad = int((nframes - hop) / 2)
    y = np.pad(np.asarray(wav, dtype=np.float32), (pad, pad), mode="reflect")
    n = 1 + (len(y) - nframes) // hop
    idx = np.arange(nframes)[None, :] + hop * np.arange(n)[:, None]
    frames = y[idx]
    return np.sqrt(np.mean(np.abs(frames) ** 2, axis=1)).astype(np.float32)


@functools.lru_cache(maxsize=1)
def _ellip_ba():
    return ellip(4, 0.01, 120, 0.125)


def zero_phase_filter(x: np.ndarray) -> np.ndarray:
    """Zero-phase low-pass used on the RMS curve (RMS.zero_phased_filter)."""
    b, a = _ellip_ba()
    return filtfilt(b, a, x, method="gust")


def rms_target(wav: np.ndarray) -> np.ndarray:
    """Continuous RMS target for a 10 s, 16 kHz clip: 1250 frames, filtered."""
    rms = frame_rms(pad_or_trim(wav))
    assert len(rms) == N_RMS, len(rms)
    return zero_phase_filter(rms).astype(np.float32)


def rms_frame_times(n: int = N_RMS, hop: int = RMS_HOP, nframes: int = RMS_NFRAMES, sr: int = SR) -> np.ndarray:
    """Centre time (s) of each RMS frame in the original signal.

    Frame n covers original samples [hop*n - pad, hop*n - pad + nframes) with
    pad = (nframes-hop)/2, so its centre is hop*n + hop/2.
    """
    return (hop * np.arange(n) + hop / 2.0) / sr


# ---------------------------------------------------------------- µ-law binning

def mu_law(x, mu: int = MU):
    x = torch.as_tensor(x, dtype=torch.float32)
    mu_t = torch.tensor(float(mu))
    return torch.sign(x) * torch.log1p(mu_t * torch.abs(x)) / torch.log1p(mu_t)


def inverse_mu_law(y, mu: int = MU):
    y = torch.as_tensor(y, dtype=torch.float32)
    mu_t = torch.tensor(float(mu))
    return torch.sign(y) * (torch.exp(torch.abs(y) * torch.log1p(mu_t)) - 1) / mu_t


def get_mu_bins(mu: int = MU, num_bins: int = NUM_BINS, rms_min: float = RMS_MIN) -> torch.Tensor:
    """64 bin edges in linear RMS, equally spaced in µ-law domain (RMS.get_mu_bins)."""
    edges = torch.linspace(float(mu_law(torch.tensor(rms_min), mu)), 1.0, steps=num_bins)
    return inverse_mu_law(edges, mu)


def discretize(rms, mu_bins: torch.Tensor | None = None) -> torch.Tensor:
    """Class index = number of edges <= value (torch.bucketize right=True).

    Class 0 means silent (< RMS_MIN). Values >= 1.0 would give class 64 in the
    original code; we clamp to 63 so cross-entropy never sees an invalid index.
    """
    if mu_bins is None:
        mu_bins = get_mu_bins()
    rms = torch.clamp(torch.as_tensor(rms, dtype=torch.float32), min=0.0)
    cls = torch.bucketize(rms, mu_bins, right=True)
    return torch.clamp(cls, max=mu_bins.numel() - 1).long()


def undiscretize(cls, mu_bins: torch.Tensor | None = None, ignore_min: bool = True) -> torch.Tensor:
    """Class -> linear RMS value used by Video-Foley's E-L1 (class c -> edge c, class 0 -> 0)."""
    bins = (get_mu_bins() if mu_bins is None else mu_bins).clone()
    if ignore_min and bins[0] > 0:
        bins[0] = 0.0
    cls = torch.as_tensor(cls).long()
    return bins.to(cls.device)[cls]


def bin_values_mu(num_bins: int = NUM_BINS) -> torch.Tensor:
    """µ-law value represented by each class (for expectation decoding)."""
    v = mu_law(undiscretize(torch.arange(num_bins)))
    return v


# ------------------------------------------------- smoothing kernel for renderer

@functools.lru_cache(maxsize=4)
def filtfilt_kernel(length: int = N_RMS, eps: float = 1e-7) -> np.ndarray:
    """Impulse response of zero_phase_filter, so the renderer can apply the same
    smoothing with a (differentiable) 1-D convolution. Symmetric, odd length."""
    x = np.zeros(length)
    c = length // 2
    x[c] = 1.0
    h = zero_phase_filter(x)
    nz = np.nonzero(np.abs(h) > eps * np.abs(h).max())[0]
    half = int(max(c - nz.min(), nz.max() - c))
    return h[c - half: c + half + 1].astype(np.float32)
