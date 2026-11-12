"""Synthetic Greatest-Hits-like clips: decaying noise bursts at known times,
with fake visual features that 'see' the hits (for pipeline tests)."""
from __future__ import annotations

import numpy as np

from foleyscore import rms as R
from foleyscore import targets as T
from foleyscore.streams import STREAM_TIMES


def synth_audio(onsets, amps, taus, sr=R.SR, dur=R.DURATION, seed=0, floor=1e-4):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    x = floor * rng.standard_normal(len(t))
    for t0, a, tau in zip(onsets, amps, taus):
        m = t >= t0
        x[m] += a * rng.standard_normal(m.sum()) * np.exp(-(t[m] - t0) / tau)
    return np.clip(x, -1, 1).astype(np.float32)


def random_events(rng, n_min=3, n_max=10):
    n = rng.integers(n_min, n_max + 1)
    onsets = np.sort(rng.uniform(0.3, 9.5, n))
    keep = np.concatenate([[True], np.diff(onsets) > 0.15])
    onsets = onsets[keep]
    amps = rng.uniform(0.05, 0.5, len(onsets))
    taus = rng.choice([0.03, 0.08, 0.2], len(onsets))
    return onsets, amps, taus


def native_times(rng):
    """Data-v2 times: 29.97 fps frames starting 0-33 ms into the clip, Synchformer tokens
    from the real frames nearest to k/25."""
    from foleyscore.data.greatest_hits import NATIVE_FPS, pick_frames_at
    vid_t = rng.uniform(0, 1 / NATIVE_FPS) + np.arange(300) / NATIVE_FPS
    sel_t = vid_t[pick_frames_at(vid_t, 300, 25.0)]
    return {"vid_t": vid_t, "sync_t": 0.5 * (sel_t[0:248:2] + sel_t[1:248:2])}


def synth_features(onsets, rng, noise=0.3, times=None):
    """Streams whose values spike near hit times (sync coarse, fdiff/dino at 30 fps).
    times: data-v2 times from native_times() (dino/fdiff at vid_t, sync at sync_t)."""
    feats = {}
    dims = {"sync": 768, "dino": 400, "fdiff": 64}
    for name, dim in dims.items():
        t = STREAM_TIMES[name]() if times is None else (times["sync_t"] if name == "sync" else times["vid_t"])
        sig = np.zeros(len(t))
        for o in onsets:
            # the stick is visibly approaching just before contact
            sig += np.exp(-0.5 * ((t - (o - 0.02)) / 0.03) ** 2)
        base = rng.standard_normal((len(t), dim)) * noise
        base[:, :8] += sig[:, None] * 3.0
        feats[name] = base.astype(np.float16)
    return feats


def write_clip(path, cid_seed: int, native: bool = False):
    rng = np.random.default_rng(cid_seed)
    onsets, amps, taus = random_events(rng)
    wav = synth_audio(onsets, amps, taus, seed=cid_seed)
    times = native_times(rng) if native else None
    tg = T.all_targets(wav, frame_t=None if times is None else times["vid_t"])
    feats = synth_features(onsets, rng, times=times)
    extra = {} if times is None else {k: v.astype(np.float32) for k, v in times.items()}
    np.savez_compressed(path, **feats, **tg, **extra, gt_onsets=onsets.astype(np.float32),
                        materials=np.array(" ".join(["wood"] * len(onsets))),
                        actions=np.array(" ".join(["hit"] * len(onsets))))
    return onsets
