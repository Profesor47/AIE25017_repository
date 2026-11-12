"""Audio-video timing audit of Greatest Hits by equivalent-time sampling (no model).

Hits happen at random phases between video frames. Motion samples (frame difference
between consecutive real frames, placed at their true presentation times) collected
around many labelled hits therefore trace the motion around a hit at much finer than
one frame. Fitting each recording's samples to the global profile with a time shift
gives that recording's lag between visible motion and the labelled (audio) hit.

    python tools/av_audit.py --video_dir Dataset/dataset-20gb/vis-data-256 --out results/audit
    python tools/av_audit.py --samples results/audit/samples.npz --out results/audit   # re-analyse only

Outputs: samples.npz (raw samples), lags.npz, report.md, av_audit.png.
"""
from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys

import numpy as np

FF = os.environ.get("FFMPEG", "ffmpeg")
W, H = 64, 36
LINE = re.compile(r"n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:(\S+)")
SHIFTS = np.arange(-0.06, 0.0601, 0.001)
WINDOW = (-0.12, 0.08)


# ------------------------------------------------------------------ sampling

def decode(path):
    cmd = [FF, "-v", "info", "-hide_banner", "-i", path, "-an", "-vf", f"showinfo,scale={W}:{H},format=gray",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, capture_output=True)
    fr = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W).astype(np.float32) / 255
    t = np.array([float(m[2]) for m in LINE.findall(r.stderr.decode("utf-8", "ignore"))])
    n = min(len(t), len(fr))
    return fr[:n], t[:n]


def labelled_hits(path):
    out = []
    for ln in open(path, encoding="utf-8", errors="ignore"):
        p = ln.split()
        if len(p) >= 3 and p[2] == "hit":
            out.append((float(p[0]), p[1]))
    return out


def collect(video_dir, n_rec=100000):
    recs = sorted(f[:-len("_denoised.mp4")] for f in os.listdir(video_dir) if f.endswith("_denoised.mp4"))
    random.Random(0).shuffle(recs)
    S = {k: [] for k in ("lag", "val", "hit")}
    hits = {k: [] for k in ("rec", "t", "mat", "phase")}
    names = []
    for rec in recs[:n_rec]:
        tp = os.path.join(video_dir, rec + "_times.txt")
        if not os.path.exists(tp):
            continue
        h = labelled_hits(tp)
        if len(h) < 10:
            continue
        fr, t = decode(os.path.join(video_dir, rec + "_denoised.mp4"))
        if len(t) < 10:
            continue
        m = np.abs(np.diff(fr, axis=0)).mean((1, 2))          # motion between frames j-1 and j
        tm = 0.5 * (t[1:] + t[:-1])
        k = len(names)
        names.append(rec)
        for th, mat in h:
            sel = np.nonzero(np.abs(tm - th) < 0.2)[0]
            if len(sel) < 8:
                continue
            hid = len(hits["t"])
            S["lag"].append(tm[sel] - th)
            S["val"].append(m[sel] / (m[sel].mean() + 1e-6))
            S["hit"].append(np.full(len(sel), hid))
            j = max(int(np.searchsorted(t, th)) - 1, 0)
            hits["rec"].append(k); hits["t"].append(th); hits["mat"].append(mat)
            hits["phase"].append((th - t[j]) * 30000 / 1001)
        print(f"{len(names):4d} {rec}: {len(t)} frames, {len(h)} hits", flush=True)
    return dict(lag=np.concatenate(S["lag"]), val=np.concatenate(S["val"]), hit=np.concatenate(S["hit"]),
                hit_rec=np.array(hits["rec"]), hit_t=np.array(hits["t"]), hit_mat=np.array(hits["mat"]),
                hit_phase=np.array(hits["phase"]), names=np.array(names))


# ------------------------------------------------------------------ analysis

def template(lag, val, bins=np.arange(-0.2, 0.2001, 0.001)):
    c = 0.5 * (bins[1:] + bins[:-1])
    s, n = np.histogram(lag, bins, weights=val)[0], np.histogram(lag, bins)[0]
    P = np.interp(c, c[n > 0], (s / np.maximum(n, 1))[n > 0])
    k = np.exp(-0.5 * (np.arange(-6, 7) / 3.0) ** 2)
    return c, np.convolve(P, k / k.sum(), "same")


def fit_shift(lag, val, c, P):
    """Shift d (s) minimising the least-squares error of val ~ a + b*P(lag - d), b > 0."""
    sel = (lag > WINDOW[0]) & (lag < WINDOW[1])
    lag, val = lag[sel], val[sel]
    if len(lag) < 30:
        return np.nan
    best = (np.inf, np.nan)
    for d in SHIFTS:
        x = np.interp(lag - d, c, P)
        X = np.stack([np.ones_like(x), x], 1)
        coef = np.linalg.lstsq(X, val, rcond=None)[0]
        r = ((X @ coef - val) ** 2).sum()
        if coef[1] > 0 and r < best[0]:
            best = (r, d)
    return best[1]


def analyse(z, out):
    lag, val, hit = z["lag"], z["val"], z["hit"]
    rec_of_sample = z["hit_rec"][hit]
    mat_of_sample = z["hit_mat"][hit]
    c, P = template(lag, val)
    rows = []
    for r in range(len(z["names"])):
        m = rec_of_sample == r
        hs = np.unique(hit[m])
        if len(hs) < 16:
            continue
        rows.append((r, len(hs), fit_shift(lag[m], val[m], c, P),
                     fit_shift(lag[m & np.isin(hit, hs[::2])], val[m & np.isin(hit, hs[::2])], c, P),
                     fit_shift(lag[m & np.isin(hit, hs[1::2])], val[m & np.isin(hit, hs[1::2])], c, P)))
    rows = np.array(rows, float)
    rows = rows[np.isfinite(rows).all(1)]
    d, do, de = rows[:, 2] * 1000, rows[:, 3] * 1000, rows[:, 4] * 1000
    # material effects, pooled over recordings
    mats = {}
    for mt in np.unique(mat_of_sample):
        m = mat_of_sample == mt
        if mt != "None" and len(np.unique(hit[m])) >= 200:
            mats[mt] = (len(np.unique(hit[m])), fit_shift(lag[m], val[m], c, P) * 1000)
    # recording effect after removing material medians (cells = recording x material)
    cells = []
    for r in np.unique(rec_of_sample):
        m = rec_of_sample == r
        for mt in np.unique(mat_of_sample[m]):
            mm = m & (mat_of_sample == mt)
            if mt != "None" and len(np.unique(hit[mm])) >= 12:
                cells.append((r, mt, fit_shift(lag[mm], val[mm], c, P) * 1000))
    cells = [x for x in cells if np.isfinite(x[2])]
    cr, cm, cl = np.array([x[0] for x in cells]), np.array([x[1] for x in cells]), np.array([x[2] for x in cells])
    rec_e, mat_e = {r: 0.0 for r in set(cr)}, {m: 0.0 for m in set(cm)}
    for _ in range(50):
        for m in mat_e:
            s = cm == m
            mat_e[m] = float(np.median(cl[s] - np.array([rec_e[r] for r in cr[s]])))
        for r in rec_e:
            s = cr == r
            rec_e[r] = float(np.median(cl[s] - np.array([mat_e[m] for m in cm[s]])))
    noise = float(np.std(do - de) / 2)
    between = float(np.sqrt(max(np.cov(do, de)[0, 1], 0)))
    rep = {
        "recordings": len(z["names"]), "hits": int(len(z["hit_t"])), "recordings_fitted": len(rows),
        "phase_hist": np.histogram(z["hit_phase"], bins=10, range=(0, 1))[0].tolist(),
        "lag_median_ms": float(np.median(d)), "lag_std_ms": float(d.std()),
        "lag_p5_p95_ms": [float(np.percentile(d, 5)), float(np.percentile(d, 95))],
        "split_half_corr": float(np.corrcoef(do, de)[0, 1]), "noise_ms": noise, "between_rec_std_ms": between,
        "material_lag_ms": {str(k): round(float(v[1]), 1) for k, v in sorted(mats.items(), key=lambda kv: kv[1][1])},
        "recording_effect_std_after_material_ms": float(np.std([rec_e[r] for r in cr])),
        "material_effect_std_ms": float(np.std([mat_e[m] for m in cm])),
    }
    np.savez(os.path.join(out, "lags.npz"), names=z["names"][rows[:, 0].astype(int)], lag_ms=d, odd_ms=do,
             even_ms=de, n_hits=rows[:, 1], template_t=c, template=P)
    md = f"""# Audio-video timing audit of Greatest Hits (model-free)

{rep['hits']} labelled hits in {rep['recordings']} recordings; motion = mean absolute difference of consecutive
real frames (64x36 grey), placed at their true times. Hit phases inside the frame are uniform
({rep['phase_hist']}), so the hit-locked average has sub-frame resolution.

- Motion peaks about 50 ms before the labelled hit (stick swinging down) and is lowest about 25 ms after (stick at rest).
- Per-recording lag between visible motion and the labelled hit ({rep['recordings_fitted']} recordings with >= 16 hits):
  median {rep['lag_median_ms']:.1f} ms, std {rep['lag_std_ms']:.1f} ms, 5-95% {rep['lag_p5_p95_ms'][0]:.0f} .. {rep['lag_p5_p95_ms'][1]:.0f} ms.
- Split-half reliability (odd vs even hits): r = {rep['split_half_corr']:.2f}; estimation noise {rep['noise_ms']:.1f} ms;
  stable spread between recordings {rep['between_rec_std_ms']:.1f} ms.
- Part of it is physical and visible: by material (pooled) {rep['material_lag_ms']}.
  Material effect std {rep['material_effect_std_ms']:.1f} ms; recording effect left after material {rep['recording_effect_std_after_material_ms']:.1f} ms.

Reading: a per-recording offset of about +-20 ms that no video-only model can see bounds
fine timing (F1 at 10 ms) on this benchmark. Report timing also after calibrating each clip with
the other clips of its recording (tools/analyze_runs.py).
"""
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(md)
    import json
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].plot(c * 1000, P, color="#2a78d6", lw=2)
        ax[0].axvline(0, color="#8a8984", lw=1, ls="--")
        ax[0].set_xlim(-150, 150)
        ax[0].set_xlabel("time from labelled hit (ms)")
        ax[0].set_ylabel("motion (relative)")
        ax[0].set_title("Hit-locked motion, all recordings")
        ax[1].hist(d, bins=np.arange(-60, 61, 4), color="#2a78d6", alpha=0.85)
        ax[1].set_xlabel("per-recording lag (ms)")
        ax[1].set_ylabel("recordings")
        ax[1].set_title(f"Lag per recording (split-half r = {rep['split_half_corr']:.2f})")
        for a in ax:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "av_audit.png"), dpi=150)
    except ImportError:
        pass
    return md


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--samples", default=None, help="re-analyse an existing samples.npz")
    ap.add_argument("--out", default="results/audit")
    ap.add_argument("--n_rec", type=int, default=100000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.samples:
        z = dict(np.load(args.samples, allow_pickle=False))
    else:
        z = collect(args.video_dir, args.n_rec)
        np.savez_compressed(os.path.join(args.out, "samples.npz"), **z)
    print(analyse(z, args.out))


if __name__ == "__main__":
    main()
