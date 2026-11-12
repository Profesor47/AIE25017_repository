"""Evaluation metrics.

1. Video-Foley Stage-1 protocol (external/video-foley/evaluate.py + criterion.py):
   per clip, drop frames where prediction AND target are class 0, then
   E-L1  = mean |undiscretize(pred_cls) - target_continuous|   (linear RMS)
   Acc±k = mean(|pred_cls - target_cls| <= k), k = 2/5/8 bins  (≈ ±1/3/6 dB)
   and average over clips ("micro" in their code).
2. Onset timing metrics (ours), in seconds: F1 at tolerances, median absolute
   timing error of matched onsets, and event-level average precision.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter1d

from . import rms as R

ACC_TOLS = {"acc_1db": 2, "acc_3db": 5, "acc_6db": 8}


def clip_rms_metrics(pred_cls, gt_cls, gt_cont, mu_bins=None, drop: str = "both") -> dict | None:
    """Video-Foley metrics for one clip. Returns None if every frame is dropped.

    drop="both"  : Video-Foley's public code (drop steps where prediction and target are silent).
                   ~75% of Greatest Hits target steps are silent, so predicting the quietest
                   non-silent class everywhere scores ~80% at ±1 dB under this rule.
    drop="target": active steps only (drop steps whose target is silent); closes that loophole.
    drop="none"  : every step."""
    pred_cls = torch.as_tensor(pred_cls).long().flatten()
    gt_cls = torch.as_tensor(gt_cls).long().flatten()
    gt_cont = torch.as_tensor(gt_cont, dtype=torch.float32).flatten()
    if drop == "both":
        keep = ~((pred_cls == 0) & (gt_cls == 0))
    elif drop == "target":
        keep = gt_cls != 0
    else:
        keep = torch.ones_like(gt_cls, dtype=torch.bool)
    if keep.sum() == 0:
        return None
    p, g, c = pred_cls[keep], gt_cls[keep], gt_cont[keep]
    out = {"e_l1": float(torch.mean(torch.abs(R.undiscretize(p, mu_bins) - c)))}
    for name, k in ACC_TOLS.items():
        out[name] = float(torch.mean((torch.abs(p - g) <= k).float()))
    return out


class RMSMeter:
    """Accumulates per-clip Video-Foley metrics and reports clip averages."""

    def __init__(self, drop: str = "both"):
        self.vals = defaultdict(list)
        self.drop = drop

    def add(self, pred_cls, gt_cls, gt_cont):
        m = clip_rms_metrics(pred_cls, gt_cls, gt_cont, drop=self.drop)
        if m is not None:
            for k, v in m.items():
                self.vals[k].append(v)

    def result(self) -> dict:
        return {k: float(np.mean(v)) for k, v in self.vals.items()} | {"n_clips": len(self.vals.get("e_l1", []))}


# ------------------------------------------------------------------ onsets

def onsets_from_curve(curve: np.ndarray, fps: float = R.RMS_FPS, rise_thresh: float = 0.04,
                      min_gap_s: float = 0.05, bias_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Onsets from an envelope (µ-law RMS curve at `fps`): peaks of the positive
    first difference. d[n] = c[n]-c[n-1] is the rise between frame centres
    (n-0.5)/fps and (n+0.5)/fps, so its time is n/fps. `bias_s` removes a
    constant offset (e.g. smoothing delay) calibrated on the validation set.
    The same function is applied to every model so the comparison is fair."""
    curve = np.asarray(curve, dtype=np.float32)
    d = np.maximum(0.0, np.diff(curve, prepend=curve[:1]))
    w = max(1, int(round(min_gap_s * fps)))
    is_max = (d == maximum_filter1d(d, size=2 * w + 1, mode="nearest")) & (d > rise_thresh)
    idx = np.nonzero(is_max)[0]
    times = idx / fps - bias_s
    return times.astype(np.float32), d[idx]


def calibrate_bias(pred_lists, gt_lists, tol: float = 0.1) -> float:
    """Median signed error (pred - gt) of matched onsets: a constant offset that
    is subtracted at test time. Fit on validation clips only."""
    errs = []
    for p, g in zip(pred_lists, gt_lists):
        p, g = np.asarray(p, float), np.asarray(g, float)
        m = match_onsets(p, g, tol)
        errs.extend((p[m[:, 0]] - g[m[:, 1]]).tolist())
    return float(np.median(errs)) if errs else 0.0


def match_onsets(pred_t: np.ndarray, gt_t: np.ndarray, tol: float):
    """One-to-one matching within tolerance that minimises total distance."""
    pred_t, gt_t = np.asarray(pred_t, float), np.asarray(gt_t, float)
    if len(pred_t) == 0 or len(gt_t) == 0:
        return np.zeros((0, 2), int)
    dist = np.abs(pred_t[:, None] - gt_t[None, :])
    cost = np.where(dist <= tol, dist, 1e6)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < 1e6
    return np.stack([r[ok], c[ok]], axis=1)


class OnsetMeter:
    """Corpus-level onset precision/recall/F1 at several tolerances, median
    timing error (ms) of matches at the loosest tolerance, and event-level AP."""

    def __init__(self, tols=(0.01, 0.025, 0.05, 0.1)):     # 10 ms ~ a third of a video frame
        self.tols = tols
        self.tp = defaultdict(int)
        self.n_pred = 0
        self.n_gt = 0
        self.errors = []
        self.scored = []      # (score, is_tp) at tol=max(tols) for AP
        self.n_gt_ap = 0

    def add(self, pred_t, gt_t, pred_score=None):
        pred_t = np.asarray(pred_t, float)
        gt_t = np.asarray(gt_t, float)
        self.n_pred += len(pred_t)
        self.n_gt += len(gt_t)
        for tol in self.tols:
            self.tp[tol] += len(match_onsets(pred_t, gt_t, tol))
        loose = max(self.tols)
        m = match_onsets(pred_t, gt_t, loose)
        self.errors.extend(np.abs(pred_t[m[:, 0]] - gt_t[m[:, 1]]).tolist())
        if pred_score is None:
            pred_score = np.ones(len(pred_t))
        is_tp = np.zeros(len(pred_t), bool)
        is_tp[m[:, 0]] = True
        self.scored.extend(zip(np.asarray(pred_score, float).tolist(), is_tp.tolist()))
        self.n_gt_ap += len(gt_t)

    def result(self) -> dict:
        out = {}
        for tol in self.tols:
            p = self.tp[tol] / max(self.n_pred, 1)
            r = self.tp[tol] / max(self.n_gt, 1)
            out[f"onset_f1@{int(tol * 1000)}ms"] = 2 * p * r / max(p + r, 1e-9)
            out[f"onset_p@{int(tol * 1000)}ms"] = p
            out[f"onset_r@{int(tol * 1000)}ms"] = r
        out["onset_med_err_ms"] = float(np.median(self.errors) * 1000) if self.errors else float("nan")
        out["onset_mean_err_ms"] = float(np.mean(self.errors) * 1000) if self.errors else float("nan")
        out["onset_ap"] = event_ap(self.scored, self.n_gt_ap)
        return out


def event_ap(scored, n_gt: int) -> float:
    """Average precision over detections sorted by score (VOC-style, all points)."""
    if n_gt == 0 or not scored:
        return float("nan")
    scored = sorted(scored, key=lambda x: -x[0])
    tp = np.cumsum([s[1] for s in scored])
    fp = np.cumsum([not s[1] for s in scored])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1)
    # make precision monotone decreasing, integrate over recall
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rec = np.concatenate([[0.0], rec])
    return float(np.sum((rec[1:] - rec[:-1]) * prec))
