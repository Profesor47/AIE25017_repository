"""Per-recording sound/video offsets for re-synced training (from the model-free audit).

Uses results/audit/samples.npz (tools/av_audit.py collect). The hit-locked motion template is
built from TRAINING recordings only; each recording's lag is fitted to that template.

Correction kept for training: the part of a recording's lag that its material does not
explain, shrunk towards 0 by its reliability (empirical Bayes):
    delta_r = w_r * (lag_r - material_mean),  w_r = tau^2 / (tau^2 + c / n_r)
A positive lag means motion looks later than usual relative to the labelled sound, so the
training sound targets of that recording are moved later by delta_r (see data/dataset.py).
The material part (soft surfaces stop later) stays in the targets, since video can see it.

Writes
  foleyscore/data/resync_gh.json   {"delta_ms": {train recording: ms}, ...}   (used in training)
  results/audit/lags_all.json      raw lag of every fitted recording, train and test (analysis only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from av_audit import fit_shift, template                      # noqa: E402
from foleyscore.data import greatest_hits as GH                # noqa: E402

MIN_HITS = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="results/audit/samples.npz")
    ap.add_argument("--list_dir", default=GH.DEFAULT_LIST_DIR)
    ap.add_argument("--out", default="foleyscore/data/resync_gh.json")
    ap.add_argument("--all_out", default="results/audit/lags_all.json")
    a = ap.parse_args()
    z = np.load(a.samples, allow_pickle=True)
    lag, val, hit = z["lag"], z["val"], z["hit"]
    names = [str(n) for n in z["names"]]
    s_rec = z["hit_rec"][hit]
    train = {GH.recording_of(c) for c, _ in GH.read_split(a.list_dir, "train")}
    test = {GH.recording_of(c) for c, _ in GH.read_split(a.list_dir, "test")}
    is_tr = np.array([n in train for n in names])
    c, P = template(lag[is_tr[s_rec]], val[is_tr[s_rec]])

    rows = {}
    for r, name in enumerate(names):
        hs = np.unique(hit[s_rec == r])
        if len(hs) < MIN_HITS:
            continue
        m = s_rec == r
        mats, cnt = np.unique(z["hit_mat"][hs], return_counts=True)
        rows[name] = dict(
            n=int(len(hs)), mat=str(mats[np.argmax(cnt)]),
            lag=fit_shift(lag[m], val[m], c, P) * 1000,
            odd=fit_shift(lag[m & np.isin(hit, hs[::2])], val[m & np.isin(hit, hs[::2])], c, P) * 1000,
            even=fit_shift(lag[m & np.isin(hit, hs[1::2])], val[m & np.isin(hit, hs[1::2])], c, P) * 1000)
    rows = {k: v for k, v in rows.items() if np.isfinite(v["lag"])}

    tr = {k: v for k, v in rows.items() if k in train}
    mat_mean = {}
    for mt in sorted({v["mat"] for v in tr.values()}):
        x = [v["lag"] for v in tr.values() if v["mat"] == mt]
        mat_mean[mt] = float(np.median(x)) if len(x) >= 3 else 0.0
    glob_med = float(np.median([v["lag"] for v in tr.values()]))
    # noise per recording ~ c / n (from odd/even halves), signal = spread of material-centred lags
    pairs = [(v["odd"] - v["even"], v["n"]) for v in tr.values() if np.isfinite(v["odd"]) and np.isfinite(v["even"])]
    cn = float(np.mean([d * d * n / 4 for d, n in pairs]))
    dev = np.array([v["lag"] - mat_mean.get(v["mat"], glob_med) for v in tr.values()])
    noise = np.mean([cn / v["n"] for v in tr.values()])
    tau2 = max(float(dev.var()) - noise, 1.0)
    delta = {}
    for k, v in tr.items():
        w = tau2 / (tau2 + cn / v["n"])
        delta[k] = round(float(w * (v["lag"] - mat_mean.get(v["mat"], glob_med))), 2)
    d = np.array(list(delta.values()))
    info = dict(
        note="ms; training sound targets of recording r move by +delta_ms[r]; template from train recordings only",
        n_train_recordings=len(train), n_corrected=len(delta), min_hits=MIN_HITS,
        material_mean_ms={k: round(v, 1) for k, v in mat_mean.items()},
        noise_c=round(cn, 1), signal_std_ms=round(float(np.sqrt(tau2)), 1),
        delta_std_ms=round(float(d.std()), 1), delta_abs_mean_ms=round(float(np.abs(d).mean()), 1),
        delta_ms=delta)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    allr = {k: dict(lag_ms=round(v["lag"], 2), n=v["n"], mat=v["mat"],
                    split="train" if k in train else "test" if k in test else "other") for k, v in rows.items()}
    with open(a.all_out, "w", encoding="utf-8") as f:
        json.dump(allr, f, indent=1)
    print({k: v for k, v in info.items() if k != "delta_ms"})


if __name__ == "__main__":
    main()
