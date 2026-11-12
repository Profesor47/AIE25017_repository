"""Offline analysis of Stage-1 runs from their saved predictions (no GPU, no features).

Input: a folder containing runs/<name>/{results.json, config.yaml, preds_val.npz, preds_test.npz}
(the small results zip from Job 2b). Runs named <group>_s<seed> are averaged over seeds.

    python tools/analyze_runs.py results/job2b --out results/job2b/analysis

Reports (test set; every threshold / bias is chosen on validation):
  1. loudness: E-L1 + accuracy (Video-Foley rule), active-step accuracy, µ-law E-L1
  2. timing vs human hit labels: event head and dense-curve onsets, F1@10/25/50 ms,
     median error, AP; on the true frame grid (data v2): same-frame share and
     inside-frame error vs the frame-centre guess; per-recording bias; timing after
     calibrating each clip with the other clips of its recording (no label of the
     scored clip is used)
  3. decay: predicted vs audio decay time, overall and within material, against a
     material-only predictor and decay fitted to the dense curve
  4. paired recording-level bootstrap tests between groups
  5. timing after calibration with only K labelled hits of the same recording, and the
     correlation of each test recording's model bias with its model-free audit lag
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
from foleyscore.data.greatest_hits import recording_of  # noqa: E402

TOLS = (0.01, 0.025, 0.05)
KSHOT = (1, 3, 10)
AUDIT_LAGS = {}          # recording -> {"lag_ms", "n"} from tools/resync_map.py (analysis only)
PERIOD = 1001 / 30000
EDGES = R.get_mu_bins().numpy().copy()
EDGES[0] = 0.0
EDGES_MU = np.asarray(R.mu_law(EDGES), float)


# ------------------------------------------------------------------ loading

def load_preds(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    N = len(d["ids"])

    def split(vals, clip):
        out = [[] for _ in range(N)]
        for v, c in zip(vals, clip):
            out[int(c)].append(v)
        return [np.array(o, np.float64) for o in out]
    d["gt_list"] = split(d["gt_onsets"], d["gt_clip"])
    if "ev_t" in d:
        d["ev_list"] = [np.nonzero(d["ev_clip"] == i)[0] for i in range(N)]
    d["mats"] = [str(m).split() for m in d["materials"]] if "materials" in d else [[] for _ in range(N)]
    d["recs"] = np.array([recording_of(str(c)) for c in d["ids"]])
    return d


def find_runs(root):
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "preds_test.npz"), recursive=True)):
        d = os.path.dirname(f)
        if os.path.exists(os.path.join(d, "preds_val.npz")):
            runs[os.path.basename(d)] = d
    return runs


def group_of(name):
    return re.sub(r"_s\d+$", "", name)


# ------------------------------------------------------------------ loudness

def loud_clip_stats(d):
    """Per clip: official (drop both-silent) E-L1/acc, active-step acc, µ-law E-L1 (drop none)."""
    out = defaultdict(list)
    for p, g, c in zip(d["pred_cls"].astype(int), d["gt_cls"].astype(int), np.clip(d["gt_cont"], 0, None)):
        for name, keep in (("both", ~((p == 0) & (g == 0))), ("active", g > 0), ("none", np.ones_like(g, bool))):
            if keep.sum() == 0:
                out[f"{name}_e_l1"].append(np.nan)
                for t in (2, 5, 8):
                    out[f"{name}_acc{t}"].append(np.nan)
                continue
            out[f"{name}_e_l1"].append(float(np.abs(EDGES[p[keep]] - c[keep]).mean()))
            out[f"{name}_e_l1_mu"].append(float(np.abs(EDGES_MU[p[keep]] - np.asarray(R.mu_law(c[keep]), float)).mean()))
            for t in (2, 5, 8):
                out[f"{name}_acc{t}"].append(float((np.abs(p[keep] - g[keep]) <= t).mean()))
    return {k: np.array(v) for k, v in out.items()}


# ------------------------------------------------------------------ timing

def event_lists(d, th):
    t, p = [], []
    for idx in d["ev_list"]:
        k = idx[d["ev_p"][idx] >= th]
        t.append(d["ev_t"][k].astype(np.float64))
        p.append(d["ev_p"][k].astype(np.float64))
    return t, p


def curve_lists(d):
    return [M.onsets_from_curve(c.astype(np.float32))[0].astype(np.float64) for c in d["pred_mu"]]


def corpus_f1(pl, gl, tol):
    tp = sum(len(M.match_onsets(p, g, tol)) for p, g in zip(pl, gl))
    n_p, n_g = sum(len(p) for p in pl), sum(len(g) for g in gl)
    return 2 * tp / max(n_p + n_g, 1)


def choose_events(dv):
    grid = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
    th = max(grid, key=lambda g: corpus_f1(event_lists(dv, g)[0], dv["gt_list"], 0.05))
    b = M.calibrate_bias(event_lists(dv, th)[0], dv["gt_list"])
    return th, b


def clip_timing_stats(pl, gl, scores=None):
    """Per clip: TP at each tol, n_pred, n_gt, matched signed errors (at 100 ms) with gt times."""
    st = {f"tp{int(t * 1000)}": [] for t in TOLS}
    st.update(n_pred=[], n_gt=[])
    errs = []
    for ci, (p, g) in enumerate(zip(pl, gl)):
        for t in TOLS:
            st[f"tp{int(t * 1000)}"].append(len(M.match_onsets(p, g, t)))
        st["n_pred"].append(len(p))
        st["n_gt"].append(len(g))
        for a, b in M.match_onsets(p, g, 0.1):
            errs.append((ci, p[a] - g[b], g[b], p[a], b))
    st = {k: np.array(v) for k, v in st.items()}
    st["errs"] = np.array(errs, float).reshape(-1, 5)
    return st


def timing_summary(st, d, pl, gl, scores=None):
    out = {}
    for t in TOLS:
        k = f"tp{int(t * 1000)}"
        out[f"f1@{int(t * 1000)}"] = 2 * st[k].sum() / max(st["n_pred"].sum() + st["n_gt"].sum(), 1)
    e = st["errs"]
    if len(e):
        out["median_ms"] = float(np.median(np.abs(e[:, 1])) * 1000)
    if scores is not None:
        mt = M.OnsetMeter()
        for p, g, s in zip(pl, gl, scores):
            mt.add(p, g, s)
        out["ap"] = mt.result()["onset_ap"]
    # true frame grid (data v2)
    if "vid_t" in d and len(e):
        vt = d["vid_t"]
        ci = e[:, 0].astype(int)
        fp = np.array([np.searchsorted(vt[c], x, side="right") - 1 for c, x in zip(ci, e[:, 3])])
        fg = np.array([np.searchsorted(vt[c], x, side="right") - 1 for c, x in zip(ci, e[:, 2])])
        df = fp - fg
        out["same_frame"] = float(np.mean(df == 0))
        out["off_by_1"] = float(np.mean(np.abs(df) == 1))
        same = (df == 0) & (fg >= 0)          # a hit before the first frame has no frame (index -1 would wrap)
        if same.any():
            centre = np.array([vt[c][f] for c, f in zip(ci[same], fg[same])]) + PERIOD / 2
            out["inside_mae_ms"] = float(np.mean(np.abs(e[same, 1])) * 1000)
            out["inside_centre_ms"] = float(np.mean(np.abs(centre - e[same, 2])) * 1000)
    # per-recording bias and leave-clip-out recording calibration
    if len(e):
        recs = d["recs"]
        by_rec = defaultdict(list)
        for c, x in zip(e[:, 0].astype(int), e[:, 1]):
            by_rec[recs[c]].append((c, x))
        bias = {r: np.median([x for _, x in v]) for r, v in by_rec.items() if len(v) >= 5}
        out["rec_bias_std_ms"] = float(np.std(list(bias.values())) * 1000) if bias else float("nan")
        cal, n_cal = loco_lists(pl, e, recs)
        out["loco_n_clips"] = n_cal
        for t in TOLS:
            out[f"loco_f1@{int(t * 1000)}"] = corpus_f1(cal, gl, t)
        for k in KSHOT:
            calk, _ = loco_lists(pl, e, recs, k=k)
            for t in TOLS[:2]:
                out[f"k{k}_f1@{int(t * 1000)}"] = corpus_f1(calk, gl, t)
        # does the model's per-recording bias follow the model-free audit lag?
        if AUDIT_LAGS and bias:
            pr = [(bias[r] * 1000, AUDIT_LAGS[r]["lag_ms"]) for r in bias
                  if r in AUDIT_LAGS and AUDIT_LAGS[r]["n"] >= 16]
            if len(pr) >= 10:
                b, a = np.array(pr).T
                fit = np.polyfit(a, b, 1)
                out["audit_n_rec"] = len(pr)
                out["audit_r"] = float(np.corrcoef(a, b)[0, 1])
                out["audit_slope"] = float(fit[0])
                out["rec_bias_std_sub_ms"] = float(np.std(b))
                out["rec_bias_std_after_audit_ms"] = float(np.std(b - np.polyval(fit, a)))
    return out


def loco_lists(pl, e, recs, k=None, min_others=3, seed=0):
    """Shift each clip's predictions by the median timing error of OTHER clips of its recording
    (k: use only k randomly chosen labelled hits of those clips). Clips without enough other
    hits keep their predictions. No label of the scored clip is used."""
    rng = np.random.default_rng(seed)
    by_rec = defaultdict(list)
    for c, x in zip(e[:, 0].astype(int), e[:, 1]):
        by_rec[recs[c]].append((c, x))
    cal, n = [], 0
    for c in range(len(pl)):
        others = np.array([x for cc, x in by_rec.get(recs[c], []) if cc != c])
        need = min_others if k is None else k
        if len(others) < need:
            cal.append(pl[c])
            continue
        if k is not None:
            others = rng.choice(others, k, replace=False)
        cal.append(pl[c] - np.median(others))
        n += 1
    return cal, n


# ------------------------------------------------------------------ decay

def target_tau(d, c, t_gt):
    """Audio decay time stored with the event target of the frame holding this hit."""
    y, lt = d["tg_ev_y"][c].astype(float), d["tg_ev_logtau"][c].astype(float)
    if "vid_t" in d:
        f = int(np.searchsorted(d["vid_t"][c], t_gt, side="right")) - 1
    else:
        f = int(np.floor(t_gt * 30))
    pos = [j for j in range(max(0, f - 1), min(len(y), f + 2)) if y[j] > 0.5]
    return float(np.exp(lt[pos[0]])) if pos else np.nan


def curve_tau(curve_mu, t0, t_end):
    lin = R.inverse_mu_law(np.clip(curve_mu.astype(np.float64), 0, 1))
    _, tau = T.fit_decay(np.asarray(lin), R.rms_frame_times(len(lin)), float(t0), float(t_end))
    return tau


def decay_rows(d, pl, gl, taus=None):
    """Matched hits at 50 ms: (material, predicted tau or nan, target tau, curve-fit tau)."""
    rows = []
    for c, (p, g) in enumerate(zip(pl, gl)):
        mats = d["mats"][c]
        for a, b in M.match_onsets(p, g, 0.05):
            tt = target_tau(d, c, g[b])
            nxt = g[g > g[b] + 0.02]
            t_end = float(nxt.min()) if len(nxt) else 10.0
            ct = curve_tau(d["pred_mu"][c], p[a], t_end)
            rows.append((mats[b] if b < len(mats) else "None", np.nan if taus is None else taus[c][a], tt, ct))
    return rows


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).correlation) if ok.sum() > 10 else float("nan")


def decay_summary(rows, mat_median):
    mats = np.array([r[0] for r in rows])
    pt, tt, ct = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
    out = {"n": int(np.isfinite(tt).sum()), "rho_event": spearman(pt, tt), "rho_curve_fit": spearman(ct, tt)}
    mm = np.array([mat_median.get(m, np.nan) for m in mats])
    out["rho_material_only"] = spearman(mm, tt)
    within = []
    for m in set(mats):
        s = (mats == m) & np.isfinite(tt) & np.isfinite(pt)
        if s.sum() >= 30 and m != "None":
            within.append((s.sum(), spearman(pt[s], tt[s]), spearman(ct[s], tt[s])))
    if within:
        w = np.array(within)
        out["rho_event_within_material"] = float(np.average(w[:, 1], weights=w[:, 0]))
        out["rho_curve_within_material"] = float(np.average(w[:, 2], weights=w[:, 0]))
    per = {}
    for m in set(mats):
        s = mats == m
        if s.sum() >= 10:
            per[m] = {"n": int(s.sum()), "pred_ms": float(np.nanmedian(pt[s]) * 1000),
                      "target_ms": float(np.nanmedian(tt[s]) * 1000), "curve_ms": float(np.nanmedian(ct[s]) * 1000)}
    out["per_material"] = per
    return out


# ------------------------------------------------------------------ bootstrap

def boot_f1(st_a, st_b, recs, tol_key, n=2000, seed=0):
    """Recording-level paired bootstrap of corpus F1(a) - F1(b). st_*: per-clip arrays summed over seeds."""
    rng = np.random.default_rng(seed)
    ur = np.unique(recs)
    idx = {r: np.nonzero(recs == r)[0] for r in ur}

    def f1(st, sel):
        return 2 * st[tol_key][sel].sum() / max(st["n_pred"][sel].sum() + st["n_gt"][sel].sum(), 1)
    full = np.arange(len(recs))
    obs = f1(st_a, full) - f1(st_b, full)
    diffs = []
    for _ in range(n):
        sel = np.concatenate([idx[r] for r in rng.choice(ur, len(ur))])
        diffs.append(f1(st_a, sel) - f1(st_b, sel))
    diffs = np.array(diffs)
    return obs, np.percentile(diffs, [2.5, 97.5]), float(np.mean(diffs <= 0) if obs > 0 else np.mean(diffs >= 0))


def boot_mean(xa, xb, recs, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ok = np.isfinite(xa) & np.isfinite(xb)
    xa, xb, recs = xa[ok], xb[ok], recs[ok]
    ur = np.unique(recs)
    idx = {r: np.nonzero(recs == r)[0] for r in ur}
    obs = xa.mean() - xb.mean()
    diffs = []
    for _ in range(n):
        sel = np.concatenate([idx[r] for r in rng.choice(ur, len(ur))])
        diffs.append(xa[sel].mean() - xb[sel].mean())
    diffs = np.array(diffs)
    return obs, np.percentile(diffs, [2.5, 97.5]), float(np.mean(diffs <= 0) if obs > 0 else np.mean(diffs >= 0))


# ------------------------------------------------------------------ main

def analyse_run(path):
    dv, dt = load_preds(os.path.join(path, "preds_val.npz")), load_preds(os.path.join(path, "preds_test.npz"))
    res = {"loud": {k: float(np.nanmean(v)) for k, v in loud_clip_stats(dt).items()}}
    per_clip = {"loud": loud_clip_stats(dt)}
    # dense-curve onsets
    bc = M.calibrate_bias(curve_lists(dv), dv["gt_list"])
    cl = [p - bc for p in curve_lists(dt)]
    st = clip_timing_stats(cl, dt["gt_list"])
    res["curve"] = timing_summary(st, dt, cl, dt["gt_list"])
    per_clip["curve"] = st
    if len(st["errs"]):
        per_clip["curve_loco"] = clip_timing_stats(loco_lists(cl, st["errs"], dt["recs"])[0], dt["gt_list"])
    mat_median = defaultdict(list)
    for r in decay_rows(dv, [p - bc for p in curve_lists(dv)], dv["gt_list"]):
        mat_median[r[0]].append(r[2])
    mat_median = {m: float(np.nanmedian(v)) for m, v in mat_median.items()}
    if "ev_t" in dt:
        th, be = choose_events(dv)
        el, ep = event_lists(dt, th)
        el = [p - be for p in el]
        st = clip_timing_stats(el, dt["gt_list"])
        res["event"] = timing_summary(st, dt, el, dt["gt_list"], ep)
        res["event"].update(threshold=th, bias_ms=be * 1000)
        per_clip["event"] = st
        if len(st["errs"]):
            per_clip["event_loco"] = clip_timing_stats(loco_lists(el, st["errs"], dt["recs"])[0], dt["gt_list"])
        taus = []
        for idx in dt["ev_list"]:
            k = idx[dt["ev_p"][idx] >= th]
            taus.append(dt["ev_tau"][k].astype(float))
        res["decay"] = decay_summary(decay_rows(dt, el, dt["gt_list"], taus), mat_median)
    else:
        res["decay"] = decay_summary(decay_rows(dt, cl, dt["gt_list"]), mat_median)
    res["data_v2"] = "vid_t" in dt
    per_clip["ids"] = np.array([str(c) for c in dt["ids"]])
    return res, per_clip, dt


def mean_std(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if not len(v):
        return "–"
    return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs="*", default=None,
                    help="pairs A:B of group names (default: a standard set if present)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--audit_lags", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "results", "audit", "lags_all.json"))
    args = ap.parse_args()
    if os.path.exists(args.audit_lags):
        AUDIT_LAGS.update(json.load(open(args.audit_lags, encoding="utf-8")))
    out_dir = args.out or os.path.join(args.root, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    runs = find_runs(args.root)
    print(f"{len(runs)} runs:", ", ".join(runs))
    res, clips, groups = {}, {}, defaultdict(list)
    for name, path in runs.items():
        res[name], clips[name], dt = analyse_run(path)
        groups[group_of(name)].append(name)
        print("  analysed", name)

    def g(name_list, *keys):
        vals = []
        for n in name_list:
            v = res[n]
            for k in keys:
                v = v.get(k) if isinstance(v, dict) else None
            vals.append(v)
        return mean_std(vals)

    md = ["# Stage-1 analysis (test set, mean ± std over seeds)\n"]
    md.append("## Loudness\n\n| group | seeds | E-L1 (official) | acc ±1/3/6 dB (official) | active-step acc ±1/3/6 dB | µ-law E-L1 (all steps) |\n|---|---|---|---|---|---|")
    for grp, ns in sorted(groups.items()):
        md.append(f"| {grp} | {len(ns)} | {g(ns, 'loud', 'both_e_l1')} | {g(ns, 'loud', 'both_acc2')} / {g(ns, 'loud', 'both_acc5')} / "
                  f"{g(ns, 'loud', 'both_acc8')} | {g(ns, 'loud', 'active_acc2')} / {g(ns, 'loud', 'active_acc5')} / "
                  f"{g(ns, 'loud', 'active_acc8')} | {g(ns, 'loud', 'none_e_l1_mu')} |")
    md.append("\n## Timing against human hit labels\n\n| group | source | F1@10 | F1@25 | F1@50 | median ms | AP | same frame | inside-frame MAE ms (model / centre) | per-rec bias std ms | recording-calibrated F1@10 / @25 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for grp, ns in sorted(groups.items()):
        for src in ("event", "curve"):
            if src not in res[ns[0]]:
                continue
            md.append(f"| {grp} | {src} | {g(ns, src, 'f1@10')} | {g(ns, src, 'f1@25')} | {g(ns, src, 'f1@50')} | "
                      f"{g(ns, src, 'median_ms')} | {g(ns, src, 'ap')} | {g(ns, src, 'same_frame')} | "
                      f"{g(ns, src, 'inside_mae_ms')} / {g(ns, src, 'inside_centre_ms')} | {g(ns, src, 'rec_bias_std_ms')} | "
                      f"{g(ns, src, 'loco_f1@10')} / {g(ns, src, 'loco_f1@25')} |")
    md.append("\n## Timing after calibrating with K labelled hits of the same recording (other clips only)\n\n"
              "| group | source | raw F1@10 / @25 | K=1 | K=3 | K=10 | all other clips |\n|---|---|---|---|---|---|---|")
    for grp, ns in sorted(groups.items()):
        for src in ("event", "curve"):
            if src not in res[ns[0]]:
                continue
            cells = [f"{g(ns, src, f'k{k}_f1@10')} / {g(ns, src, f'k{k}_f1@25')}" for k in KSHOT]
            md.append(f"| {grp} | {src} | {g(ns, src, 'f1@10')} / {g(ns, src, 'f1@25')} | " + " | ".join(cells) +
                      f" | {g(ns, src, 'loco_f1@10')} / {g(ns, src, 'loco_f1@25')} |")
    md.append("\n## Is the model's timing bias the dataset offset? (test recordings with >= 16 audit hits)\n\n"
              "Per-recording median timing error of the model vs the model-free audit lag of the same recording.\n\n"
              "| group | source | recordings | Pearson r | slope | bias std ms (raw -> after removing audit lag) |\n|---|---|---|---|---|---|")
    for grp, ns in sorted(groups.items()):
        for src in ("event", "curve"):
            if src not in res[ns[0]] or "audit_r" not in res[ns[0]][src]:
                continue
            md.append(f"| {grp} | {src} | {g(ns, src, 'audit_n_rec')} | {g(ns, src, 'audit_r')} | {g(ns, src, 'audit_slope')} | "
                      f"{g(ns, src, 'rec_bias_std_sub_ms')} -> {g(ns, src, 'rec_bias_std_after_audit_ms')} |")
    md.append("\n## Decay time (matched hits)\n\nSpearman correlation with the decay measured from the audio. "
              "'material only' predicts each hit's decay as its material's median (from validation): "
              "what knowing the material alone gives. 'curve fit' fits the decay to the model's dense curve.\n\n"
              "| group | hits | event head | curve fit | material only | event, within material | curve fit, within material |\n|---|---|---|---|---|---|---|")
    for grp, ns in sorted(groups.items()):
        md.append(f"| {grp} | {g(ns, 'decay', 'n')} | {g(ns, 'decay', 'rho_event')} | {g(ns, 'decay', 'rho_curve_fit')} | "
                  f"{g(ns, 'decay', 'rho_material_only')} | {g(ns, 'decay', 'rho_event_within_material')} | "
                  f"{g(ns, 'decay', 'rho_curve_within_material')} |")

    # ---- paired bootstrap between groups (per-clip stats summed / averaged over seeds)
    default_pairs = [("v2_envformer_novote", "v1_envformer_novote"), ("v2_envformer_full", "v1_envformer_full"),
                     ("v2_envformer_novote", "v2_envformer_frame"), ("v2_envformer_novote", "v2_envformer_dense"),
                     ("v2_envformer_full", "v2_envformer_novote"), ("v2_envformer_novote", "v2_rewas"), ("v2_envformer_novote", "v2_rewasact"),
                     ("v2_envformer_novote", "v2_v2rms"),
                     ("v2_envformer_resync", "v2_envformer_novote"), ("v2_envformer_resync", "v2_envformer_resyncframe"),
                     ("v2_envformer_resync", "v2_envformer_dense"), ("v2_envformer_resync", "v2_rewas"),
                     ("v2_envformer_resync", "v2_v2rms"),
                     ("v2_envformer_novote", "vf_released"), ("v2_envformer_resync", "vf_released"),
                     # full model (frame votes) = final model after Job 2c
                     ("v2_envformer_full", "v2_envformer_frame"), ("v2_envformer_full", "v2_envformer_dense"),
                     ("v2_envformer_full", "v2_v2rms"), ("v2_envformer_full", "v2_rewasact"),
                     ("v2_envformer_full", "vf_released"), ("v2_envformer_full", "v2_rewasacc")]
    pairs = [tuple(p.split(":")) for p in args.compare] if args.compare else \
        [p for p in default_pairs if p[0] in groups and p[1] in groups]

    def common_ids(a, b):
        sets = [set(clips[n]["ids"]) for n in groups[a] + groups[b]]
        return np.array(sorted(set.intersection(*sets)))

    def take(n, ids):
        pos = {c: i for i, c in enumerate(clips[n]["ids"])}
        return np.array([pos[c] for c in ids])

    def pooled(grp, src, ids):
        sts = [(clips[n][src], take(n, ids)) for n in groups[grp] if src in clips[n]]
        return {k: np.sum([st[k][ix] for st, ix in sts], 0) for k in sts[0][0] if k != "errs"}

    def loud_mean(grp, key, ids):
        return np.nanmean([clips[n]["loud"][key][take(n, ids)] for n in groups[grp]], 0)

    def best_src(grp):
        return "event" if "event" in clips[groups[grp][0]] else "curve"
    if pairs:
        md.append("\n## Paired recording-level bootstrap (A − B; 95% CI; one-sided p)\n\n| A | B | metric | A − B | 95% CI | p |\n|---|---|---|---|---|---|")
        for a, b in pairs:
            ids = common_ids(a, b)
            recs = np.array([recording_of(c) for c in ids])
            sa, sb = pooled(a, best_src(a), ids), pooled(b, best_src(b), ids)
            for tol in ("tp10", "tp25", "tp50"):
                obs, ci, p = boot_f1(sa, sb, recs, tol, args.boot)
                md.append(f"| {a} ({best_src(a)}) | {b} ({best_src(b)}) | F1@{tol[2:]} ms | {obs:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {p:.3f} |")
            la, lb = best_src(a) + "_loco", best_src(b) + "_loco"
            if all(la in clips[n] for n in groups[a]) and all(lb in clips[n] for n in groups[b]):
                ca, cb = pooled(a, la, ids), pooled(b, lb, ids)
                for tol in ("tp10", "tp25"):
                    obs, ci, p = boot_f1(ca, cb, recs, tol, args.boot)
                    md.append(f"| {a} | {b} | recording-calibrated F1@{tol[2:]} ms | {obs:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {p:.3f} |")
            for key, lab in (("both_e_l1", "E-L1 (official)"), ("active_acc5", "active acc ±3 dB")):
                xa, xb = loud_mean(a, key, ids), loud_mean(b, key, ids)
                obs, ci, p = boot_mean(xa, xb, recs, args.boot)
                md.append(f"| {a} | {b} | {lab} | {obs:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {p:.3f} |")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    print("\n".join(md))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
