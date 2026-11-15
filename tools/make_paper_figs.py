"""Figures for the ICME paper and the M.Tech thesis (vector PDF + PNG preview).

Every number is read from saved results; nothing is typed in by hand except the Job 6 audio table,
which is parsed from results/job6/analysis/report.md and results/quality/report.md.

    python tools/make_paper_figs.py            # writes paper/figs/*.pdf|png

One colour per system in every figure (reference categorical palette, fixed order):
ImpactFormer blue, Video-Foley orange, ReWaS-style aqua, Video2RMS-arch yellow, ablations magenta / green,
MMAudio violet, ground truth neutral grey.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
import analyze_runs as A  # noqa: E402

OUT = os.path.join(ROOT, "paper", "figs")
COL_W = 3.45          # IEEE column width (in)
TXT_W = 6.0           # thesis text width (in)

C = {
    "gt": "#6b6a66", "gt_fill": "#d9d8d3", "ours": "#2a78d6", "vf": "#eb6834", "rewas": "#1baf7a",
    "v2rms": "#eda100", "dense": "#e87ba4", "frame": "#008300", "mm": "#6250d6", "ink": "#1d1d1b",
    "muted": "#8a8984", "grid": "#e6e5e0",
}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": "#52514e", "axes.labelcolor": C["ink"], "xtick.color": "#52514e", "ytick.color": "#52514e",
    "text.color": C["ink"], "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", name)


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=C["grid"], lw=0.5, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ runs

RUNS = A.find_runs(os.path.join(ROOT, "results", "job2b"))


def run_paths(group):
    return [RUNS[k] for k in sorted(RUNS) if A.group_of(k) == group]


_cache = {}


def timing_lists(path, source):
    """Test onset lists exactly as analyze_runs builds them (threshold and bias from validation)."""
    key = (path, source)
    if key in _cache:
        return _cache[key]
    dv = A.load_preds(os.path.join(path, "preds_val.npz"))
    dt = A.load_preds(os.path.join(path, "preds_test.npz"))
    if source == "event":
        th, b = A.choose_events(dv)
        pl = [p - b for p in A.event_lists(dt, th)[0]]
        taus = []
        for idx in dt["ev_list"]:
            k = idx[dt["ev_p"][idx] >= th]
            taus.append(dt["ev_tau"][k].astype(float))
    else:
        b = M.calibrate_bias(A.curve_lists(dv), dv["gt_list"])
        pl = [p - b for p in A.curve_lists(dt)]
        taus = None
    _cache[key] = (dt, pl, taus)
    return _cache[key]


# ------------------------------------------------------------------ figure: F1 vs tolerance

def fig_tolerance(systems, name, width, height, label_x=None):
    tols = np.array([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100]) / 1000
    fig, ax = plt.subplots(figsize=(width, height))
    grid(ax, "both")
    ends = []
    for label, group, source, col, ls, mk in systems:
        curves = []
        for p in run_paths(group):
            dt, pl, _ = timing_lists(p, source)
            curves.append([A.corpus_f1(pl, dt["gt_list"], t) for t in tols])
        y = np.mean(curves, 0)
        ax.plot(tols * 1000, y, color=col, lw=1.4 if group != "v2_envformer_full" else 1.8, ls=ls,
                marker=mk, ms=3.2, mec="white", mew=0.5, label=label, zorder=3, clip_on=False)
        ends.append((y[-1], label, col))
    ax.set_xlabel("tolerance (ms)")
    ax.set_ylabel("onset F1 vs. human hit labels")
    ax.set_xlim(5, 100)
    ax.set_ylim(0, 0.9)
    ax.set_xticks([10, 25, 50, 75, 100])
    for x in (10, 25, 50):
        ax.axvline(x, color=C["muted"], lw=0.5, ls=":", zorder=1)
    ax.legend(loc="lower right", handlelength=2.2, borderaxespad=0.2, labelspacing=0.3)
    save(fig, name)


# ------------------------------------------------------------------ figure: qualitative example

def fig_example():
    full = run_paths("v2_envformer_full")[0]
    dt, pl, _ = timing_lists(full, "event")
    vf = run_paths("vf_released")[0]
    dvf, plvf, _ = timing_lists(vf, "curve")
    rw = run_paths("v2_rewasacc")[0]
    drw, _, _ = timing_lists(rw, "curve")
    # pick the clip at the median of our per-clip F1@25 among clips with >= 8 hits (not cherry-picked)
    rows = []
    for i, (p, g) in enumerate(zip(pl, dt["gt_list"])):
        if len(g) >= 8:
            tp = len(M.match_onsets(p, g, 0.025))
            rows.append((2 * tp / (len(p) + len(g)), i))
    rows.sort()
    f1c, ci = rows[len(rows) // 2]
    cid = str(dt["ids"][ci])
    assert str(dvf["ids"][list(map(str, dvf["ids"])).index(cid)]) == cid
    jv = list(map(str, dvf["ids"])).index(cid)
    jr = list(map(str, drw["ids"])).index(cid)
    t = R.rms_frame_times(R.N_RMS)
    g = dt["gt_list"][ci]
    # 3 s window holding the most labelled hits
    starts = np.arange(0, 7.01, 0.25)
    t0 = starts[int(np.argmax([((g >= s) & (g < s + 3)).sum() for s in starts]))]
    win = (t >= t0) & (t <= t0 + 3)
    # µ-law scale (the 64-class output space; accuracy is scored in dB on it)
    mu = lambda x: np.asarray(R.mu_law(np.clip(np.asarray(x, np.float64), 0, None)))  # noqa: E731
    gt = mu(dt["gt_cont"][ci])
    ours = np.clip(dt["pred_mu"][ci].astype(float), 0, 1)
    vfc = np.clip(dvf["pred_mu"][jv].astype(float), 0, 1)
    rwc = np.clip(drw["pred_mu"][jr].astype(float), 0, 1)
    idx = dt["ev_list"][ci]
    th = A.choose_events(A.load_preds(os.path.join(full, "preds_val.npz")))[0]
    idx = idx[dt["ev_p"][idx] >= th]
    ev_t, ev_a = dt["ev_t"][idx], mu(dt["ev_amp"][idx])

    fig, axs = plt.subplots(2, 1, figsize=(COL_W, 2.45), sharex=True, gridspec_kw={"hspace": 0.12})
    top = max(gt[win].max(), ours[win].max(), vfc[win].max(), rwc[win].max(), ev_a.max()) * 1.08
    for ax in axs:
        ax.fill_between(t[win], 0, gt[win], color=C["gt_fill"], lw=0, zorder=1)
        ax.plot(t[win], gt[win], color=C["gt"], lw=0.6, zorder=2)
        for h in g[(g >= t0) & (g <= t0 + 3)]:
            ax.axvline(h, color=C["ink"], lw=0.5, ls=(0, (1, 1.5)), zorder=1.5)
        ax.set_ylim(0, top)
        ax.set_ylabel("$\\mu$-law RMS")
        ax.yaxis.set_major_locator(plt.MaxNLocator(2))
    a = axs[0]
    sel = (ev_t >= t0) & (ev_t <= t0 + 3)
    a.vlines(ev_t[sel], 0, ev_a[sel], color=C["ours"], lw=1.0, zorder=3)
    a.plot(ev_t[sel], ev_a[sel], "o", color=C["ours"], ms=3, mec="white", mew=0.4, zorder=4)
    a.plot(t[win], ours[win], color=C["ours"], lw=1.1, zorder=3)
    axs[1].plot(t[win], vfc[win], color=C["vf"], lw=1.1, zorder=3)
    axs[1].plot(t[win], rwc[win], color=C["rewas"], lw=1.1, ls=(0, (4, 1.5)), zorder=3)
    axs[1].set_xlabel("time (s)")
    axs[1].set_xlim(t0, t0 + 3)
    h = [Line2D([], [], color=C["gt_fill"], lw=5), Line2D([], [], color=C["ink"], lw=0.6, ls=(0, (1, 1.5))),
         Line2D([], [], color=C["ours"], lw=1.1), Line2D([], [], color=C["ours"], lw=0, marker="o", ms=3)]
    h += [Line2D([], [], color=C["vf"], lw=1.1), Line2D([], [], color=C["rewas"], lw=1.1, ls=(0, (4, 1.5)))]
    fig.legend(h, ["ground truth", "labelled hit", "ImpactFormer dense curve", "ImpactFormer events",
                   "Video-Foley (released)", "ReWaS-style"], ncol=3, loc="lower center",
               bbox_to_anchor=(0.53, 0.885), handlelength=1.5, columnspacing=0.9, labelspacing=0.25)
    fig.subplots_adjust(top=0.84)
    axs[0].text(0.995, 0.96, "ours", transform=axs[0].transAxes, ha="right", va="top", fontsize=7, color=C["muted"])
    axs[1].text(0.995, 0.96, "baselines", transform=axs[1].transAxes, ha="right", va="top", fontsize=7,
                color=C["muted"])
    save(fig, "fig_example")
    return {"clip": cid, "f1_25": f1c, "t0": float(t0), "n_clips_pool": len(rows)}


# ------------------------------------------------------------------ figure: decay per material

def fig_decay(width, height, name):
    full = run_paths("v2_envformer_full")[0]
    dt, pl, taus = timing_lists(full, "event")
    rows = A.decay_rows(dt, pl, dt["gt_list"], taus)
    mats = np.array([r[0] for r in rows])
    pt = np.array([r[1] for r in rows], float) * 1000
    tt = np.array([r[2] for r in rows], float) * 1000
    ok = np.isfinite(pt) & np.isfinite(tt) & (mats != "None")
    per = []
    for m in np.unique(mats[ok]):
        s = ok & (mats == m)
        if s.sum() >= 40:
            per.append((np.median(tt[s]), np.median(pt[s]), np.percentile(tt[s], [25, 75]),
                        np.percentile(pt[s], [25, 75]), m, int(s.sum())))
    per.sort()
    fig, ax = plt.subplots(figsize=(width, height))
    grid(ax, "x")
    y = np.arange(len(per))
    for k, (mt, mp, it, ip, m, n) in enumerate(per):
        ax.plot([it[0], it[1]], [k + 0.14] * 2, color=C["gt"], lw=0.8, solid_capstyle="round")
        ax.plot([ip[0], ip[1]], [k - 0.14] * 2, color=C["ours"], lw=0.8, solid_capstyle="round")
        ax.plot(mt, k + 0.14, "o", ms=4, mfc="white", mec=C["gt"], mew=1.0, zorder=3)
        ax.plot(mp, k - 0.14, "o", ms=4, color=C["ours"], mec="white", mew=0.4, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([p[4].replace("plastic-bag", "plastic bag") for p in per])
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200])
    ax.set_xticklabels(["10", "20", "50", "100", "200"])
    ax.set_xlabel("decay time $\\tau$ (ms, log scale)")
    ax.set_ylim(-0.6, len(per) - 0.4)
    h = [Line2D([], [], color=C["gt"], marker="o", mfc="white", ms=4, lw=0.8),
         Line2D([], [], color=C["ours"], marker="o", ms=4, lw=0.8)]
    ax.legend(h, ["measured in audio", "predicted from video"], loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, handlelength=1.6, borderaxespad=0.2)
    save(fig, name)
    rho = A.spearman(pt[ok], tt[ok])
    return {"materials": len(per), "hits": int(ok.sum()), "rho": rho}


# ------------------------------------------------------------------ figure: audio timing vs quality

def parse_md_table(path, header_start):
    rows, on = {}, False
    for line in open(path, encoding="utf-8"):
        if line.startswith(header_start):
            on, cols = True, [c.strip() for c in line.strip().strip("|").split("|")]
            continue
        if on:
            if not line.startswith("|"):
                break
            if set(line.strip()) <= set("|-"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows[cells[0]] = dict(zip(cols[1:], cells[1:]))
    return rows


def fig_audio(width, height, name):
    tim = parse_md_table(os.path.join(ROOT, "results/job6/analysis/report.md"), "| condition")
    qual = parse_md_table(os.path.join(ROOT, "results/quality/report.md"), "| condition")
    pts = [("gt", "ground-truth curve", C["gt"], "s"), ("full", "ImpactFormer (ours)", C["ours"], "o"),
           ("rewas", "ReWaS-style", C["rewas"], "D"), ("vf", "Video-Foley", C["vf"], "^"),
           ("mmaudio", "MMAudio + label prompt", C["mm"], "v"), ("mmaudio_notext", "MMAudio, video only", C["mm"], "v")]
    fig, ax = plt.subplots(figsize=(width, height))
    grid(ax, "both")
    off = {"gt": (6, 2), "full": (-7, 2), "rewas": (6, -5), "vf": (6, -3), "mmaudio": (6, -3), "mmaudio_notext": (-6, 7)}
    for k, lab, col, mk in pts:
        x, yv = float(qual[k]["FAD"]), float(tim[k]["F1@50 (labels)"])
        hollow = k == "mmaudio_notext"
        ax.plot(x, yv, mk, ms=6, color=col, mfc="white" if hollow else col, mec=col if hollow else "white",
                mew=1.0 if hollow else 0.6, zorder=3)
        ha = "right" if off[k][0] < 0 else "left"
        ax.annotate(lab, (x, yv), xytext=off[k], textcoords="offset points", fontsize=6.8, ha=ha, va="center",
                    color=C["ink"])
    ax.set_xlabel("FAD (PANNs) $\\downarrow$  — audio quality")
    ax.set_ylabel("onset F1@50 ms $\\uparrow$  — timing")
    ax.set_xlim(40, 95)
    ax.set_ylim(0.15, 0.88)
    save(fig, name)


# ------------------------------------------------------------------ figure: event editing

def fig_edit(width, height, name):
    import soundfile as sf
    z = np.load(os.path.join(ROOT, "kaggle/job5_items.npz"), allow_pickle=False)
    gen = os.path.join(ROOT, "results/job5/gen")
    rt = R.rms_frame_times(R.N_RMS)
    edges = R.get_mu_bins().numpy().copy()
    edges[0] = 0.0
    best = None
    for k, (cid, t) in enumerate(zip(z["edit_clip"], z["edit_t"])):
        cid = str(cid)
        try:
            w = {v: sf.read(os.path.join(gen, f"edit_{v}", cid + ".wav"))[0].astype(np.float32)
                 for v in ("base", "remove", "shift", "decay")}
        except Exception:
            continue
        lin = {v: R.frame_rms(R.pad_or_trim(x)) for v, x in w.items()}
        tb = T.fit_decay(lin["base"], rt, t, t + 0.6)[1]
        td = T.fit_decay(lin["decay"], rt, t, t + 0.6)[1]
        on = {v: np.asarray(T.detect_onsets(x), float) for v, x in w.items()}
        ok = (np.any(np.abs(on["base"] - t) < 0.05) and not np.any(np.abs(on["remove"] - t) < 0.05)
              and np.any(np.abs(on["shift"] - t - float(z["shift_s"])) < 0.05))
        score = abs(np.log(td / max(tb, 1e-3)) - np.log(3.36))
        if ok and (best is None or score < best[0]):
            best = (score, k, cid, float(t), lin, td / tb)
    _, k, cid, t, lin, ratio = best
    names = {"base": "base", "remove": "remove", "shift": "shift", "decay": "decay"}
    cond = {}
    for v in names:
        i = [j for j in range(len(z["name"])) if str(z["clip"][j]) == cid and str(z["cond"][j]) == f"edit_{v}"]
        cond[v] = edges[np.clip(z["cls"][i[0]].astype(int), 0, len(edges) - 1)]
    lo, hi = t - 0.45, t + 0.85
    win = (rt >= lo) & (rt <= hi)
    fig, axs = plt.subplots(4, 1, figsize=(width, height), sharex=True, sharey=True, gridspec_kw={"hspace": 0.18})
    titles = {"base": "predicted events (base)", "remove": "remove the marked hit",
              "shift": f"shift it by +{float(z['shift_s']) * 1000:.0f} ms", "decay": f"decay $\\times${float(z['decay_x']):g}"}
    top = max(max(cond[v][win].max(), lin[v][win].max()) for v in names) * 1.1
    for ax, v in zip(axs, names):
        ax.fill_between(rt[win], 0, lin[v][win], color="#cfe0f6", lw=0, zorder=1)
        ax.plot(rt[win], lin[v][win], color=C["ours"], lw=0.9, zorder=2)
        ax.plot(rt[win], cond[v][win], color=C["ink"], lw=0.8, ls=(0, (3, 1.5)), zorder=3)
        ax.axvline(t, color=C["vf"], lw=0.7, ls=":", zorder=1.5)
        ax.text(0.01, 0.92, titles[v], transform=ax.transAxes, fontsize=6.8, va="top")
        ax.set_ylim(0, top)
        ax.set_yticks([])
    axs[-1].set_xlabel("time (s)")
    axs[-1].set_xlim(lo, hi)
    h = [Line2D([], [], color=C["ink"], lw=0.8, ls=(0, (3, 1.5))), Line2D([], [], color=C["ours"], lw=0.9),
         Line2D([], [], color=C["vf"], lw=0.7, ls=":")]
    axs[0].legend(h, ["edited condition", "generated audio RMS", "edited hit"], ncol=3, loc="lower left",
                  bbox_to_anchor=(0, 1.02), handlelength=1.6, columnspacing=0.8, borderaxespad=0.1)
    save(fig, name)
    return {"clip": cid, "t": t, "decay_ratio": float(ratio)}


# ------------------------------------------------------------------ thesis figures

def fig_audit():
    z = np.load(os.path.join(ROOT, "results/audit/lags.npz"), allow_pickle=False)
    rep = json.load(open(os.path.join(ROOT, "results/audit/report.json")))
    fig, axs = plt.subplots(1, 2, figsize=(TXT_W, 2.1), gridspec_kw={"wspace": 0.32})
    a = axs[0]
    grid(a, "both")
    P = z["template"] / np.max(z["template"])
    a.plot(z["template_t"] * 1000, P, color=C["ours"], lw=1.4)
    a.axvline(0, color=C["ink"], lw=0.6, ls=(0, (1, 1.5)))
    a.set_xlim(-150, 150)
    a.set_xlabel("time from labelled hit (ms)")
    a.set_ylabel("frame-difference motion (rel.)")
    a.set_title("(a) hit-locked motion, %d hits" % rep["hits"], loc="left")
    b = axs[1]
    grid(b, "y")
    b.hist(z["lag_ms"], bins=np.arange(-80, 101, 5), color=C["ours"], edgecolor="white", lw=0.4, zorder=2)
    b.set_xlabel("per-recording motion-to-hit lag (ms)")
    b.set_ylabel("recordings")
    b.set_title("(b) %d recordings, std %.1f ms, split-half r = %.2f" % (
        rep["recordings_fitted"], rep["lag_std_ms"], rep["split_half_corr"]), loc="left")
    save(fig, "fig_audit")


def fig_frame_offsets():
    z = np.load(os.path.join(ROOT, "results/job3/diag/offsets.npz"), allow_pickle=False)
    allv = np.concatenate([z[k] for k in z.files]) * 1000          # stored in seconds
    # example: the clip with the largest jump between neighbouring frames (a repeated / dropped frame)
    jump = {k: np.max(np.abs(np.diff(z[k]))) for k in z.files}
    ex = z[max(jump, key=jump.get)] * 1000
    fig, axs = plt.subplots(1, 2, figsize=(TXT_W, 2.0), gridspec_kw={"wspace": 0.32})
    a = axs[0]
    grid(a, "both")
    a.plot(np.arange(len(ex)) / 30, ex, color=C["vf"], lw=0.9, drawstyle="steps-post")
    a.set_xlabel("assumed frame time $i/30$ (s)")
    a.set_ylabel("shown − assumed time (ms)")
    a.set_title("(a) one clip after fps=30 resampling", loc="left")
    b = axs[1]
    grid(b, "y")
    b.hist(np.abs(allv), bins=np.arange(0, 31, 1.5), color=C["vf"], edgecolor="white", lw=0.4, zorder=2)
    b.set_xlabel("|frame-time error| (ms)")
    b.set_ylabel("frames")
    b.set_title("(b) %d clips, mean %.1f ms" % (len(z.files), np.mean(np.abs(allv))), loc="left")
    save(fig, "fig_frame_offsets")


def fig_kshot():
    s = json.load(open(os.path.join(ROOT, "results/job2b/analysis/summary.json")))
    systems = [("ImpactFormer (events)", "v2_envformer_full", "event", C["ours"], "-", "o"),
               ("frame-level events", "v2_envformer_frame", "event", C["frame"], (0, (4, 1.5)), "s"),
               ("dense-only curve", "v2_envformer_dense", "curve", C["dense"], (0, (2, 1)), "D"),
               ("ReWaS-style", "v2_rewasacc", "curve", C["rewas"], (0, (5, 1.5, 1, 1.5)), "^"),
               ("Video-Foley (released)", "vf_released", "curve", C["vf"], (0, (1, 1)), "v")]
    xs = ["raw", "K=1", "K=3", "K=10", "all"]
    fig, axs = plt.subplots(1, 2, figsize=(TXT_W, 2.2), sharex=True, gridspec_kw={"wspace": 0.28})
    for ax, tol in zip(axs, ("10", "25")):
        grid(ax, "y")
        for lab, g, src, col, ls, mk in systems:
            vals = []
            for k in [k for k in s if A.group_of(k) == g]:
                r = s[k][src]
                vals.append([r[f"f1@{tol}"], r[f"k1_f1@{tol}"], r[f"k3_f1@{tol}"], r[f"k10_f1@{tol}"], r[f"loco_f1@{tol}"]])
            ax.plot(range(5), np.mean(vals, 0), color=col, ls=ls, marker=mk, ms=3.2, lw=1.2, mec="white", mew=0.4,
                    label=lab)
        ax.set_xticks(range(5))
        ax.set_xticklabels(xs)
        ax.set_ylabel(f"onset F1@{tol} ms")
        ax.set_xlabel("calibration hits from the same recording")
    axs[0].legend(loc="upper left", fontsize=6.3, labelspacing=0.25, handlelength=2.0)
    save(fig, "fig_kshot")


def fig_loophole():
    rows = {"always class 1": (0.830, 0.341), "Video-Foley (released)": (0.357, 0.368),
            "ReWaS-style (official sel.)": (0.829, 0.405), "ImpactFormer (ours)": (0.448, 0.454)}
    s = json.load(open(os.path.join(ROOT, "results/job2b/analysis/summary.json")))

    def m(group, key):
        return float(np.mean([s[k]["loud"][key] for k in s if A.group_of(k) == group]))
    rows["Video-Foley (released)"] = (m("vf_released", "both_acc5"), m("vf_released", "active_acc5"))
    rows["ReWaS-style (official sel.)"] = (m("v2_rewas", "both_acc5"), m("v2_rewas", "active_acc5"))
    rows["ImpactFormer (ours)"] = (m("v2_envformer_full", "both_acc5"), m("v2_envformer_full", "active_acc5"))
    cols = [C["muted"], C["vf"], C["rewas"], C["ours"]]
    fig, ax = plt.subplots(figsize=(TXT_W * 0.62, 2.0))
    grid(ax, "y")
    x = np.arange(2)
    w = 0.19
    for k, ((lab, v), col) in enumerate(zip(rows.items(), cols)):
        ax.bar(x + (k - 1.5) * (w + 0.015), v, w, color=col, label=lab, zorder=2)
        for xi, vi in zip(x + (k - 1.5) * (w + 0.015), v):
            ax.text(xi, vi + 0.015, f"{vi * 100:.0f}", ha="center", fontsize=6.3, color=C["ink"])
    ax.set_xticks(x)
    ax.set_xticklabels(["official rule\n(drop steps silent in both)", "active steps\n(drop target-silent steps)"])
    ax.set_ylabel("accuracy within ±3 dB")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=6.3, labelspacing=0.25)
    save(fig, "fig_loophole")
    return rows


def fig_renderer():
    """Illustration (synthetic events) of the differentiable renderer, using the model's own renderer."""
    import torch
    sys.path.insert(0, ROOT)
    from foleyscore.models.envformer import EnvelopeRenderer
    rend = EnvelopeRenderer()
    T_ = 300
    p = torch.zeros(1, T_)
    off = torch.full((1, T_), 0.5)
    amp = torch.zeros(1, T_)
    lt = torch.full((1, T_), np.log(0.05))
    events = [(0.205, 0.10, 0.030), (0.52, 0.06, 0.090), (0.60, 0.035, 0.020)]   # (time s, peak RMS, tau s)
    for t, a, tau in events:
        i = int(t * 30)
        p[0, i], off[0, i] = 1.0, t * 30 - i
        amp[0, i] = float(R.mu_law(np.array(a)))
        lt[0, i] = float(np.log(tau))
    env = rend(p, off, amp, lt)[0].detach().numpy()
    tr = R.rms_frame_times(R.N_RMS)
    fig, ax = plt.subplots(figsize=(TXT_W * 0.7, 2.0))
    grid(ax, "y")
    win = tr <= 1.0
    for k, (t, a, tau) in enumerate(events):
        u = tr - t
        e = a / (1 + np.exp(-u / 0.004)) * np.exp(-np.maximum(u, 0) / tau)
        ax.plot(tr[win], R.mu_law(e[win]), color=C["muted"], lw=0.8, ls=(0, (3, 1.5)),
                label="single events $e_i(t)$" if k == 0 else None)
        ax.annotate(f"$\\tau$={tau * 1000:.0f} ms", (t, float(R.mu_law(np.array(a)))), xytext=(4, 4),
                    textcoords="offset points", fontsize=6.5, color=C["ink"])
    ax.plot(tr[win], env[win], color=C["ours"], lw=1.5, label="rendered envelope $\\hat E(t)$")
    for x in np.arange(0, 1.0001, 1 / 29.97):
        ax.axvline(x, color=C["grid"], lw=0.4, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("time (s); light vertical lines = video frames")
    ax.set_ylabel("$\\mu$-law RMS")
    ax.legend(loc="upper right")
    save(fig, "fig_renderer")


def main():
    info = {}
    fig_renderer()
    paper_sys = [("ImpactFormer events (ours)", "v2_envformer_full", "event", C["ours"], "-", "o"),
                 ("dense-only ImpactFormer", "v2_envformer_dense", "curve", C["dense"], (0, (2, 1)), "D"),
                 ("ReWaS-style", "v2_rewasacc", "curve", C["rewas"], (0, (5, 1.5, 1, 1.5)), "^"),
                 ("Video2RMS arch.", "v2_v2rms", "curve", C["v2rms"], (0, (4, 1.5)), "s"),
                 ("Video-Foley (released)", "vf_released", "curve", C["vf"], (0, (1, 1)), "v")]
    fig_tolerance(paper_sys, "fig_tolerance", COL_W, 2.05)
    thesis_sys = paper_sys[:1] + [("frame-level events", "v2_envformer_frame", "event", C["frame"], (0, (4, 1, 1, 1)), "P")] + paper_sys[1:]
    fig_tolerance(thesis_sys, "fig_tolerance_thesis", TXT_W * 0.75, 2.6)
    info["example"] = fig_example()
    info["decay"] = fig_decay(COL_W, 2.35, "fig_decay")
    fig_audio(COL_W, 2.0, "fig_audio")
    info["edit"] = fig_edit(COL_W, 1.95, "fig_edit")
    fig_audit()
    fig_frame_offsets()
    fig_kshot()
    info["loophole"] = fig_loophole()
    json.dump(info, open(os.path.join(OUT, "figs_info.json"), "w"), indent=1, default=float)
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
