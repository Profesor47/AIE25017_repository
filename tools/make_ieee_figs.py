"""Figures for the extended IEEE paper (paper_final/figs).

    python tools/make_ieee_figs.py dataset            # Greatest Hits frames + label counts
    python tools/make_ieee_figs.py teaser [clip_id]   # frames around a hit + hit lanes of generated audio
    python tools/make_ieee_figs.py perclip            # per-clip F1@50 of generated audio
    python tools/make_ieee_figs.py hitavg             # Fig. 5: envelope averaged over all test hits
    python tools/make_ieee_figs.py candidates         # list clips suitable for the teaser

Inputs: Greatest Hits videos and *_times.txt (Dataset/dataset-20gb/vis-data-256), the generated
audio of Jobs 5/6 (results/), the human hit labels stored with the test predictions, and the
per-clip report of Job 6 (results/job6/analysis/report.json).
"""
import collections
import glob
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
from foleyscore.data.greatest_hits import parse_times  # noqa: E402

VID = os.path.join(ROOT, "Dataset/dataset-20gb/vis-data-256")
OUT = os.path.join(ROOT, "paper_final/figs")
PREDS = os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_novote_s0/preds_test.npz")
REPORT = os.path.join(ROOT, "results/job6/analysis/report.json")
GEN = {"gt": "results/job5/gen/gt", "full": "results/job6/results_gen6a/gen/full",
       "rewas": "results/job6/results_gen6a/gen/rewas", "vf": "results/job5/gen/vf",
       "mmaudio": "results/job6/results_mm/gen/mmaudio"}
NAME = {"gt": "ground-truth env.", "full": "ImpactFormer", "rewas": "ReWaS-style",
        "vf": "Video-Foley", "mmaudio": "MMAudio"}
COL = {"gt": "#8a8a8a", "full": "#2b6fd6", "rewas": "#1e9e74", "vf": "#e0632f",
       "mmaudio": "#6a4cc9", "label": "#c4860a"}
TOL = 0.05

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def frame_at(path, t, h=256):
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
           "-vf", f"scale=-2:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    w = len(raw) // (h * 3)
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3)


def native_frames(path, t0, t1):
    """All native frames whose timestamp lies in [t0, t1], with their true timestamps."""
    cmd = [ffmpeg(), "-v", "info", "-ss", f"{max(t0 - 2, 0):.3f}", "-copyts", "-i", path,
           "-vf", f"select='between(t,{t0:.4f},{t1:.4f})',showinfo", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.run(cmd, capture_output=True, check=True)
    ts = [float(ln.split("pts_time:")[1].split()[0]) for ln in p.stderr.decode(errors="ignore").splitlines()
          if "pts_time:" in ln]
    n = len(ts)
    h = 256
    w = len(p.stdout) // (n * h * 3)
    return np.frombuffer(p.stdout, np.uint8).reshape(n, h, w, 3), np.array(ts)


def real_audio(cid):
    rec, k = cid.rsplit("_", 1)
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{int(k) * 10:.3f}", "-t", "10.000", "-i",
           os.path.join(VID, rec + "_denoised.mp4"), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()


def labels():
    z = np.load(PREDS)
    ids = [str(c) for c in z["ids"]]
    lab = {c: [] for c in ids}
    for t, c in zip(z["gt_onsets"], z["gt_clip"]):
        lab[ids[int(c)]].append(float(t))
    return {c: np.sort(np.array(v)) for c, v in lab.items()}


def gen_onsets(cond, cid):
    wav, sr = sf.read(os.path.join(ROOT, GEN[cond], cid + ".wav"))
    if wav.ndim > 1:
        wav = wav.mean(1)
    assert sr == 16000, sr
    return np.asarray(T.detect_onsets(wav.astype(np.float32)), float)


def f1(on, gt):
    tp = len(M.match_onsets(on, gt, TOL))
    return 2 * tp / max(len(on) + len(gt), 1)


def per_clip_f1():
    pc = json.load(open(REPORT))["per_clip"]
    return {c: {k: 2 * v["tp50"] / max(v["n_on"] + v["n_gt"], 1) for k, v in pc[c].items()}
            for c in ("gt", "full", "rewas", "vf", "mmaudio")}


# ------------------------------------------------------------------------------------- dataset
def fig_dataset():
    rows = {}
    for f in sorted(glob.glob(os.path.join(VID, "*_times.txt"))):
        rows[os.path.basename(f)[:-len("_times.txt")]] = parse_times(f)
    lab = [r for rr in rows.values() for r in rr if r[1] != "None"]
    cnt = collections.Counter(r[1] for r in lab)
    act = collections.Counter(r[2] for r in lab)
    print(f"{len(rows)} recordings, {len(lab)} labelled actions, {len(cnt)} materials, actions {dict(act)}")

    # recordings with many hits whose frame shows the struck object clearly (checked by eye)
    CLEAR_VIEW = {"metal": "2015-09-18-04-36-35-994", "glass": "2015-03-20-02-33-10",
                  "paper": "2015-03-28-18-21-03"}
    show = ["metal", "wood", "ceramic", "glass", "water", "plastic", "rock", "dirt",
            "grass", "leaf", "cloth", "paper"]
    used, tiles = set(), []
    for m in show:
        best = sorted(((sum(1 for r in rr if r[1] == m and r[2] == "hit"), rec) for rec, rr in rows.items()
                       if rec not in used and os.path.exists(os.path.join(VID, rec + "_denoised.mp4"))),
                      reverse=True)[0][1]
        best = CLEAR_VIEW.get(m, best)
        used.add(best)
        hits = [r[0] for r in rows[best] if r[1] == m and r[2] == "hit"]
        img = frame_at(os.path.join(VID, best + "_denoised.mp4"), hits[len(hits) // 2] - 0.1)
        tiles.append((m, img))

    th, tw, gap = 256, 341, 6                      # 4:3 tiles in one mosaic, white gaps
    H, W = 3 * th + 2 * gap, 4 * tw + 3 * gap
    mosaic = np.full((H, W, 3), 255, np.uint8)
    for i, (m, img) in enumerate(tiles):
        h, w = img.shape[:2]
        x0 = max((w - tw) // 2, 0)
        r, c = divmod(i, 4)
        mosaic[r * (th + gap):r * (th + gap) + th, c * (tw + gap):c * (tw + gap) + tw] = img[:th, x0:x0 + tw]
    fig = plt.figure(figsize=(7.16, 2.3))
    fh = 0.94
    fw = fh * 2.3 * W / H / 7.16
    ax = fig.add_axes([0.0, 0.03, fw, fh])
    ax.imshow(mosaic)
    ax.set_axis_off()
    for i, (m, _) in enumerate(tiles):
        r, c = divmod(i, 4)
        ax.text(c * (tw + gap) + 10, r * (th + gap) + th - 12, m, color="white", fontsize=7.5, va="bottom",
                bbox=dict(facecolor="black", alpha=0.55, pad=1.2, edgecolor="none"))
    ax = fig.add_axes([fw + 0.085, 0.17, 0.99 - fw - 0.085, 0.72])
    mats = [m for m, _ in cnt.most_common()][::-1]
    ax.barh(range(len(mats)), [cnt[m] for m in mats], color=COL["full"], height=0.72)
    ax.set_yticks(range(len(mats)))
    ax.set_yticklabels([m.replace("-", " ") for m in mats], fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_xlabel("labelled actions", fontsize=7)
    ax.set_ylim(-0.6, len(mats) - 0.4)
    ax.set_title(f"{len(rows)} recordings, {len(lab):,} actions with a material label", fontsize=7.5)
    save(fig, "fig_dataset")


# ------------------------------------------------------------------------------------- teaser
def candidates():
    pc, lab = per_clip_f1(), labels()
    rows = []
    for cid in pc["full"]:
        n = len(lab.get(cid, []))
        s = {k: pc[k][cid] for k in pc}
        if 9 <= n <= 16 and s["gt"] >= 0.85 and s["full"] >= 0.7 and s["vf"] <= 0.5 and s["mmaudio"] <= 0.3:
            rows.append((s["full"] - max(s["vf"], s["mmaudio"]), cid, n, s))
    for d, cid, n, s in sorted(rows, reverse=True)[:25]:
        print(cid, n, " ".join(f"{k}={v:.2f}" for k, v in s.items()))


def fig_teaser(cid):
    lab = labels()[cid]
    rec, k = cid.rsplit("_", 1)
    start = int(k) * 10
    path = os.path.join(VID, rec + "_denoised.mp4")
    real = real_audio(cid)
    env = R.frame_rms(R.pad_or_trim(real))
    env_t = np.arange(len(env)) * R.RMS_HOP / R.SR
    conds = ["full", "vf", "mmaudio"]
    ons = {c: gen_onsets(c, cid) for c in conds}

    # the labelled hit shown in the frames: isolated hit with clear motion, near the middle
    gaps = np.minimum(np.diff(lab, prepend=-9), np.diff(lab, append=99))
    cand = [i for i in range(len(lab)) if gaps[i] > 0.4 and 1.5 < lab[i] < 8.5]
    hi = cand[len(cand) // 2] if cand else len(lab) // 2
    if len(sys.argv) > 3:
        hi = int(sys.argv[3])
    th = lab[hi]
    frames, ts = native_frames(path, start + th - 0.125, start + th + 0.07)
    ts = ts - start - th
    sel = np.argsort(np.abs(ts + 0.05))[:6]
    sel = np.sort(sel)
    last_before = max(i for i in sel if ts[i] < 0)

    fig = plt.figure(figsize=(7.16, 2.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.55], hspace=0.22, left=0.105, right=0.955,
                          top=0.95, bottom=0.145)
    top = gs[0].subgridspec(1, 6, wspace=0.05)
    for j, i in enumerate(sel):
        ax = fig.add_subplot(top[j])
        img = frames[i]
        h, w = img.shape[:2]
        tw = int(h * 4 / 3)
        x0 = min(max(w - tw - 15, 0), 100)            # keep the stick tip and the struck mug
        ax.imshow(img[:, x0:x0 + tw])
        ax.set_xticks([])
        ax.set_yticks([])
        hot = i == last_before
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(COL["label"] if hot else "#bbbbbb")
            s.set_linewidth(2.2 if hot else 0.6)
        ax.set_title(f"{ts[i] * 1000:+.0f} ms".replace("-", "−"), fontsize=7.5, pad=2,
                     color=COL["label"] if hot else "black", fontweight="bold" if hot else "normal")

    ax = fig.add_subplot(gs[1])
    lanes = ["real loudness", "hit labels"] + [NAME[c] for c in conds]
    nl = len(lanes)
    y = {name: nl - 1 - i for i, name in enumerate(lanes)}
    for name in lanes[1:]:
        ax.add_patch(Rectangle((0, y[name] - 0.38), 10, 0.76, color="#f1f0ec", lw=0, zorder=0))
    e = env / env.max()
    ax.fill_between(env_t, y["real loudness"] - 0.4, y["real loudness"] - 0.4 + 0.85 * e, color="#d9d7d0", lw=0)
    ax.plot(env_t, y["real loudness"] - 0.4 + 0.85 * e, color="#555555", lw=0.6)
    for t in lab:
        ax.plot([t, t], [y["hit labels"] - 0.3, y["hit labels"] + 0.3], color=COL["label"], lw=1.6)
        ax.axvline(t, color=COL["label"], lw=0.4, alpha=0.45, zorder=0.5)
    ax.add_patch(Rectangle((th - 0.09, -0.5), 0.18, nl, color=COL["label"], alpha=0.13, lw=0, zorder=0.6))
    for c in conds:
        on = ons[c]
        mt = M.match_onsets(on, lab, TOL)
        hit = set(mt[:, 0].tolist()) if len(mt) else set()
        for i, t in enumerate(on):
            if 0 <= t <= 10:
                if i in hit:
                    ax.plot([t, t], [y[NAME[c]] - 0.3, y[NAME[c]] + 0.3], color=COL[c], lw=1.6)
                else:
                    ax.plot([t, t], [y[NAME[c]] - 0.13, y[NAME[c]] + 0.13], color=COL[c], lw=1.0, alpha=0.55)
        ax.text(10.12, y[NAME[c]], f"{f1(on, lab):.2f}", color=COL[c], va="center", fontsize=8)
        print(c, f"F1@50={f1(on, lab):.3f}", len(on), "onsets")
    ax.set_yticks([y[n] for n in lanes])
    ax.set_yticklabels(lanes)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, nl - 0.45)
    ax.set_xlabel("time in the test clip (s)")
    ax.text(10.12, y["hit labels"], "F1", va="center", fontsize=8)
    print(f"teaser {cid}: hit {hi} at {th:.3f}s, {len(lab)} labels, frames at", np.round(ts[sel] * 1000))
    save(fig, "fig_teaser")


# ------------------------------------------------------------------------------------- per clip
def fig_perclip():
    pc = per_clip_f1()
    order = ["gt", "full", "rewas", "vf", "mmaudio"]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.45, 1.85))
    for j, c in enumerate(order):
        v = np.array(list(pc[c].values()))
        yy = len(order) - 1 - j
        ax.scatter(v, yy + rng.uniform(-0.22, 0.22, len(v)), s=3, color=COL[c], alpha=0.45, lw=0)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [yy, yy], color="black", lw=1.6)
        ax.plot([med, med], [yy - 0.28, yy + 0.28], color="black", lw=1.6)
        print(f"{c}: median {med:.3f}, IQR {q1:.3f}-{q3:.3f}, n={len(v)}")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAME[c] for c in order[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color="#e3e3e3", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("F1 within 50 ms of the generated audio, per test clip")
    full, vf, mm = (np.array([pc[c][k] for k in pc["full"]]) for c in ("full", "vf", "mmaudio"))
    print(f"full > vf on {np.mean(full > vf):.3f}, ties {np.mean(full == vf):.3f}; full > mm {np.mean(full > mm):.3f}")
    fig.tight_layout(pad=0.2)
    save(fig, "fig_perclip")



# ------------------------------------------------------------------- hit-averaged envelope (Fig. 5)
def fig_hitavg():
    """Envelope averaged around every labelled test hit, and the onset-error distribution.

    No clip is selected. ImpactFormer (final model) and ReWaS-style use all three seeds; Video-Foley's
    released model is a single run. Onsets: ImpactFormer events, peaks of the curve for the baselines,
    each with the threshold and time bias chosen on validation (as in Table I)."""
    import make_paper_figs as P
    t = R.rms_frame_times(R.N_RMS)
    off = np.arange(-0.15, 0.2501, 0.004)
    mu = lambda x: np.asarray(R.mu_law(np.clip(np.asarray(x, np.float64), 0, None)))  # noqa: E731
    res, gt, n_hits = {}, None, 0
    for key, group, source in [("ours", "v2_envformer_full", "event"), ("rewas", "v2_rewasacc", "curve"),
                               ("vf", "vf_released", "curve")]:
        curves, errs = [], []
        for path in P.run_paths(group):
            dt, pl, _ = P.timing_lists(path, source)
            rows, grows = [], []
            for tt, c in zip(dt["gt_onsets"], dt["gt_clip"]):
                if tt + off[0] < t[0] or tt + off[-1] > t[-1]:
                    continue
                c = int(c)
                rows.append(np.interp(tt + off, t, np.clip(dt["pred_mu"][c].astype(float), 0, 1)))
                if gt is None:
                    grows.append(np.interp(tt + off, t, mu(dt["gt_cont"][c])))
            if gt is None:
                gt, n_hits = np.mean(grows, 0), len(grows)
            curves.append(np.mean(rows, 0))
            for pr, g in zip(pl, dt["gt_list"]):
                pr, g = np.asarray(pr), np.asarray(g)
                m = M.match_onsets(pr, g, 0.1)
                if len(m):
                    errs.extend((pr[m[:, 0]] - g[m[:, 1]]).tolist())
        res[key] = (np.mean(curves, 0), np.array(errs) * 1000)
        cv, e = res[key]
        print(f"{key:6s} runs={len(curves)} peak {cv.max():.3f} at {off[cv.argmax()] * 1000:+.0f} ms, "
              f"half-height width {np.sum(cv >= 0.5 * cv.max()) * 4} ms, matched {len(e)}, "
              f"|err| median {np.median(np.abs(e)):.1f} ms, within 10 ms {np.mean(np.abs(e) <= 10):.3f}")
    print(f"gt     hits={n_hits} peak {gt.max():.3f} at {off[gt.argmax()] * 1000:+.0f} ms, "
          f"half-height width {np.sum(gt >= 0.5 * gt.max()) * 4} ms")

    plt_, C = P.plt, P.C
    x = off * 1000
    fig, axs = plt_.subplots(2, 1, figsize=(P.COL_W, 2.75),
                             gridspec_kw={"hspace": 0.62, "height_ratios": [1.15, 1]})
    a = axs[0]
    P.grid(a, "both")
    a.fill_between(x, 0, gt, color=C["gt_fill"], lw=0, zorder=1)
    a.plot(x, gt, color=C["gt"], lw=0.7, zorder=2, label="ground truth")
    a.plot(x, res["ours"][0], color=C["ours"], lw=1.6, zorder=4, label="ImpactFormer (ours)")
    a.plot(x, res["rewas"][0], color=C["rewas"], lw=1.2, ls=(0, (4, 1.5)), zorder=3, label="ReWaS-style")
    a.plot(x, res["vf"][0], color=C["vf"], lw=1.2, zorder=3, label="Video-Foley (released)")
    a.axvline(0, color=C["ink"], lw=0.5, ls=(0, (1, 1.5)), zorder=1.5)
    a.set_xlim(x[0], x[-1])
    a.set_ylim(0, None)
    a.set_xlabel("time relative to the labelled hit (ms)", labelpad=1)
    a.set_ylabel(r"mean $\mu$-law RMS")
    a.yaxis.set_major_locator(plt_.MaxNLocator(3))
    a.set_title("(a) envelope averaged over all test hits", loc="left", fontsize=7.5, pad=3)
    a.legend(loc="upper right", handlelength=1.8, labelspacing=0.25, borderaxespad=0.1)
    b = axs[1]
    P.grid(b, "both")
    bins = np.arange(-60, 60.1, 4)
    for key, ls, lw in [("vf", "-", 1.1), ("rewas", (0, (4, 1.5)), 1.1), ("ours", "-", 1.6)]:
        e = res[key][1]
        h, _ = np.histogram(e, bins=bins)
        b.step(bins[:-1], h / len(e) / 4 * 100, where="post", color=C[key], lw=lw, ls=ls)
    b.axvline(0, color=C["ink"], lw=0.5, ls=(0, (1, 1.5)))
    b.axvspan(-10, 10, color=C["grid"], zorder=0)
    b.set_xlim(-60, 60)
    b.set_ylim(0, None)
    b.set_xlabel("onset error, predicted minus labelled (ms)", labelpad=1)
    b.set_ylabel("% per ms")
    b.yaxis.set_major_locator(plt_.MaxNLocator(3))
    b.set_title("(b) timing error of matched onsets", loc="left", fontsize=7.5, pad=3)
    P.OUT = OUT
    P.save(fig, "fig_hitavg")

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".pdf"))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "dataset":
        fig_dataset()
    elif what == "candidates":
        candidates()
    elif what == "teaser":
        fig_teaser(sys.argv[2])
    elif what == "perclip":
        fig_perclip()
    elif what == "hitavg":
        fig_hitavg()
