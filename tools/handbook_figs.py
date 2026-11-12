"""Figures for docs/FoleyScore_Project_Handbook.docx (run: python tools/handbook_figs.py).

Writes PNGs to docs/handbook_figs/. The real-clip figure needs the local Greatest Hits
copy (Dataset/dataset-20gb/vis-data-256)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
from foleyscore.data import greatest_hits as GH  # noqa: E402
from foleyscore.models.envformer import EnvelopeRenderer, EnvFormer  # noqa: E402
from foleyscore.models.video2rms import Video2RMS, Video2RMSStreams  # noqa: E402

OUT = os.path.join(ROOT, "docs", "handbook_figs")
os.makedirs(OUT, exist_ok=True)
GH_DIR = os.path.join(ROOT, "Dataset", "dataset-20gb", "vis-data-256")

# reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e34948"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
FROZEN_FILL, OURS_FILL, FREE_FILL, OUT_FILL = "#ecebe7", "#dbe8f9", "#ffffff", "#fdeee6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
facts = {}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ diagram helpers
def box(ax, x, y, w, h, text, kind="ours", size=8.2, weight="normal"):
    fill, edge, ls = {"frozen": (FROZEN_FILL, MUTED, "-"), "ours": (OURS_FILL, BLUE, "-"),
                      "free": (FREE_FILL, BLUE, "--"), "out": (OUT_FILL, ORANGE, "-"),
                      "plain": ("#ffffff", MUTED, "-"), "vf": ("#f6f1e3", YELLOW, "-")}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fill, ec=edge, lw=1.1, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            weight=weight, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color=INK2, ls="-", text=None, tx=0, ty=0, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.0,
                                 color=color, ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, fontsize=7.2, color=INK2, ha="left", va="center")


def canvas(w_in, h_in, W, H):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def legend_row(ax, x, y, items, xs, size=7.5):
    """items: (kind, label); xs: x position of each item (explicit, so labels never collide)."""
    for (kind, label), xi in zip(items, xs):
        box(ax, x + xi, y, 3.2, 2.2, "", kind)
        ax.text(x + xi + 4.3, y + 1.1, label, fontsize=size, va="center", color=INK2)


# ------------------------------------------------------------------ F1 system overview
def fig_overview():
    fig, ax = canvas(7.4, 3.3, 112, 50)
    y, h = 22, 15
    s = 7.3
    box(ax, 0.5, y, 13, h, "Silent\nvideo\n10 s,\n29.97 fps\n300 frames", "plain", size=s)
    box(ax, 17, y, 18, h, "Frozen\nfeature extractors\nSynchformer,\nDINOv2, frame\ndifference", "frozen", size=s)
    box(ax, 39, y, 18, h, "EnvFormer\n(ours)\n13.5 M trainable\nweights", "ours", size=s, weight="bold")
    box(ax, 61, y, 20, h, "Loudness curve\n125 values per s\n+ event list\n(time, peak, decay)", "out", size=s)
    box(ax, 85, y, 16, h, "RMS-\nControlNet\n+ AudioLDM\n(Video-Foley,\nreleased)", "vf", size=s)
    box(ax, 104.5, y, 7, h, "Sound\n16 kHz", "plain", size=s)
    for x1, x2 in [(13.5, 17), (35, 39), (57, 61), (81, 85), (101, 104.5)]:
        arrow(ax, x1 + 0.3, y + h / 2, x2 - 0.3, y + h / 2)
    ax.annotate("", xy=(71, y + h + 0.6), xytext=(71, y + h + 6.5),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.0, ls="--"))
    ax.text(71, y + h + 7.5, "a person can edit events here\n(move a hit, make it louder)", ha="center",
            fontsize=7.5, color=INK2)
    ax.plot([16.5, 82], [y - 3, y - 3], color=BLUE, lw=1.4)
    ax.text(49, y - 6, "STAGE 1 · this paper: video → when + how loud", ha="center", fontsize=8.2,
            color=BLUE, weight="bold")
    ax.plot([84.5, 111.5], [y - 3, y - 3], color=YELLOW, lw=1.4)
    ax.text(98, y - 6, "STAGE 2 · existing model now,\nour own generator later", ha="center", fontsize=7.6,
            color=INK2, va="top")
    legend_row(ax, 1, 2, [("frozen", "pretrained, frozen"), ("ours", "trained by us"),
                          ("out", "prediction"), ("vf", "Video-Foley's released model")], [0, 27, 50, 70])
    save(fig, "f1_overview.png")


# ------------------------------------------------------------------ F2 real clip targets
def read_wav16k(path):
    from check_gh_local import read_wav16k as rw
    return rw(path)


def fig_real_clip():
    test = [c for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, "test")]
    best = None
    cache = {}
    for cid in test[:60]:
        rec, k = GH.recording_of(cid), GH.clip_index(cid)
        p = os.path.join(GH_DIR, f"{rec}_times.txt")
        if not os.path.exists(p):
            continue
        ann = GH.clip_annotations(GH.parse_times(p), k)
        on = np.asarray(ann["onsets"])
        for s in np.arange(0.5, 7.0, 0.25):
            n = int(((on >= s) & (on < s + 2.5)).sum())
            gaps = np.diff(on[(on >= s) & (on < s + 2.5)])
            if 4 <= n <= 6 and (len(gaps) == 0 or gaps.min() > 0.2):
                score = n
                if best is None or score > best[0]:
                    best = (score, cid, s, ann)
        if best and best[0] >= 5:
            break
    _, cid, s0, ann = best
    rec, k = GH.recording_of(cid), GH.clip_index(cid)
    wav = read_wav16k(os.path.join(GH_DIR, f"{rec}_denoised.wav"))[k * 160000:(k + 1) * 160000]
    wav = np.pad(wav, (0, max(0, 160000 - len(wav))))
    tg = T.all_targets(wav)
    rend = EnvelopeRenderer()
    f = lambda key: torch.tensor(tg[key])[None].float()
    env = rend(f("ev_y"), f("ev_off"), f("ev_amp"), f("ev_logtau"))[0].numpy()
    tgt_mu = R.mu_law(torch.tensor(tg["rms_cont"])).numpy()
    facts["real_clip"] = {"clip": cid, "window_s": [float(s0), float(s0 + 2.5)],
                          "render_l1_mu": float(np.abs(env - tgt_mu).mean()),
                          "render_corr": float(np.corrcoef(env, tgt_mu)[0, 1]),
                          "n_human": int(len(ann["onsets"])), "n_auto": int(len(tg["auto_onsets"])),
                          "text": str(ann["text_prompt"])}

    t_wav = np.arange(160000) / 16000
    t_rms = R.rms_frame_times()
    s1 = s0 + 2.5
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.2, 1]))
    m = (t_wav >= s0) & (t_wav < s1)
    ax = axs[0]
    ax.plot(t_wav[m], wav[m], color=MUTED, lw=0.4)
    for i in range(int(s0 * 30), int(s1 * 30) + 1):
        ax.axvline(i / 30, color=GRID, lw=0.5, zorder=0)
    hu = [t for t in ann["onsets"] if s0 <= t < s1]
    au = [t for t in tg["auto_onsets"] if s0 <= t < s1]
    lim = np.abs(wav[m]).max() * 1.1
    ax.vlines(hu, -lim, lim, color=ORANGE, lw=1.4, label="human hit label")
    ax.plot(au, [lim * 0.92] * len(au), "v", color=BLUE, ms=6, label="our automatic onset")
    ax.set_ylim(-lim, lim)
    ax.set_ylabel("audio\nwaveform")
    ax.legend(loc="lower right", ncol=2, fontsize=7.5)
    ax.grid(False)
    ax.set_title("A · Audio, with video-frame boundaries (thin lines, every 33 ms)", loc="left", fontsize=8.5,
                 color=INK)
    mr = (t_rms >= s0) & (t_rms < s1)
    ax = axs[1]
    ax.plot(t_rms[mr], tgt_mu[mr], color=BLUE, lw=2, label="target loudness (RMS, µ-law)")
    ax.plot(t_rms[mr], env[mr], color=ORANGE, lw=1.4, ls="--", label="rendered from event targets only")
    ax.set_ylabel("loudness\n(µ-law 0–1)")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("B · The envelope we predict, and what the events alone explain", loc="left", fontsize=8.5,
                 color=INK)
    ax = axs[2]
    ax.step(t_rms[mr], tg["rms_cls"][mr], where="mid", color=BLUE, lw=1.4)
    ax.set_ylabel("class\n(0–63)")
    ax.set_ylim(-2, 64)
    ax.set_xlabel("time in clip (s)")
    ax.set_title("C · The same curve as 64 classes (what the dense head is trained on); 0 = silence",
                 loc="left", fontsize=8.5, color=INK)
    fig.align_ylabels(axs)
    fig.tight_layout()
    save(fig, "f2_real_clip.png")


# ------------------------------------------------------------------ F3 architecture
def fig_architecture():
    fig, ax = canvas(7.4, 10.2, 100, 138)
    # inputs
    xs = [2, 35, 68]
    names = ["Synchformer tokens\n124 × 768  (12.5 per s)", "DINOv2 per frame\n300 × 400  (29.97 per s)",
             "Frame difference\n300 × 64  (29.97 per s)"]
    for x, n in zip(xs, names):
        box(ax, x, 128, 30, 8, n, "frozen")
        box(ax, x, 117, 30, 7, "LayerNorm + Linear → 384", "ours")
        box(ax, x, 107, 30, 6.5, "resample to the true frame\ntimes (fixed) + stream tag", "free", size=7.6)
        arrow(ax, x + 15, 127.7, x + 15, 124.3)
        arrow(ax, x + 15, 116.7, x + 15, 113.8)
        arrow(ax, x + 15, 106.7, 50, 101.5, rad=0.0)
    box(ax, 10, 95, 80, 6, "sum the streams (a whole stream is dropped 10% of the time) → 300 × 384", "free",
        size=7.8)
    arrow(ax, 50, 94.7, 50, 91.3)
    box(ax, 10, 83, 80, 8, "2 × Conv block (looks ±133 ms around each frame)\n"
        "Conv1d(384→384, kernel 5) → LayerNorm → GELU → + input", "ours", size=7.8)
    arrow(ax, 50, 82.7, 50, 79.3)
    box(ax, 10, 66, 80, 13, "6 × Transformer block  (6 heads, RoPE positions; every frame looks at all 300)\n"
        "LayerNorm → Linear 384→1152 (Q, K, V) → attention → Linear 384→384 → + input\n"
        "LayerNorm → MLP 384→1536→384 (GELU) → + input\n"
        "final LayerNorm  ⇒  H: 300 × 384 (one vector per video frame)", "ours", size=7.6)
    # split
    arrow(ax, 38, 65.7, 24, 60.3)
    arrow(ax, 62, 65.7, 76, 60.3)
    # event branch (left)
    box(ax, 2, 52, 44, 8, "Event head\nLinear 384→384 → GELU → Linear 384→6", "ours")
    arrow(ax, 24, 51.7, 24, 48.3)
    box(ax, 2, 38, 44, 10, "6 numbers per frame:\nhit nearby? · distance r to the hit · peak\n"
        "· decay time · vote confidence · vote uncertainty", "plain", size=7.1)
    arrow(ax, 24, 37.7, 24, 34.3)
    box(ax, 2, 27.5, 44, 6.8, "frame-vote merge (mean-shift over ±3 frames)\n→ exact hit time, finer than a frame",
        "free", size=7.5)
    arrow(ax, 24, 27.2, 24, 23.8)
    box(ax, 2, 15.5, 44, 8.3, "envelope renderer (sound physics, no weights)\n"
        "4 ms attack · exponential decay · energies add\n→ loudness curve 1250 values", "free", size=7.5)
    arrow(ax, 24, 15.2, 24, 11.8)
    box(ax, 2, 4, 44, 7.8, "EVENT LIST: (time, probability,\npeak, decay) for each hit", "out", weight="bold")
    # dense branch (right)
    box(ax, 54, 52, 44, 8, "Linear 384→256, then interpolate from\nframe times to 1250 RMS steps ⇒ 1250 × 256",
        "ours", size=7.8)
    arrow(ax, 76, 51.7, 76, 48.3)
    box(ax, 54, 41, 44, 7.3, "add 2 hint channels: rendered curve\nand its change  ⇒ 1250 × 258", "free", size=7.6)
    arrow(ax, 46.3, 19.5, 54, 43.5, color=ORANGE, ls="--")
    ax.text(47.2, 31, "hint\n(no\ngradient)", fontsize=6.8, color=ORANGE)
    arrow(ax, 76, 40.7, 76, 37.3)
    box(ax, 54, 27.5, 44, 9.8, "Conv1d 258→256 (k 5) → GELU\nConv1d 256→256 (k 5) → GELU", "ours")
    arrow(ax, 76, 27.2, 76, 23.8)
    box(ax, 54, 15.5, 44, 8.3, "1×1 Conv → 64 loudness classes\n1×1 Conv → 32 brightness classes", "ours")
    arrow(ax, 76, 15.2, 76, 11.8)
    box(ax, 54, 4, 44, 7.8, "LOUDNESS CURVE: 64 classes\nfor each of 1250 steps (8 ms)", "out", weight="bold")
    legend_row(ax, 2, 0.2, [("frozen", "pretrained, frozen"), ("ours", "trainable layers (ours)"),
                            ("free", "our parts with no weights"), ("out", "outputs")], [0, 22, 48, 76], size=7.2)
    save(fig, "f3_architecture.png")


# ------------------------------------------------------------------ F4 frame voting
def fig_votes():
    """Illustration with an assumed noise model (not a trained model): every frame's guess of the
    hit time has error σ = 0.2 + 0.05·|distance| frames. Errors are averaged over N random draws;
    the plotted draw is the one closest to the typical (median) errors."""
    Tn, K, N = 14, 3, 2000
    m = EnvFormer({"fdiff": 64}, use_votes=True, vote_k=K)
    rng = np.random.default_rng(0)
    j = torch.arange(Tn, dtype=torch.float32)

    def draw():
        u = 6 + rng.random()
        r_true = u - j
        near = (r_true >= -K) & (r_true < K + 1)
        sd = 0.2 + 0.05 * r_true.abs()
        r = torch.where(near, r_true + torch.tensor(rng.normal(0, 1, Tn), dtype=torch.float32) * sd,
                        torch.zeros(Tn))
        logit = torch.where(near, 3.0 - 0.6 * r_true.abs(), torch.full((Tn,), -5.0))
        b = torch.where(near, sd, torch.ones(Tn))
        i0 = int(np.floor(u))
        merged = float(i0 + m.aggregate_votes(r[None], logit[None], b[None])[0, i0])
        return u, r, logit, b, near, float(i0 + r[i0]), merged

    draws = [draw() for _ in range(N)]
    es = np.array([abs(d[5] - d[0]) for d in draws]) / 30 * 1000
    em = np.array([abs(d[6] - d[0]) for d in draws]) / 30 * 1000
    k = int(np.argmin(np.abs(es - np.median(es)) + np.abs(em - np.median(em))))
    u, r, logit, b, near, single, merged = draws[k]
    facts["votes_demo"] = {"n_draws": N, "mean_err_single_ms": float(es.mean()), "mean_err_merged_ms": float(em.mean()),
                           "median_err_single_ms": float(np.median(es)), "median_err_merged_ms": float(np.median(em)),
                           "shown_true": u, "shown_err_single_ms": float(es[k]), "shown_err_merged_ms": float(em[k])}
    w = (torch.sigmoid(logit) / b).numpy()
    w = w / w[near.numpy()].max()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for f in range(Tn + 1):
        ax.axvline(f, color=GRID, lw=0.8, zorder=0)
    ax.axvline(u, color=ORANGE, lw=1.6, label=f"true hit time (frame {u:.2f})")
    for jj in range(Tn):
        if not near[jj]:
            ax.plot(jj + 0.02, jj, "o", color=MUTED, ms=3)
            continue
        v = float(jj + r[jj])
        ax.annotate("", xy=(v, jj), xytext=(jj, jj), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.9,
                                                                     alpha=0.35 + 0.65 * w[jj]))
        ax.plot(v, jj, "o", color=BLUE, ms=4 + 6 * w[jj], alpha=0.35 + 0.65 * w[jj])
    ax.plot(merged, -1.0, "D", color=BLUE, ms=8,
            label=f"merged votes: error {facts['votes_demo']['shown_err_merged_ms']:.1f} ms")
    ax.plot(single, -2.0, "s", color=MUTED, ms=7,
            label=f"hit frame's own guess only: error {facts['votes_demo']['shown_err_single_ms']:.1f} ms")
    ax.set_xlim(0, Tn)
    ax.set_ylim(-2.6, Tn - 0.3)
    ax.set_xlabel("time, in video frames (1 frame = 33.3 ms)")
    ax.set_ylabel("frame that votes")
    ax.set_yticks(range(0, Tn, 2))
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=7.5, ncol=1)
    ax.text(Tn - 0.2, 12.4, "frames within ±3 frames of the hit\neach point an arrow at the hit;\n"
            "bigger dot = more confident vote", ha="right", fontsize=7.5, color=INK2, va="top")
    save(fig, "f4_votes.png")


# ------------------------------------------------------------------ F5 renderer
def fig_renderer():
    t = np.linspace(-0.02, 0.6, 2000)
    sig = lambda x: 1 / (1 + np.exp(-x))
    one = lambda A, tau, t0=0.0: A * sig((t - t0) / 0.004) * np.exp(-np.maximum(t - t0, 0) / tau)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axs[0]
    ax.plot(t * 1000, one(1, 0.25), color=BLUE, lw=2, label="long decay (τ = 250 ms), e.g. metal")
    ax.plot(t * 1000, one(1, 0.03), color=ORANGE, lw=2, label="short decay (τ = 30 ms), e.g. cloth")
    ax.set_xlabel("time after the hit (ms)")
    ax.set_ylabel("loudness (linear)")
    ax.set_title("One event: fast 4 ms rise, then exponential fade", loc="left", fontsize=8.5, color=INK)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(-20, 600)
    ax = axs[1]
    evs = [(0.05, 0.6, 0.12), (0.22, 1.0, 0.05), (0.31, 0.5, 0.2)]
    tt = np.linspace(0, 0.6, 2000)
    tot = np.zeros_like(tt)
    for t0, A, tau in evs:
        e = A * sig((tt - t0) / 0.004) * np.exp(-np.maximum(tt - t0, 0) / tau)
        tot += e ** 2
        ax.plot(tt * 1000, e, color=MUTED, lw=0.9)
    ax.plot(tt * 1000, np.sqrt(tot), color=BLUE, lw=2, label="combined: √(sum of energies)")
    ax.set_xlabel("time (ms)")
    ax.set_title("Three events add up to one curve", loc="left", fontsize=8.5, color=INK)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, "f5_renderer.png")


# ------------------------------------------------------------------ F6 parameters
def fig_params():
    m = EnvFormer({"sync": 768, "dino": 400, "fdiff": 64}, use_votes=True)
    c = lambda mod: sum(p.numel() for p in mod.parameters())
    parts = [("6 Transformer blocks", c(m.blocks)), ("2 Conv blocks", c(m.convs)),
             ("Dense head", c(m.up) + c(m.dense) + c(m.cls_out) + c(m.bright_out)),
             ("Stream adapters", c(m.proj)), ("Event head", c(m.ev_head)),
             ("Stream tags + final norm", sum(p.numel() for p in m.stream_emb.values()) + c(m.norm))]
    total = c(m)
    v_rel = sum(p.numel() for p in Video2RMS(in_dim=2048).parameters())
    v_our = sum(p.numel() for p in Video2RMSStreams({"sync": 768, "dino": 400, "fdiff": 64}).parameters())
    facts["params"] = {"envformer": total, "envformer_novote": sum(p.numel() for p in EnvFormer(
        {"sync": 768, "dino": 400, "fdiff": 64}, use_votes=False).parameters()),
        "video2rms_released": v_rel, "video2rms_ourfeats": v_our, "parts": dict(parts)}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    names = [p[0] for p in parts][::-1]
    vals = np.array([p[1] for p in parts][::-1]) / 1e6
    ax.barh(names, vals, color=BLUE, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.15, i, f"{v:.2f} M" if v >= 0.01 else f"{v * 1000:.1f} K", va="center", fontsize=7.5,
                color=INK2)
    ax.set_xlim(0, 12.5)
    ax.set_xlabel("trainable weights (millions)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"EnvFormer: {total / 1e6:.2f} M in total", loc="left", fontsize=8.5, color=INK)
    ax = axs[1]
    ax.bar(["Video2RMS\n(Video-Foley)", "EnvFormer\n(ours)"], [v_rel / 1e6, total / 1e6], color=[MUTED, BLUE],
           width=0.55)
    for i, v in enumerate([v_rel / 1e6, total / 1e6]):
        ax.text(i, v + 2, f"{v:.1f} M", ha="center", fontsize=8, color=INK2)
    ax.set_ylim(0, 95)
    ax.set_ylabel("trainable weights (M)")
    ax.grid(axis="x", visible=False)
    ax.set_title("About 6× smaller", loc="left", fontsize=8.5, color=INK)
    fig.tight_layout()
    save(fig, "f6_params.png")


# ------------------------------------------------------------------ F7 Kaggle workflow
def fig_kaggle():
    """The whole journey: every Kaggle job and local analysis, with why it was run."""
    fig, ax = canvas(7.4, 6.4, 112, 96)
    s = 6.9
    rows = [  # (x, y, w, text, kind)
        (1, 80, 24, "JOB 1 · features\n2,944 clips, audio\ntargets, 3 streams", "ours"),
        (29, 80, 24, "JOB 2 · first training\n4 models: EnvFormer,\nVideo2RMS, ablations", "ours"),
        (57, 80, 24, "JOB 3 · diagnostics\nwhy are numbers odd?\nframe times, metric rules", "plain"),
        (85, 80, 26, "AUDIT (local)\nmodel-free timing test\nof the dataset itself", "plain"),
        (1, 56, 24, "JOB 1b · features v2\nevery real frame with\nits true time", "ours"),
        (29, 56, 24, "JOB 2b · 23 runs\nablations, baselines,\n3 seeds each", "ours"),
        (57, 56, 24, "JOB 4 · Video-Foley\nreleased model through\nits own pipeline", "vf"),
        (85, 56, 26, "JOB 2c / 2d\nvotes with 3 seeds;\nReWaS fair selection", "ours"),
        (1, 32, 24, "JOB 5 · audio\nVideo-Foley generator\n+ event editing", "vf"),
        (29, 32, 24, "JOB 6a · audio\nfinal model and\nReWaS curves", "vf"),
        (57, 32, 24, "JOB 6b · MMAudio\nstate-of-the-art\nend-to-end model", "frozen"),
        (85, 32, 26, "QUALITY (local)\nFAD + CLAP scores\nof all audio", "plain"),
        (1, 8, 24, "LISTENING TEST\n26 pairs, web page,\nfriends as listeners", "out"),
        (29, 8, 24, "ANALYSIS (local)\nbootstrap tests,\nall tables + figures", "out"),
        (57, 8, 24, "ICME PAPER\n6 pages, LaTeX", "out"),
        (85, 8, 26, "M.TECH THESIS\n57 pages, LaTeX", "out"),
    ]
    h = 13
    for x, y, w, t, k in rows:
        box(ax, x, y, w, h, t, k, size=s)
    order = list(range(len(rows)))
    for a, b in zip(order[:-1], order[1:]):
        xa, ya, wa = rows[a][0], rows[a][1], rows[a][2]
        xb, yb, wb = rows[b][0], rows[b][1], rows[b][2]
        if ya == yb:   # rows are read top to bottom under their headings
            arrow(ax, xa + wa + 0.4, ya + h / 2, xb - 0.4, yb + h / 2)
    for y, lab in [(94.5, "2–3 Nov: first results, then finding problems"),
                   (70.5, "3–4 Nov: fixing the data and testing every claim"),
                   (46.5, "4–5 Nov: does it help real audio?"),
                   (22.5, "5 Nov: people, statistics, writing")]:
        ax.text(1, y, lab, fontsize=7.6, color=BLUE, weight="bold", va="center")
    save(fig, "f7_kaggle.png")


def fig_extractors():
    """The three frozen feature extractors, step by step (layer facts read from the networks' code)."""
    fig, ax = canvas(7.6, 4.6, 124, 76)
    s = 6.3
    lanes = [
        (52, "Synchformer\n(visual branch)\n122.4 M weights\nfrozen", "frozen",
         ["16 frames\n(0.64 s at 25 fps)\n224 × 224 px", "3D patches of\n2 frames × 16 px²\nConv3d → 768\n8×14×14 tokens",
          "12 space-time\nblocks: time attn,\nspace attn, MLP\n(12 heads)", "spatial pooling:\n1 attention layer\nwith a CLS token\nper time step",
          "8 tokens × 768\nper window\n→ 124 × 768\nper clip"]),
        (28, "DINOv2-S/14\n21.7 M weights\nfrozen", "frozen",
         ["one frame\n224 × 392 px\n(every frame)", "2D patches\n14 × 14 px\nConv2d → 384\n448 + 1 CLS",
          "12 ViT blocks:\n6-head attention,\nMLP 1536,\nLayerScale", "CLS (384) +\npatch change vs\nlast frame,\npooled 4×4 (16)",
          "400 numbers\nper frame\n→ 300 × 400\nper clip"]),
        (4, "Frame\ndifference\nno network\n0 weights", "plain",
         ["two neighbour\nframes, grey\n456 × 256 px", "|frame t −\nframe t−1|\nfor each pixel", "average in an\n8 × 8 grid of\n57 × 32 px cells",
          "time = halfway\nbetween the\ntwo frames", "64 numbers\nper frame\n→ 300 × 64\nper clip"]),
    ]
    xs = [21, 41.5, 62, 82.5, 103]
    w, h = 18.5, 19
    for y, name, kind, steps in lanes:
        box(ax, 0.5, y, 17, h, name, kind, size=6.6, weight="bold")
        arrow(ax, 17.8, y + h / 2, xs[0] - 0.3, y + h / 2)
        for i, (x, t) in enumerate(zip(xs, steps)):
            k = "out" if i == len(steps) - 1 else ("plain" if kind == "plain" else "frozen")
            box(ax, x, y, w, h, t, k, size=s)
            if i:
                arrow(ax, xs[i - 1] + w + 0.3, y + h / 2, x - 0.3, y + h / 2)
    ax.text(62, 74.5, "Each stream turns the video into numbers once (Kaggle Job 1b); EnvFormer then learns from these numbers.",
            ha="center", fontsize=7.2, color=INK2)
    save(fig, "f10_extractors.png")


def fig_matching():
    """How onset F1 works: predictions matched one-to-one to labelled hits within a tolerance."""
    gt = np.array([0.20, 0.52, 0.80, 1.10, 1.42])
    pr = np.array([0.212, 0.49, 0.83, 1.18, 1.36, 1.43])
    tol = 0.025
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    for g in gt:
        ax.axvspan((g - tol) * 1000, (g + tol) * 1000, ymin=0.1, ymax=0.9, color="#fdeee6", zorder=0)
        ax.plot([g * 1000] * 2, [0.15, 0.85], color=ORANGE, lw=1.6, zorder=2)
    from scipy.optimize import linear_sum_assignment
    d = np.abs(pr[:, None] - gt[None])
    cost = np.where(d <= tol, d, 1e6)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < 1e6
    tp = set(r[ok])
    for i, p in enumerate(pr):
        col = BLUE if i in tp else RED
        ax.plot(p * 1000, 0.5, "v" if i in tp else "x", color=col, ms=9, mew=2, zorder=3)
    n_tp = int(ok.sum())
    prec, rec = n_tp / len(pr), n_tp / len(gt)
    f1 = 2 * prec * rec / (prec + rec)
    ax.set_yticks([])
    ax.set_xlim(100, 1520)
    ax.set_ylim(0, 1)
    ax.set_xlabel("time (ms)")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend([Line2D([], [], color=ORANGE, lw=1.6), Patch(color="#fdeee6"),
               Line2D([], [], color=BLUE, marker="v", lw=0, ms=8), Line2D([], [], color=RED, marker="x", lw=0, ms=8, mew=2)],
              ["labelled hit (human)", "±25 ms tolerance", "prediction matched (hit)", "prediction not matched"],
              ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28), fontsize=7.2)
    ax.set_title(f"{n_tp} matched of {len(pr)} predictions and {len(gt)} labels → precision {prec:.2f}, "
                 f"recall {rec:.2f}, F1@25 ms = {f1:.2f}", fontsize=8, color=INK, loc="left", y=-0.5)
    facts["matching_demo"] = {"tp": n_tp, "n_pred": len(pr), "n_gt": len(gt), "f1": f1}
    save(fig, "f9_matching.png")


# ------------------------------------------------------------------ F8 timeline
def fig_timeline():
    import datetime as dt
    d = lambda m, day: dt.date(2026, m, day)
    rows = [("Research + design", d(10, 30), d(11, 2), "done"),
            ("Code + tests", d(11, 1), d(11, 2), "done"),
            ("Jobs 1–2: features, first models", d(11, 2), d(11, 3), "done"),
            ("Job 3 + audit: problems found", d(11, 3), d(11, 3), "done"),
            ("Jobs 1b, 2b, 4: fixed data, 23 runs", d(11, 3), d(11, 4), "done"),
            ("Jobs 2c, 2d: votes, fair ReWaS", d(11, 4), d(11, 5), "done"),
            ("Jobs 5, 6: audio, MMAudio, quality", d(11, 4), d(11, 5), "done"),
            ("Paper + thesis drafts", d(11, 5), d(11, 5), "done"),
            ("Listening test (collect codes)", d(11, 5), d(11, 11), "now"),
            ("Fill results, polish, guide review", d(11, 12), d(11, 18), "plan"),
            ("Draft to guide", d(11, 19), d(11, 19), "plan")]
    col = {"done": AQUA, "now": BLUE, "plan": "#86b6ef"}
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    base = d(10, 30)
    for i, (n, a, b, s) in enumerate(rows):
        ax.barh(i, (b - a).days + 1, left=(a - base).days, color=col[s], height=0.6)
        ax.text((b - base).days + 1.2, i, {"done": "done", "now": "running", "plan": ""}[s], va="center",
                fontsize=7, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ticks = [d(10, 30), d(11, 2), d(11, 6), d(11, 10), d(11, 14), d(11, 18)]
    ax.set_xticks([(t - base).days for t in ticks])
    ax.set_xticklabels([t.strftime("%d %b") for t in ticks])
    ax.axvline((d(11, 5) - base).days + 1, color=ORANGE, lw=1, ls="--")
    ax.text((d(11, 5) - base).days + 1.2, len(rows) - 0.4, "today (5 Nov)", fontsize=7, color=ORANGE)
    ax.set_xlim(0, 23)
    ax.grid(axis="y", visible=False)
    ax.set_title("Then: Phase II (Stage 2 generator) and ICME 2027 submission (deadline to be confirmed)",
                 loc="left", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "f8_timeline.png")


if __name__ == "__main__":
    fig_overview()
    fig_architecture()
    fig_votes()
    fig_renderer()
    fig_params()
    fig_kaggle()
    fig_extractors()
    fig_matching()
    fig_timeline()
    if os.path.isdir(GH_DIR):
        fig_real_clip()
    with open(os.path.join(OUT, "facts.json"), "w") as f:
        json.dump(facts, f, indent=1)
    print(json.dumps(facts, indent=1))
