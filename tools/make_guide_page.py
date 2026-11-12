"""Build the guide demo page: notebooks/guide_demo/index.html + media/ + img/ (open index.html in Chrome or Edge).

    python tools/make_guide_page.py

Contents: overview, architecture (diagram, layer/shape table, weights, the full source of envformer.py and losses.py),
training, live CPU demo on a real test video, the final model's saved predictions, results, videos with every
soundtrack (same silent clip), and event editing. Media are separate H.264/AAC files so they play in any browser.
"""
from __future__ import annotations

import html
import re
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from pygments import highlight  # noqa: E402
from pygments.formatters import HtmlFormatter  # noqa: E402
from pygments.lexers import PythonLexer  # noqa: E402

import analyze_runs as A  # noqa: E402
import guide_demo as G  # noqa: E402
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
from foleyscore.engine import build_model  # noqa: E402

OUT = os.path.join(ROOT, "notebooks", "guide_demo")
MEDIA, IMG = os.path.join(OUT, "media"), os.path.join(OUT, "img")
DEMO_CLIP = "2015-03-29-16-56-48_0"
EDIT_CLIP = json.load(open(os.path.join(ROOT, "paper", "figs", "figs_info.json")))["edit"]
GEN = [("Real recording", None), ("Ground-truth curve → Video-Foley generator", "results/job5/gen/gt"),
       ("EnvFormer (ours) → Video-Foley generator", "results/job6/results_gen6a/gen/full"),
       ("ReWaS-style curve → Video-Foley generator", "results/job6/results_gen6a/gen/rewas"),
       ("Video-Foley's own curve → Video-Foley generator", "results/job5/gen/vf"),
       ("MMAudio (video + text prompt)", "results/job6/results_mm/gen/mmaudio")]
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})
E = html.escape


def ffmpeg(*args):
    subprocess.run([G.ffmpeg(), "-v", "error", "-y", *args], check=True)


def video(clip, wav, out):
    """10 s of the clip's picture with a given soundtrack (None = the real sound), H.264 + AAC, web-ready."""
    rec, k = clip.rsplit("_", 1)
    src = os.path.join(G.VIDEO_DIR, rec + "_denoised.mp4")
    base = ["-ss", f"{int(k) * 10:.3f}", "-t", "10", "-i", src]
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
           "-ar", "44100", "-ac", "1", "-movflags", "+faststart", "-t", "10"]
    if wav is None:
        ffmpeg(*base, "-map", "0:v:0", "-map", "0:a:0", *enc, out)
    else:
        ffmpeg(*base, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", *enc, out)


def table(df, fmt=None, highlight_row=None, cls="tbl"):
    fmt = fmt or {}
    h = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{E(str(c))}</th>" for c in [df.index.name or ""] + list(df.columns)) + "</tr></thead><tbody>"]
    for idx, row in df.iterrows():
        c = ' class="ours"' if highlight_row and highlight_row in str(idx) else ""
        cells = "".join(f"<td>{E(fmt.get(col, '{}').format(v) if not isinstance(v, str) else v)}</td>" for col, v in row.items())
        h.append(f"<tr{c}><td class='name'>{E(str(idx))}</td>{cells}</tr>")
    return "\n".join(h) + "</tbody></table>"


# ------------------------------------------------------------------ build
def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(MEDIA)
    os.makedirs(IMG)
    S = {}

    # ---- architecture
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "stage1_envformer.yaml")))
    model = build_model(cfg).eval()
    c = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    S["total"] = c(model)
    parts = [("Stream adapters (LayerNorm + Linear → 384)", c(model.proj)),
             ("Stream tags", sum(p.numel() for p in model.stream_emb.values())),
             ("2 Conv blocks (kernel 5)", c(model.convs)), ("6 Transformer blocks (6 heads, RoPE)", c(model.blocks)),
             ("Final LayerNorm", c(model.norm)), ("Event head (384 → 384 → 6)", c(model.ev_head)),
             ("Dense head (Linear, 2 Conv, 64 + 32 outputs)", c(model.up) + c(model.dense) + c(model.cls_out) + c(model.bright_out))]
    S["weights"] = pd.DataFrame([(n, f"{v:,}", f"{100 * v / S['total']:.1f}%") for n, v in parts],
                                columns=["component", "weights", "share"]).set_index("component")
    x = {"sync": torch.randn(1, 124, 768), "dino": torch.randn(1, 300, 400), "fdiff": torch.randn(1, 300, 64)}
    rows = []

    def hook(name, what):
        def f(mod, inp, out):
            rows.append((name, what, str(tuple(out.shape)) if torch.is_tensor(out) else "-"))
        return f
    hs = [model.proj[n].register_forward_hook(hook(f"adapter: {n}", "LayerNorm + Linear")) for n in ["sync", "dino", "fdiff"]]
    hs += [model.convs[i].register_forward_hook(hook(f"conv block {i + 1}", "Conv1d k5 + LayerNorm + GELU, residual")) for i in range(2)]
    hs += [model.blocks[i].register_forward_hook(hook(f"transformer block {i + 1}", "attention (6 heads, RoPE) + MLP 1536")) for i in range(6)]
    hs += [model.norm.register_forward_hook(hook("trunk output H", "LayerNorm")),
           model.ev_head.register_forward_hook(hook("event head", "6 numbers per frame")),
           model.renderer.register_forward_hook(hook("renderer", "events → envelope (no weights)")),
           model.dense.register_forward_hook(hook("dense convs", "2 × Conv1d k5 on [H, hint]")),
           model.cls_out.register_forward_hook(hook("loudness output", "64 classes × 1250 steps")),
           model.bright_out.register_forward_hook(hook("brightness output", "32 classes × 1250 steps"))]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    S["shapes"] = pd.DataFrame(rows, columns=["stage", "operation", "output shape (batch, …)"]).set_index("stage")
    fmt = HtmlFormatter(linenos="table", cssclass="code", style="github-dark")
    S["code_css"] = fmt.get_style_defs(".code")
    S["code_env"] = highlight(open(os.path.join(ROOT, "foleyscore/models/envformer.py"), encoding="utf-8").read(), PythonLexer(), fmt)
    S["code_loss"] = highlight(open(os.path.join(ROOT, "foleyscore/losses.py"), encoding="utf-8").read(), PythonLexer(), fmt)
    S["code_cfg"] = highlight(open(os.path.join(ROOT, "configs/stage1_envformer.yaml"), encoding="utf-8").read(),
                              __import__("pygments.lexers", fromlist=["YamlLexer"]).YamlLexer(), HtmlFormatter(cssclass="code", style="github-dark"))
    shutil.copy2(os.path.join(ROOT, "docs/handbook_figs/f3_architecture.png"), os.path.join(IMG, "architecture.png"))
    shutil.copy2(os.path.join(ROOT, "docs/handbook_figs/f4_votes.png"), os.path.join(IMG, "votes.png"))
    shutil.copy2(os.path.join(ROOT, "paper/figs/fig_renderer.png"), os.path.join(IMG, "renderer.png"))
    print("architecture done")

    # ---- feature extractors (built from their code; Synchformer weights are not needed to show its layers)
    sys.path.insert(0, os.path.join(ROOT, "external", "MMAudio"))
    from mmaudio.ext.synchformer import Synchformer
    import timm
    sy = Synchformer().vfeat_extractor
    di = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=(224, 392))
    cnt = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    S["sync_params"], S["dino_params"] = cnt(sy), cnt(di)
    pyfmt = HtmlFormatter(cssclass="code", style="github-dark")
    S["sync_print"] = highlight(
        "# Synchformer visual branch (MotionFormer, divided space-time ViT-B/16)\n"
        f"patch_embed_3d: {sy.patch_embed_3d}\n\n# one of the 12 blocks:\nblocks[0]: {sy.blocks[0]}\n\n"
        f"norm: {sy.norm}\n\n# spatial pooling layer (one attention layer with its own CLS token):\n"
        f"spatial_attn_agg: {sy.spatial_attn_agg}\n", PythonLexer(), pyfmt)
    S["dino_print"] = highlight(
        "# DINOv2 ViT-S/14\n"
        f"patch_embed: {di.patch_embed}\n\n# one of the 12 blocks:\nblocks[0]: {di.blocks[0]}\n\nnorm: {di.norm}\n",
        PythonLexer(), pyfmt)
    S["fdiff_code"] = highlight(open(os.path.join(ROOT, "foleyscore/features/extractors.py"), encoding="utf-8").read(),
                                PythonLexer(), fmt)
    shutil.copy2(os.path.join(ROOT, "docs/handbook_figs/f10_extractors.png"), os.path.join(IMG, "extractors.png"))
    print("extractors done")

    # ---- training curves
    lg = pd.DataFrame([json.loads(l) for l in open(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0/log.jsonl"))])
    fig, ax = plt.subplots(1, 3, figsize=(12, 2.8))
    for k, col in zip(["train_ce", "train_ev_reg", "train_render", "train_ev_det"], [BLUE, ORANGE, AQUA, GREY]):
        ax[0].plot(lg.epoch, lg[k], label=k.replace("train_", ""), color=col)
    ax[0].set_yscale("log"); ax[0].set_title("training losses"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7, frameon=False)
    v = lg.dropna(subset=["val_e_l1"])
    ax[1].plot(v.epoch, v.val_e_l1, color=BLUE); ax[1].set_title("validation E-L1 (lower is better)"); ax[1].set_xlabel("epoch")
    ax[2].plot(v.epoch, 100 * v.val_acc_3db, color=BLUE); ax[2].set_title("validation accuracy ±3 dB (%)"); ax[2].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(os.path.join(IMG, "training.png")); plt.close(fig)
    S["sec_epoch"] = float(np.median(lg.time[1:]))

    # ---- live demo
    dm, _, ep, kind = G.load_model()
    S["kind"], S["kind_text"] = kind, G.describe(kind)
    wav = G.read_audio(DEMO_CLIP)
    feats, _frames = G.live_features(DEMO_CLIP, kind)
    if kind == "final":      # threshold and time bias chosen on validation clips, as for the reported results
        _dv = A.load_preds(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0/preds_val.npz"))
        th_live, bias_live = A.choose_events(_dv)
    else:
        th_live, bias_live = 0.5, 0.0
    with torch.no_grad():
        out = dm(feats)
    ev = [(e[0] - bias_live, *e[1:]) for e in dm.events(out, thresh=th_live)[0]]
    gt, _ = G.labelled_hits(DEMO_CLIP)
    pred_t = np.array([e[0] for e in ev])
    S["live_f1"] = {t: 2 * len(M.match_onsets(pred_t, gt, t / 1000)) / (len(pred_t) + len(gt)) for t in (25, 50)}
    S["live_events"] = pd.DataFrame([(f"{e[0]:.3f}", f"{e[1]:.2f}", f"{e[2]:.3f}", f"{e[3] * 1000:.0f}") for e in ev],
                                    columns=["time (s)", "probability", "peak RMS", "decay (ms)"])
    S["live_events"].index = [f"event {i + 1}" for i in range(len(ev))]
    S["n_gt"] = len(gt)
    cont = R.rms_target(R.pad_or_trim(wav))
    edges = R.get_mu_bins().numpy().copy(); edges[0] = 0
    tr = R.rms_frame_times(R.N_RMS)

    def plot_clip(path, curve_mu, ev_t, ev_a, labels, title):
        fig, ax = plt.subplots(figsize=(12, 2.6))
        ax.fill_between(tr, 0, R.mu_law(np.clip(cont, 0, None)), color="#dcdbd6", label="true loudness")
        ax.plot(tr, curve_mu, color=BLUE, lw=1.1, label="EnvFormer loudness curve")
        ax.vlines(ev_t, 0, ev_a, color=ORANGE, lw=2.2, label="EnvFormer events")
        for g in labels:
            ax.axvline(g, color="k", ls=":", lw=0.8)
        ax.set_xlim(0, 10); ax.set_xlabel("time (s) — dotted lines: human hit labels"); ax.set_ylabel("µ-law RMS")
        ax.set_title(title, loc="left", fontsize=9); ax.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper left")
        fig.savefig(path); plt.close(fig)
    plot_clip(os.path.join(IMG, "live.png"), R.mu_law(edges[out["logits"].argmax(1)[0].numpy()]), pred_t,
              R.mu_law(np.array([e[2] for e in ev])), gt,
              "Live run on this laptop — " + ("final EnvFormer, all three streams" if kind == "final"
                                               else "Job 2 checkpoint, DINOv2 + frame difference"))
    video(DEMO_CLIP, None, os.path.join(MEDIA, "demo_clip.mp4"))
    print("live demo done")

    # ---- final model's saved predictions for the same clip
    run = os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0")
    dv, dt = A.load_preds(os.path.join(run, "preds_val.npz")), A.load_preds(os.path.join(run, "preds_test.npz"))
    th, bias = A.choose_events(dv)
    ci = list(map(str, dt["ids"])).index(DEMO_CLIP)
    idx = dt["ev_list"][ci]; idx = idx[dt["ev_p"][idx] >= th]
    fin_t = dt["ev_t"][idx] - bias
    gl = dt["gt_list"][ci]
    S["final_f1"] = {t: 2 * len(M.match_onsets(fin_t, gl, t / 1000)) / (len(fin_t) + len(gl)) for t in (25, 50)}
    plot_clip(os.path.join(IMG, "final.png"), np.clip(dt["pred_mu"][ci].astype(float), 0, 1), fin_t,
              R.mu_law(dt["ev_amp"][idx]), gl, "Final EnvFormer (all three streams, true frame times) — saved test prediction")

    # ---- results tables
    SU = json.load(open(os.path.join(ROOT, "results/job2b/analysis/summary.json")))

    def mean(g, *keys):
        out_ = []
        for k in [k for k in SU if A.group_of(k) == g]:
            v = SU[k]
            for kk in keys:
                v = v.get(kk, {}) if isinstance(v, dict) else np.nan
            out_.append(v if isinstance(v, (int, float)) else np.nan)
        return float(np.nanmean(out_))
    rows = []
    for name, g, src in [("Video-Foley (released checkpoint)", "vf_released", "curve"),
                         ("Video2RMS architecture, our features", "v2_v2rms", "curve"),
                         ("ReWaS-style regressor", "v2_rewasacc", "curve"), ("EnvFormer, dense head only", "v2_envformer_dense", "curve"),
                         ("EnvFormer, no frame votes", "v2_envformer_novote", "event"), ("EnvFormer (final)", "v2_envformer_full", "event")]:
        rows.append({"model": name, "E-L1 ↓": mean(g, "loud", "both_e_l1"), "±1 dB": 100 * mean(g, "loud", "active_acc2"),
                     "±3 dB": 100 * mean(g, "loud", "active_acc5"), "±6 dB": 100 * mean(g, "loud", "active_acc8"),
                     "F1@10": mean(g, src, "f1@10"), "F1@25": mean(g, src, "f1@25"), "F1@50": mean(g, src, "f1@50"),
                     "median ms": mean(g, src, "median_ms")})
    S["main"] = pd.DataFrame(rows).set_index("model")
    rep = open(os.path.join(ROOT, "results/job2b/analysis/report.md"), encoding="utf-8").read().splitlines()
    want = {("vf_released", "F1@25 ms"), ("vf_released", "active acc ±3 dB"), ("vf_released", "E-L1 (official)"),
            ("v2_rewasacc", "F1@25 ms"), ("v2_rewasacc", "active acc ±3 dB"), ("v2_rewasacc", "E-L1 (official)"),
            ("v2_envformer_dense", "F1@25 ms"), ("v2_envformer_novote", "F1@10 ms")}
    st = []
    for l in rep:
        if l.startswith("| v2_envformer_full"):
            cc = [x.strip() for x in l.strip("|").split("|")]
            b = cc[1].split(" ")[0]
            if (b, cc[2]) in want:
                st.append((f"EnvFormer − {b.replace('v2_', '').replace('_', ' ')}", cc[2], cc[3], cc[4], cc[5]))
    S["stats"] = pd.DataFrame(st, columns=["comparison", "metric", "difference", "95% CI", "p"]).set_index("comparison")

    def md_table(path):
        rows_, on, cols = [], False, None
        for l in open(path, encoding="utf-8"):
            if l.startswith("| condition"):
                on, cols = True, [x.strip() for x in l.strip().strip("|").split("|")]
                continue
            if on:
                if not l.startswith("|"):
                    break
                if set(l.strip()) <= set("|-"):
                    continue
                rows_.append([x.strip() for x in l.strip().strip("|").split("|")])
        return pd.DataFrame(rows_, columns=cols).set_index("condition")
    tim = md_table(os.path.join(ROOT, "results/job6/analysis/report.md"))
    qual = md_table(os.path.join(ROOT, "results/quality/report.md"))
    names = {"gt": "ground-truth curve (upper limit)", "full": "EnvFormer (final)", "ours": "EnvFormer, no votes",
             "rewas": "ReWaS-style curve", "vf": "Video-Foley's curve", "mmaudio": "MMAudio (video + prompt)",
             "mmaudio_notext": "MMAudio (video only)"}
    au = tim[["F1@25 (labels)", "F1@50 (labels)", "E-L1 (evaluate_v2s)", "hit count error"]].join(qual[["FAD", "CLAP-A"]])
    au.columns = ["F1@25", "F1@50", "E-L1", "hit-count error", "FAD ↓", "CLAP-A ↑"]
    au.index = [names.get(i, i) for i in au.index]
    au.index.name = "audio from"
    S["audio"] = au
    for f in ["fig_tolerance_thesis", "fig_example", "fig_loophole", "fig_decay", "fig_audio", "fig_kshot", "fig_audit",
              "fig_frame_offsets", "fig_edit"]:
        shutil.copy2(os.path.join(ROOT, "paper/figs", f + ".png"), os.path.join(IMG, f + ".png"))
    print("results done")

    # ---- listening clip: median of our audio F1@50 among the 240 generated clips with >= 6 labels
    gtmap = {str(i): g for i, g in zip(dt["ids"], dt["gt_list"])}
    full_dir = os.path.join(ROOT, "results/job6/results_gen6a/gen/full")
    cand = []
    for f in sorted(os.listdir(full_dir)):
        cid = f[:-4]
        g = gtmap.get(cid)
        if g is None or len(g) < 6:
            continue
        on = np.asarray(T.detect_onsets(sf.read(os.path.join(full_dir, f))[0].astype(np.float32)), float)
        cand.append((2 * len(M.match_onsets(on, g, 0.05)) / (len(on) + len(g)), cid))
    cand.sort()
    LISTEN = cand[len(cand) // 2][1]
    S["listen"] = LISTEN
    S["listen_cards"] = []
    for i, (name, d) in enumerate(GEN):
        out_f = f"listen_{i}.mp4"
        wavp = None if d is None else os.path.join(ROOT, d, LISTEN + ".wav")
        video(LISTEN, wavp, os.path.join(MEDIA, out_f))
        f1 = ""
        if wavp:
            on = np.asarray(T.detect_onsets(sf.read(wavp)[0].astype(np.float32)), float)
            g = gtmap[LISTEN]
            f1 = f"F1@50 on this clip: {2 * len(M.match_onsets(on, g, 0.05)) / (len(on) + len(g)):.2f}"
        S["listen_cards"].append((name, out_f, f1))
    print("listen clip", LISTEN)

    # ---- editing
    S["edit_cards"] = []
    for v, lab in [("base", "Unedited: predicted events"), ("remove", "Remove the marked hit"),
                   ("shift", "Shift it 150 ms later"), ("decay", "Make it ring 4× longer")]:
        video(EDIT_CLIP["clip"], os.path.join(ROOT, "results/job5/gen", f"edit_{v}", EDIT_CLIP["clip"] + ".wav"),
              os.path.join(MEDIA, f"edit_{v}.mp4"))
        S["edit_cards"].append((lab, f"edit_{v}.mp4"))
    print("media done")
    write_html(S)


CSS = """
:root{--bg:#f7f7f5;--surface:#ffffff;--ink:#141413;--ink2:#52514e;--muted:#8a8984;--line:#e4e3df;--accent:#2a78d6;
--accent-soft:#e8f1fc;--warn:#fdf3e7;--warn-ink:#8a4b0f;--ours:#eef5fd;--shadow:0 1px 2px rgba(0,0,0,.05),0 2px 8px rgba(0,0,0,.04)}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--surface:#1f1f1e;--ink:#f0efec;--ink2:#c3c2b7;--muted:#8a8984;
--line:#33332f;--accent:#5b9bec;--accent-soft:#1d2a3a;--warn:#2d2418;--warn-ink:#f0c48a;--ours:#1b2635;--shadow:none}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
.layout{display:grid;grid-template-columns:240px minmax(0,1fr);max-width:1320px;margin:0 auto}
nav{position:sticky;top:0;height:100vh;overflow:auto;padding:28px 18px;border-right:1px solid var(--line)}
nav .brand{font-weight:700;font-size:17px;margin-bottom:2px}nav .sub{color:var(--muted);font-size:12.5px;margin-bottom:22px}
nav a{display:block;color:var(--ink2);text-decoration:none;padding:6px 10px;border-radius:7px;font-size:14px}
nav a:hover{background:var(--accent-soft);color:var(--accent)}nav .n{color:var(--muted);display:inline-block;width:22px}
main{padding:36px 44px 80px;min-width:0}
section{margin:0 0 56px}h1{font-size:30px;line-height:1.25;margin:0 0 8px}h2{font-size:23px;margin:0 0 6px;padding-top:8px}
h3{font-size:17px;margin:28px 0 8px}p{margin:8px 0 12px;max-width:78ch}.lead{color:var(--ink2);font-size:16.5px;max-width:80ch}
.kicker{color:var(--accent);font-weight:600;font-size:13px;letter-spacing:.04em;text-transform:uppercase}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:22px 0}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:var(--shadow)}
.card .big{font-size:23px;font-weight:700;color:var(--accent);line-height:1.2;white-space:nowrap}.card .lbl{color:var(--ink2);font-size:13.5px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:18px 20px;box-shadow:var(--shadow);margin:14px 0}
.note{background:var(--warn);color:var(--warn-ink);border-radius:10px;padding:12px 16px;margin:14px 0;font-size:14px}
img.fig{width:100%;height:auto;border-radius:10px;border:1px solid var(--line);background:#fff;display:block}
figure{margin:14px 0}figcaption{color:var(--ink2);font-size:13.5px;margin-top:6px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:18px}
.vgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin:16px 0}
.vcard{background:var(--surface);border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:var(--shadow)}
.vcard video{width:100%;display:block;background:#000;aspect-ratio:456/256}.vcard .t{padding:10px 14px 12px}
.vcard .t b{display:block;font-size:14.5px}.vcard .t span{color:var(--ink2);font-size:13px}.vcard.ours{outline:2px solid var(--accent)}
.tblwrap{overflow-x:auto;margin:10px 0}table.tbl{border-collapse:collapse;width:100%;font-size:14px;background:var(--surface)}
.tbl th,.tbl td{padding:8px 11px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.tbl th:first-child,.tbl td.name{text-align:left;white-space:normal}.tbl thead th{background:var(--accent-soft);font-weight:600}
.tbl tr.ours td{background:var(--ours);font-weight:600}
details{background:var(--surface);border:1px solid var(--line);border-radius:12px;margin:12px 0;box-shadow:var(--shadow)}
summary{cursor:pointer;padding:12px 16px;font-weight:600}summary span{color:var(--muted);font-weight:400;font-size:13px}
.codebox{max-height:640px;overflow:auto;border-radius:0 0 12px 12px}.codebox.open{max-height:none}
.code{background:#0d1117;font-size:12.6px;line-height:1.5}.code pre{margin:0;padding:12px 14px;font-family:Consolas,"Cascadia Mono",monospace}
.code table{border-spacing:0}.code td.linenos{background:#0d1117;color:#6e7681;user-select:none;text-align:right;padding-left:8px}
.code td.linenos pre{color:#6e7681}code{font-family:Consolas,monospace;font-size:.92em;background:var(--accent-soft);padding:1px 5px;border-radius:4px}
ol li,ul li{margin:4px 0}
@media (max-width:820px){.layout{grid-template-columns:1fr}nav{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line);
padding:16px}nav a{display:inline-block}main{padding:24px 16px 60px}.grid2{grid-template-columns:1fr}}
"""


def write_html(S):
    tot = S["total"]
    nav = [("overview", "Overview"), ("architecture", "Architecture"), ("extractors", "Feature extractors"), ("code", "Architecture code"), ("training", "Training"),
           ("live", "Live demo"), ("final", "Final model on the clip"), ("results", "Results"), ("listen", "Watch and listen"),
           ("editing", "Editing events"), ("files", "Files and reproduction")]
    navh = "".join(f'<a href="#{a}"><span class="n">{i + 1}</span>{t}</a>' for i, (a, t) in enumerate(nav))
    main_fmt = {"E-L1 ↓": "{:.3f}", "±1 dB": "{:.1f}", "±3 dB": "{:.1f}", "±6 dB": "{:.1f}", "F1@10": "{:.3f}", "F1@25": "{:.3f}",
                "F1@50": "{:.3f}", "median ms": "{:.1f}"}
    vcards = "".join(f'<div class="vcard{" ours" if "EnvFormer" in n else ""}"><video controls preload="metadata" src="media/{f}"></video>'
                     f'<div class="t"><b>{E(n)}</b><span>{E(s)}</span></div></div>' for n, f, s in S["listen_cards"])
    ecards = "".join(f'<div class="vcard"><video controls preload="metadata" src="media/{f}"></video><div class="t"><b>{E(n)}</b></div></div>'
                     for n, f in S["edit_cards"])
    figs = [("fig_tolerance_thesis", "Onset F1 against the human labels as the tolerance grows. EnvFormer's events lead at every tolerance."),
            ("fig_example", "A test clip at the median of EnvFormer's per-clip F1 (not a best case)."),
            ("fig_loophole", "The official accuracy rule rewards near-silent output; active-step accuracy is fair."),
            ("fig_decay", "Decay per material: predicted from video (blue) vs measured in the audio (grey)."),
            ("fig_audio", "Generated audio: timing (up) vs quality (left). Better curves move up at the same quality."),
            ("fig_kshot", "Calibrating with a few labelled hits of the same recording."),
            ("fig_audit", "Model-free audit: per-recording sound/motion offsets of about ±20 ms in the dataset."),
            ("fig_frame_offsets", "fps=30 frame extraction misplaces frames by up to 30 ms; we use true timestamps.")]
    figh = "".join(f'<figure class="panel"><img class="fig" src="img/{n}.png" alt="{E(c)}"><figcaption>{E(c)}</figcaption></figure>'
                   for n, c in figs)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EnvFormer — Guide Demo</title><style>{CSS}{S['code_css']}</style></head><body><div class="layout">
<nav><div class="brand">EnvFormer</div><div class="sub">FoleyScore · Stage 1<br>M.Tech AI · Dissertation Phase I</div>{navh}</nav>
<main>

<section id="overview"><div class="kicker">Project demo</div>
<h1>Seeing Sound Events: Explicit, Editable Event Prediction for Well-Timed Video-to-Foley Generation</h1>
<p class="lead">EnvFormer watches a silent video and predicts <b>when</b> each sound happens and <b>how loud</b> it is: an explicit list of
sound events (time, peak, decay) and the loudness curve that drives an audio generator. This page shows the architecture in code,
a live run on a real test video, the results, and the generated sound.</p>
<div class="cards">
<div class="card"><div class="big">0.388 → 0.647</div><div class="lbl">hits within 25 ms (F1) vs Video-Foley's released model</div></div>
<div class="card"><div class="big">36.8% → 45.4%</div><div class="lbl">loudness within ±3 dB (active steps)</div></div>
<div class="card"><div class="big">0.517 → 0.705</div><div class="lbl">hit timing in the generated audio (F1@50), same generator, same quality</div></div>
<div class="card"><div class="big">{tot / 1e6:.1f} M</div><div class="lbl">trainable weights (Video2RMS: 80.2 M)</div></div>
</div></section>

<section id="architecture"><div class="kicker">Section 2</div><h2>Architecture</h2>
<p>Three frozen video feature streams are aligned to the true time of each video frame, fused by a small Conv + Transformer trunk,
and read by two heads. The <b>event head</b> predicts per frame whether a hit starts, where inside the frame, its peak and decay;
<b>frame votes</b> refine the time; a <b>differentiable renderer</b> turns events into a loudness curve. The <b>dense head</b> predicts
64 loudness classes every 8 ms (Video-Foley's format) using the rendered curve as a hint.</p>
<div class="grid2"><figure class="panel"><img class="fig" src="img/architecture.png" alt="EnvFormer architecture"><figcaption>Grey: frozen
features. Blue: trainable layers. Dashed: parts without weights. Orange: outputs.</figcaption></figure>
<div><h3>Tensor shapes through the network</h3><div class="tblwrap">{table(S['shapes'])}</div>
<h3>Trainable weights</h3><div class="tblwrap">{table(S['weights'])}</div><p><b>Total: {tot:,}</b> weights.</p></div></div>
<div class="grid2"><figure class="panel"><img class="fig" src="img/votes.png" alt="frame voting"><figcaption>Frame voting: frames near a hit
each vote for its exact time; the votes are merged (illustration).</figcaption></figure>
<figure class="panel"><img class="fig" src="img/renderer.png" alt="renderer"><figcaption>The renderer turns three events (decays 30, 90, 20 ms)
into a loudness curve with the target's own filter.</figcaption></figure></div></section>

<section id="extractors"><div class="kicker">Section</div><h2>Feature extractors: how the video becomes numbers</h2>
<p>With only 2,000 training clips, EnvFormer does not learn from raw pixels. Three <b>frozen</b> extractors (trained by others,
never changed by us) first turn every 10 s clip into numbers; EnvFormer learns how to read and combine them.</p>
<figure class="panel"><img class="fig" src="img/extractors.png" alt="feature extractors"><figcaption>The three extractors step by step.
Grey: pretrained networks. White: a formula with no weights. Orange: what EnvFormer receives per clip.</figcaption></figure>
<div class="tblwrap"><table class="tbl"><thead><tr><th></th><th>Synchformer (visual branch)</th><th>DINOv2-S/14</th><th>Frame difference</th></tr></thead><tbody>
<tr><td class="name">Question it answers</td><td>does this motion make a sound, and when?</td><td>what is in this picture (material, scene)?</td><td>where did the picture just change?</td></tr>
<tr><td class="name">Trained on</td><td>Something-Something v2 actions, then AudioSet video+sound (audio-visual sync)</td><td>142 M images, self-supervised (DINOv2)</td><td>nothing (formula)</td></tr>
<tr><td class="name">Looks at</td><td>16 frames (0.64 s)</td><td>1 frame</td><td>2 neighbouring frames</td></tr>
<tr><td class="name">Weights</td><td>{S['sync_params'] / 1e6:.1f} M</td><td>{S['dino_params'] / 1e6:.1f} M</td><td>0</td></tr>
<tr><td class="name">Output per clip</td><td>124 × 768 (every 80 ms)</td><td>300 × 400 (every frame)</td><td>300 × 64 (every frame)</td></tr>
</tbody></table></div>
<div class="grid2"><div class="panel"><h3 style="margin-top:0">Synchformer — layers</h3><ol>
<li><b>Input:</b> 16 frames at 25 fps, 224 × 224 px, scaled to [−1, 1].</li>
<li><b>3D patch embedding:</b> Conv3d(3 → 768, kernel 2 × 16 × 16) → 8 × 14 × 14 = 1,568 tokens of 768, plus space and time positions.</li>
<li><b>12 divided space-time blocks</b> (12 heads): time attention (same square across 8 steps) → space attention (196 squares of one
step) → MLP 768 → 3,072 → 768, each with LayerNorm and residual. 9.45 M weights per block.</li>
<li><b>Final LayerNorm.</b></li>
<li><b>Spatial pooling:</b> one Transformer layer with its own CLS token per time step over the 14 × 14 squares → 8 × 768.</li>
<li><b>Our use:</b> 30 overlapping windows (stride 8 frames); overlapping vectors averaged → 124 × 768 per clip with true times.</li></ol></div>
<div class="panel"><h3 style="margin-top:0">DINOv2-S/14 — layers</h3><ol>
<li><b>Input:</b> one frame, 224 × 392 px, ImageNet normalisation.</li>
<li><b>Patch embedding:</b> Conv2d(3 → 384, kernel 14 × 14) → 16 × 28 = 448 patch tokens + 1 CLS token, with learned positions.</li>
<li><b>12 ViT blocks</b> (6 heads): LayerNorm → self-attention (Linear 384 → 1,152 for q, k, v) → LayerScale → residual;
LayerNorm → MLP 384 → 1,536 → 384 → LayerScale → residual. 1.78 M weights per block.</li>
<li><b>Final LayerNorm</b> → 449 × 384.</li>
<li><b>Our use:</b> CLS vector (384) + change of each patch since the last frame pooled to 4 × 4 (16) → 400 per frame.</li></ol>
<h3>Frame difference — formula</h3><ol><li>grey frame = mean of R, G, B / 255</li><li>difference = |grey(t) − grey(t−1)|</li>
<li>average inside an 8 × 8 grid → 64 numbers, timed halfway between the two frames</li></ol></div></div>
<details><summary>Synchformer's real layers <span>— PyTorch printout of the patch embedding, one block, and the pooling layer</span></summary>
<div class="codebox">{S['sync_print']}</div></details>
<details><summary>DINOv2's real layers <span>— PyTorch printout of the patch embedding and one block</span></summary>
<div class="codebox">{S['dino_print']}</div></details>
<details><summary>foleyscore/features/extractors.py <span>— our code that runs the three extractors</span></summary>
<div class="codebox">{S['fdiff_code']}</div></details>
</section>

<section id="code"><div class="kicker">Section 3</div><h2>The architecture in code</h2>
<p>The complete model is defined in one file, <code>foleyscore/models/envformer.py</code> (shown in full below). Key places:
<code>EnvelopeRenderer</code> (the differentiable renderer), <code>EnvFormer.__init__</code> (every layer and its size),
<code>aggregate_votes</code> (frame votes), <code>encode</code> (streams → trunk) and <code>forward</code> (both heads).</p>
<details open><summary>foleyscore/models/envformer.py <span>— the full architecture (271 lines)</span></summary>
<div class="codebox">{S['code_env']}</div></details>
<details><summary>foleyscore/losses.py <span>— the training losses</span></summary><div class="codebox">{S['code_loss']}</div></details>
<details><summary>configs/stage1_envformer.yaml <span>— the exact training configuration</span></summary><div class="codebox">{S['code_cfg']}</div></details>
</section>

<section id="training"><div class="kicker">Section 4</div><h2>Training</h2>
<p>AdamW, learning rate 3·10⁻⁴ with warm-up and cosine decay, 150 epochs, batch 32, weight averaging (EMA) — about
{S['sec_epoch']:.0f} s per epoch, roughly 50 minutes per run on a free Kaggle T4 GPU. Curves of the final model (seed 0):</p>
<figure class="panel"><img class="fig" src="img/training.png" alt="training curves"></figure></section>

<section id="live"><div class="kicker">Section 5</div><h2>Live demo on a real test video</h2>
<p>A test clip the model never saw. Its frames are decoded and turned into features, and a trained EnvFormer predicts the event list
on this laptop's CPU (about 2 minutes). Play the clip to hear the real sound the model had to predict.</p>
<div class="grid2"><div class="vcard"><video controls preload="metadata" src="media/demo_clip.mp4"></video>
<div class="t"><b>Test clip {DEMO_CLIP}</b><span>real picture and real sound</span></div></div>
<div><h3>Predicted event list</h3><div class="tblwrap">{table(S['live_events'])}</div>
<p>{len(S['live_events'])} events predicted; the human labels list {S['n_gt']} actions. F1 on this clip: {S['live_f1'][25]:.2f} at 25 ms,
{S['live_f1'][50]:.2f} at 50 ms.</p></div></div>
<figure class="panel"><img class="fig" src="img/live.png" alt="live demo"></figure>
<div class="note"><b>Model used in this live run: {S['kind']}.</b> {E(S['kind_text'])}</div></section>

<section id="final"><div class="kicker">Section 6</div><h2>Final model on the same clip</h2>
<p>The final EnvFormer (all three streams, true frame times, votes) predicted every test clip on Kaggle; these saved predictions are
what the paper's numbers are computed from. F1 on this clip: <b>{S['final_f1'][25]:.2f}</b> at 25 ms, <b>{S['final_f1'][50]:.2f}</b> at 50 ms.</p>
<figure class="panel"><img class="fig" src="img/final.png" alt="final model prediction"></figure></section>

<section id="results"><div class="kicker">Section 7</div><h2>Results</h2>
<h3>Loudness and timing (732 test clips, mean over 3 seeds)</h3>
<p>Accuracy on active steps (%). F1 and median error against the human hit labels.</p>
<div class="tblwrap">{table(S['main'], main_fmt, highlight_row='final')}</div>
<h3>Are the differences real? (paired bootstrap over test recordings)</h3>
<div class="tblwrap">{table(S['stats'])}</div>
<h3>Generated audio (240 test clips)</h3>
<p>The first five rows use Video-Foley's released generator with the same prompt and seed; only the loudness curve differs.</p>
<div class="tblwrap">{table(S['audio'], highlight_row='final')}</div>
<h3>Figures</h3><div class="grid2">{figh}</div></section>

<section id="listen"><div class="kicker">Section 8</div><h2>Watch and listen</h2>
<p>The same silent test clip ({S['listen']}, the median clip by our timing among the 240 generated clips) with each soundtrack.
Watch the stick: does each sound land when it hits?</p><div class="vgrid">{vcards}</div></section>

<section id="editing"><div class="kicker">Section 9</div><h2>Editing one predicted event</h2>
<p>Because EnvFormer predicts explicit events, one event can be changed and the audio regenerated (same prompt and seed). Over 40
test clips: a removed hit disappeared in 97.5% of clips, a shifted hit appeared at its new time in 95%, and a 4× decay
gave 3.36× longer sound. Edited hit at {EDIT_CLIP['t']:.2f} s.</p>
<div class="vgrid">{ecards}</div>
<figure class="panel"><img class="fig" src="img/fig_edit.png" alt="editing" style="max-width:520px"><figcaption>Dashed: the condition rendered
from the edited event list. Solid: loudness of the generated audio.</figcaption></figure></section>

<section id="files"><div class="kicker">Section 10</div><h2>Files and reproduction</h2>
<ul><li>Architecture: <code>foleyscore/models/envformer.py</code> · losses <code>foleyscore/losses.py</code> · config <code>configs/stage1_envformer.yaml</code></li>
<li>All results from saved predictions: <code>python tools/analyze_runs.py results/job2b</code></li>
<li>Interactive version of this demo: <code>notebooks/EnvFormer_guide_demo.ipynb</code></li>
<li>Paper: <code>paper/main.pdf</code> · Thesis: <code>thesis/MTech_thesis.pdf</code> · Handbook: <code>docs/FoleyScore_Project_Handbook.pdf</code></li>
<li>This page: <code>python tools/make_guide_page.py</code></li></ul></section>
</main></div></body></html>"""
    k = iter(range(2, 100))
    page = re.sub(r'<div class="kicker">Section( \d+)?</div>', lambda m: f'<div class="kicker">Section {next(k)}</div>', page)
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
    print("wrote", os.path.join(OUT, "index.html"))


if __name__ == "__main__":
    main()
