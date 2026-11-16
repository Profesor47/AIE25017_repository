"""Write notebooks/ImpactFormer_guide_demo.ipynb: architecture in code, training, live demo, results, audio demo.

    python tools/make_guide_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/ImpactFormer_guide_demo.ipynb
"""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebooks", "ImpactFormer_guide_demo.ipynb")
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
# ImpactFormer — architecture, results and demo

**Project:** *Seeing Sound Events: Explicit, Editable Event Prediction for Well-Timed Video-to-Foley Generation*
(M.Tech AI, Dissertation Phase I — Stage 1 of the FoleyScore system).

This notebook shows the project from the code itself:

| Part | What it shows |
|---|---|
| 1 | **The architecture in code**: the real `ImpactFormer` class, every layer, tensor shapes, weight counts, and the source of the key parts (renderer, frame votes, forward pass, losses) |
| 2 | **Training**: the exact configuration and the loss curves of the final model |
| 3 | **Live demo**: a trained ImpactFormer run on a real test video, on this laptop's CPU |
| 4 | **The final model's test predictions** for the same clip |
| 5 | **Results**: every main table, computed from the saved predictions, and the figures |
| 6 | **Audio demo**: listen to the generated sound for each system, and to edited events |

A designed web version of this demo, with videos (picture + each soundtrack), is in `notebooks/guide_demo/index.html`.

Everything runs on a CPU in about 3 minutes. The code lives in the `foleyscore/` package of the project folder.
""")

code("""
import os, sys, json, glob, inspect, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # DINOv2 weights are already cached on this PC
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np, pandas as pd, torch, yaml
import matplotlib.pyplot as plt
from IPython.display import Image, Audio, Markdown, display

from foleyscore import rms as R, metrics as M, losses as L
from foleyscore.models.envformer import ImpactFormer, EnvelopeRenderer
from foleyscore.engine import build_model
pd.set_option("display.precision", 3); pd.set_option("display.max_colwidth", 80)
torch.manual_seed(0)
import foleyscore
print("foleyscore", foleyscore.__version__, "| PyTorch", torch.__version__)
""")

# ------------------------------------------------------------------ part 1
md("""
---
## Part 1 — The architecture in code

ImpactFormer takes **three frozen video feature streams**, aligns them to the true time of every video frame, runs a
small Conv + Transformer trunk, and has **two heads**:

* an **event head** that predicts, for every frame, whether a hit starts there, *where* inside the frame, its **peak**
  and its **decay**; frame **votes** refine the time; a **differentiable renderer** turns the events into a loudness curve;
* a **dense head** that predicts the loudness curve as 64 classes every 8 ms (Video-Foley's format), using the rendered
  curve as a hint.
""")
code("""
display(Image(os.path.join(ROOT, "assets", "architecture_layers.png"), width=620))
""")
md("### 1.1 Build the final model exactly as it was trained (config file → model)")
code("""
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "stage1_envformer.yaml")))
print(yaml.dump({"data": cfg["data"], "model": cfg["model"]}, sort_keys=False))
model = build_model(cfg).eval()      # streams: sync (768-d), dino (400-d), fdiff (64-d)
print(model)
""")
md("""
### 1.2 The complete architecture file: `foleyscore/models/envformer.py`
Every layer of ImpactFormer is defined in this one file: the Transformer block and conv block, the differentiable
`EnvelopeRenderer`, and the `ImpactFormer` class (`__init__` lists every layer and its size; `aggregate_votes` merges the
frame votes; `encode` runs the streams through the trunk; `forward` runs both heads).
""")
code("""
src = open(os.path.join(ROOT, "foleyscore", "models", "envformer.py"), encoding="utf-8").read().splitlines()
print("\\n".join(f"{i + 1:4d}  {line}" for i, line in enumerate(src)))
""")
md("### 1.3 Trainable weights per component")
code("""
c = lambda m: sum(p.numel() for p in m.parameters())
parts = {
    "stream adapters (LayerNorm + Linear → 384)": c(model.proj),
    "stream tags": sum(p.numel() for p in model.stream_emb.values()),
    "2 Conv blocks": c(model.convs),
    "6 Transformer blocks": c(model.blocks),
    "final LayerNorm": c(model.norm),
    "event head (384→384→6)": c(model.ev_head),
    "dense head (up + 2 Conv + outputs)": c(model.up) + c(model.dense) + c(model.cls_out) + c(model.bright_out),
}
df = pd.DataFrame({"weights": parts}); df["share %"] = 100 * df.weights / df.weights.sum()
display(df.style.format({"weights": "{:,}", "share %": "{:.1f}"}))
v2rms = 80_168_442   # Video-Foley released Video2RMS
print(f"TOTAL trainable weights: {c(model):,}   (Video-Foley's Video2RMS: {v2rms:,} → {v2rms / c(model):.1f}x larger)")
""")
md("""
### 1.4 Tensor shapes through the network
A random 10 s clip (batch of 1) is pushed through the model; hooks print the shape at every stage.
`B=1`, 300 video frames, 1,250 loudness steps (8 ms each).
""")
code("""
x = {"sync": torch.randn(1, 124, 768), "dino": torch.randn(1, 300, 400), "fdiff": torch.randn(1, 300, 64)}
rows = []
def hook(name):
    def f(mod, inp, out):
        o = out if torch.is_tensor(out) else None
        rows.append((name, type(mod).__name__, tuple(o.shape) if o is not None else "-"))
    return f
hs = [model.proj[n].register_forward_hook(hook(f"adapter[{n}]")) for n in ["sync", "dino", "fdiff"]]
hs += [model.convs[i].register_forward_hook(hook(f"conv block {i+1}")) for i in range(2)]
hs += [model.blocks[i].register_forward_hook(hook(f"transformer block {i+1}")) for i in range(6)]
hs += [model.norm.register_forward_hook(hook("final LayerNorm  (H)")),
       model.ev_head.register_forward_hook(hook("event head (6 numbers per frame)")),
       model.renderer.register_forward_hook(hook("renderer → envelope")),
       model.dense.register_forward_hook(hook("dense convs")),
       model.cls_out.register_forward_hook(hook("loudness logits (64 classes)")),
       model.bright_out.register_forward_hook(hook("brightness logits (32 classes)"))]
with torch.no_grad():
    out = model(x)
for h in hs: h.remove()
display(pd.DataFrame(rows, columns=["stage", "layer type", "output shape"]))
print({k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)})
""")
md("""
### 1.5 The key parts, one by one
**The differentiable envelope renderer** (no weights): every event is a 4 ms rise and an exponential decay; energies of
overlapping events add; the result is smoothed by the *same* filter as the target, so it can be compared with the real
loudness curve during training.
""")
code("""
print(inspect.getsource(EnvelopeRenderer))
""")
md("**Frame voting**: every frame near a hit votes for its exact time; votes are merged by a differentiable mean-shift, weighted by confidence / uncertainty.")
code("""
print(inspect.getsource(ImpactFormer.aggregate_votes))
""")
md("**The forward pass**: event head → votes → renderer → hint for the dense head → 64 classes.")
code("""
print(inspect.getsource(ImpactFormer.forward))
""")
md("**The losses**: Video-Foley's exact CE-GLS for the 64 classes, focal loss + regression for events, β-NLL for votes, and the render loss.")
code("""
for f in (L.CEGaussianSmoothed, L.event_loss, L.vote_loss, L.render_loss):
    print(inspect.getsource(f)); print("-" * 100)
""")
md("""
### 1.6 The renderer and the votes in action (small worked examples)
Three events with decay times of 30, 90 and 20 ms are rendered by the model's own renderer.
""")
code("""
p = torch.zeros(1, 300); off = torch.full((1, 300), 0.5); amp = torch.zeros(1, 300); lt = torch.full((1, 300), np.log(0.05))
for t, a, tau in [(0.205, 0.10, 0.030), (0.52, 0.06, 0.090), (0.60, 0.035, 0.020)]:
    i = int(t * 30); p[0, i] = 1; off[0, i] = t * 30 - i; amp[0, i] = float(R.mu_law(np.array(a))); lt[0, i] = np.log(tau)
env = model.renderer(p, off, amp, lt)[0].detach().numpy()
tr = R.rms_frame_times(R.N_RMS)
plt.figure(figsize=(8, 2.4)); plt.plot(tr, env, lw=2)
for f in np.arange(0, 1, 1 / 30): plt.axvline(f, color="0.9", lw=0.5, zorder=0)
plt.xlim(0, 1); plt.xlabel("time (s) — light lines are video frames"); plt.ylabel("µ-law RMS"); plt.title("renderer output"); plt.show()
""")
code("""
# 7 frames vote for a hit that is really at frame 6.40; each vote is noisy, the merge is close to the truth
r_true = 6.40 - torch.arange(14.)
noise = torch.tensor([0, 0, 0, .25, -.18, .10, -.05, .12, -.20, .30, 0, 0, 0, 0])
near = (r_true >= -3) & (r_true < 4)
r = torch.where(near, r_true + noise, torch.zeros(14))
logit = torch.where(near, 3 - 0.6 * r_true.abs(), torch.full((14,), -5.)); b = torch.where(near, 0.2 + 0.05 * r_true.abs(), torch.ones(14))
merged = 6 + model.aggregate_votes(r[None], logit[None], b[None])[0, 6].item()
print(f"true hit at frame 6.400 | frame 6's own guess {6 + r[6].item():.3f} | merged votes {merged:.3f}")
print(f"error: own guess {abs(6 + r[6].item() - 6.4) * 33.4:.1f} ms, merged {abs(merged - 6.4) * 33.4:.1f} ms")
""")

# ------------------------------------------------------------------ part 2
md("""
---
## Part 2 — Training
Training settings of the final model (AdamW, 150 epochs, batch 32, about 50 minutes on a free Kaggle T4 GPU), and its
loss curves from the training log (seed 0, Job 2b).
""")
code("""
print(yaml.dump({"loss": cfg["loss"], "optim": cfg["optim"], "train": cfg["train"]}, sort_keys=False))
log = [json.loads(l) for l in open(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0/log.jsonl"))]
lg = pd.DataFrame(log)
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
for k in ["train_ce", "train_ev_det", "train_ev_reg", "train_render", "train_vote_nll"]:
    ax[0].plot(lg.epoch, lg[k], label=k.replace("train_", ""))
ax[0].set_yscale("log"); ax[0].set_title("training losses"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7)
v = lg.dropna(subset=["val_e_l1"])
ax[1].plot(v.epoch, v.val_e_l1); ax[1].set_title("validation E-L1 (lower is better)"); ax[1].set_xlabel("epoch")
ax[2].plot(v.epoch, 100 * v.val_acc_3db); ax[2].set_title("validation accuracy ±3 dB (%)"); ax[2].set_xlabel("epoch")
plt.tight_layout(); plt.show()
print("seconds per epoch (median):", np.median(lg.time[1:]))
""")

# ------------------------------------------------------------------ part 3
md("""
---
## Part 3 — Live demo: a trained ImpactFormer on a real test video (CPU)

We take a test clip the model never saw, decode its frames, compute the features exactly as in training, and run a
**trained checkpoint** on this laptop's CPU.

> **Which model runs here.** If the final model's two weight files are on this PC (`models/envformer_final/best.pt` and
> the Synchformer weights, see the README), the demo runs **the final ImpactFormer** — the model behind the paper's
> numbers. Otherwise it falls back to the Job 2 checkpoint with two of the three streams, which is weaker. The cell
> output below says which one ran.
""")
code("""
import guide_demo as G
demo_model, demo_cfg, epoch, KIND = G.load_model()   # strict=True: every weight matches the architecture
display(Markdown(f"**Model used: {KIND}.** {G.describe(KIND)}"))
print(f"checkpoint loaded (epoch {epoch}), {sum(p.numel() for p in demo_model.parameters()):,} weights")
CLIP = "2015-03-29-16-56-48_0"                       # a test clip (median-difficulty example used in the paper)
import time; t0 = time.time()
feats, frames = G.live_features(CLIP, KIND)          # same feature pipeline as in training
print({k: tuple(v.shape) for k, v in feats.items()}, f"features in {time.time()-t0:.0f} s")
fig, ax = plt.subplots(1, 4, figsize=(13, 2.2))
for a, i in zip(ax, [30, 51, 77, 98]):
    a.imshow(frames[i]); a.set_title(f"frame {i}", fontsize=8); a.axis("off")
plt.show()
wav = G.read_audio(CLIP)
display(Markdown("**Real audio of this clip** (the model never hears it):")); display(Audio(wav, rate=16000))
""")
code("""
if KIND == "final":                                  # threshold and time bias chosen on VALIDATION clips
    import analyze_runs as A
    _dv = A.load_preds(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0/preds_val.npz"))
    TH, BIAS = A.choose_events(_dv)
else:
    TH, BIAS = 0.5, 0.0
with torch.no_grad():
    out = demo_model(feats)
events = demo_model.events(out, thresh=TH)[0]
ev = pd.DataFrame(events, columns=["time (s)", "probability", "peak RMS", "decay (s)"])
ev["time (s)"] -= BIAS
ev["decay (ms)"] = 1000 * ev["decay (s)"]
gt, mats = G.labelled_hits(CLIP)
display(Markdown(f"**Predicted event list** ({len(ev)} events; the human labels list {len(gt)} actions)"))
display(ev.drop(columns="decay (s)"))
""")
code("""
cont = R.rms_target(R.pad_or_trim(wav))            # true loudness curve (exactly Video-Foley's target)
edges = R.get_mu_bins().numpy().copy(); edges[0] = 0
pred_cls = out["logits"].argmax(1)[0].numpy()
tr = R.rms_frame_times(R.N_RMS)
plt.figure(figsize=(13, 3))
plt.fill_between(tr, 0, R.mu_law(np.clip(cont, 0, None)), color="0.85", label="true loudness")
plt.plot(tr, R.mu_law(edges[pred_cls]), lw=1.2, label="ImpactFormer dense curve (64 classes)")
plt.vlines(ev["time (s)"], 0, R.mu_law(ev["peak RMS"].values), color="C3", lw=2, label="ImpactFormer events")
for g in gt: plt.axvline(g, color="k", ls=":", lw=0.8)
plt.xlabel("time (s) — dotted lines: human hit labels"); plt.ylabel("µ-law RMS"); plt.legend(fontsize=8, ncol=3); plt.show()
pred_t = ev["time (s)"].values
for tol in (0.025, 0.05):
    tp = len(M.match_onsets(pred_t, gt, tol))
    print(f"F1@{int(tol*1000)} ms on this clip (live run, {KIND} model): {2*tp/(len(pred_t)+len(gt)):.2f}")
""")

# ------------------------------------------------------------------ part 4
md("""
---
## Part 4 — The final model's saved test predictions for the same clip
The final ImpactFormer (all three streams, true frame times, votes; Job 2b seed 0) predicted every test clip on Kaggle;
its predictions were saved. This is what the reported results are computed from.
""")
code("""
import analyze_runs as A
run = os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0")
dv, dt = A.load_preds(os.path.join(run, "preds_val.npz")), A.load_preds(os.path.join(run, "preds_test.npz"))
th, bias = A.choose_events(dv)                     # threshold and time bias chosen on VALIDATION clips
ci = list(map(str, dt["ids"])).index(CLIP)
idx = dt["ev_list"][ci]; idx = idx[dt["ev_p"][idx] >= th]
fin_t = dt["ev_t"][idx] - bias
plt.figure(figsize=(13, 3))
plt.fill_between(tr, 0, R.mu_law(np.clip(dt["gt_cont"][ci], 0, None)), color="0.85", label="true loudness")
plt.plot(tr, np.clip(dt["pred_mu"][ci].astype(float), 0, 1), lw=1.2, label="final ImpactFormer dense curve")
plt.vlines(fin_t, 0, R.mu_law(dt["ev_amp"][idx]), color="C3", lw=2, label="final ImpactFormer events")
for g in dt["gt_list"][ci]: plt.axvline(g, color="k", ls=":", lw=0.8)
plt.xlabel("time (s) — dotted lines: human hit labels"); plt.ylabel("µ-law RMS"); plt.legend(fontsize=8, ncol=3); plt.show()
for tol in (0.025, 0.05):
    tp = len(M.match_onsets(fin_t, dt["gt_list"][ci], tol))
    print(f"F1@{int(tol*1000)} ms on this clip (final model): {2*tp/(len(fin_t)+len(dt['gt_list'][ci])):.2f}")
print(f"event threshold {th}, time bias {bias*1000:.1f} ms (both from validation)")
""")

# ------------------------------------------------------------------ part 5
md("""
---
## Part 5 — Results (computed from the saved predictions of every run)
Mean over seeds; test set (732 clips). Accuracy on **active steps** (steps where the true sound is not silent).
""")
code("""
S = json.load(open(os.path.join(ROOT, "results/job2b/analysis/summary.json")))
def mean(group, *keys):
    vals = [S[k] for k in S if A.group_of(k) == group]
    out = []
    for v in vals:
        for kk in keys: v = v.get(kk, {}) if isinstance(v, dict) else np.nan
        out.append(v if isinstance(v, (int, float)) else np.nan)
    return float(np.nanmean(out)), len(vals)
rows = []
for name, g, src in [("Video-Foley (released)", "vf_released", "curve"), ("Video2RMS arch. (our features)", "v2_v2rms", "curve"),
                     ("ReWaS-style", "v2_rewasacc", "curve"), ("ImpactFormer dense only", "v2_envformer_dense", "curve"),
                     ("ImpactFormer no votes", "v2_envformer_novote", "event"), ("ImpactFormer (final)", "v2_envformer_full", "event")]:
    e, n = mean(g, "loud", "both_e_l1")
    rows.append({"model": name, "seeds": n, "E-L1": e,
                 "acc ±1 dB": 100 * mean(g, "loud", "active_acc2")[0], "acc ±3 dB": 100 * mean(g, "loud", "active_acc5")[0],
                 "acc ±6 dB": 100 * mean(g, "loud", "active_acc8")[0],
                 "F1@10": mean(g, src, "f1@10")[0], "F1@25": mean(g, src, "f1@25")[0], "F1@50": mean(g, src, "f1@50")[0],
                 "median ms": mean(g, src, "median_ms")[0]})
main = pd.DataFrame(rows).set_index("model")
display(main.style.format({"E-L1": "{:.3f}", "acc ±1 dB": "{:.1f}", "acc ±3 dB": "{:.1f}", "acc ±6 dB": "{:.1f}",
                           "F1@10": "{:.3f}", "F1@25": "{:.3f}", "F1@50": "{:.3f}", "median ms": "{:.1f}"})
        .highlight_max(subset=["acc ±3 dB", "acc ±6 dB", "F1@10", "F1@25", "F1@50"], color="#dbe8f9"))
""")
md("**Statistical tests** (paired bootstrap over test recordings, 2,000 resamples, one-sided p) for the final model:")
code("""
txt = open(os.path.join(ROOT, "results/job2b/analysis/report.md"), encoding="utf-8").read()
lines = [l for l in txt.splitlines() if l.startswith("| v2_envformer_full") and ("F1@25" in l or "active acc" in l or "E-L1" in l)]
tab = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
display(pd.DataFrame(tab, columns=["A", "B", "metric", "A − B", "95% CI", "p"]))
""")
md("**Generated audio** (240 test clips, Video-Foley's own generator for the first rows; only the curve differs):")
code("""
def md_table(path, start="| condition"):
    rows, on = [], False
    for l in open(path, encoding="utf-8"):
        if l.startswith(start): on, cols = True, [c.strip() for c in l.strip().strip("|").split("|")]; continue
        if on:
            if not l.startswith("|"): break
            if set(l.strip()) <= set("|-"): continue
            rows.append([c.strip() for c in l.strip().strip("|").split("|")])
    return pd.DataFrame(rows, columns=cols).set_index(cols[0])
tim = md_table(os.path.join(ROOT, "results/job6/analysis/report.md"))
qual = md_table(os.path.join(ROOT, "results/quality/report.md"))
audio = tim[["F1@25 (labels)", "F1@50 (labels)", "E-L1 (evaluate_v2s)", "hit count error"]].join(qual[["FAD", "CLAP-A"]])
display(audio)
""")
md("### The figures of the paper and thesis")
code("""
F = os.path.join(ROOT, "paper", "figs")
for name, cap in [("fig_tolerance_thesis.png", "Onset F1 vs matching tolerance: ImpactFormer's events lead at every tolerance."),
                  ("fig_loophole.png", "The official accuracy rule rewards near-silent output; active-step accuracy fixes it."),
                  ("fig_decay.png", "Predicted decay per material follows the decay measured in the audio."),
                  ("fig_audio.png", "Generated audio: better curves move up (timing) at the same FAD (quality); MMAudio trades timing for quality."),
                  ("fig_kshot.png", "Calibrating with a few labelled hits of the same recording removes per-recording offsets."),
                  ("fig_audit.png", "Model-free audit: per-recording motion-to-sound offsets of about ±20 ms in Greatest Hits."),
                  ("fig_frame_offsets.png", "fps=30 frame extraction misplaces frames by up to 30 ms; we use true timestamps.")]:
    display(Markdown(f"**{cap}**")); display(Image(os.path.join(F, name), width=640))
""")

# ------------------------------------------------------------------ part 6
md("""
---
## Part 6 — Audio demo: listen to it
The same test clip generated by Video-Foley's released generator from different loudness curves (same text prompt and
same random seed, so **only the curve differs**), and by MMAudio. Listen for whether the hits land on time.
""")
code("""
GEN = {"ground-truth curve (upper limit)": "results/job5/gen/gt", "ImpactFormer (final)": "results/job6/results_gen6a/gen/full",
       "ReWaS-style curve": "results/job6/results_gen6a/gen/rewas", "Video-Foley's own curve": "results/job5/gen/vf",
       "MMAudio (video + prompt)": "results/job6/results_mm/gen/mmaudio"}
AUDIO_CLIP = CLIP if os.path.exists(os.path.join(ROOT, GEN["ImpactFormer (final)"], CLIP + ".wav")) else \\
    sorted(os.listdir(os.path.join(ROOT, GEN["ImpactFormer (final)"])))[0][:-4]
display(Markdown(f"Clip **{AUDIO_CLIP}** — real recording:")); display(Audio(G.read_audio(AUDIO_CLIP), rate=16000))
for name, d in GEN.items():
    f = os.path.join(ROOT, d, AUDIO_CLIP + ".wav")
    if os.path.exists(f):
        display(Markdown(f"**{name}**")); display(Audio(f))
""")
md("""
### Editing one predicted event
Because ImpactFormer predicts explicit events, a sound designer can change one and regenerate. Same prompt and seed as the
unedited version: **base**, **remove** the marked hit, **shift** it 150 ms later, make its **decay ×4** longer.
""")
code("""
import soundfile as sf
z = np.load(os.path.join(ROOT, "kaggle/job5_items.npz"))
info = json.load(open(os.path.join(ROOT, "paper/figs/figs_info.json")))["edit"]
EC, et = info["clip"], info["t"]
display(Markdown(f"Edited clip **{EC}**, edited hit at **{et:.2f} s**"))
fig, axs = plt.subplots(4, 1, figsize=(10, 5), sharex=True)
for a, v in zip(axs, ["base", "remove", "shift", "decay"]):
    f = os.path.join(ROOT, "results/job5/gen", f"edit_{v}", EC + ".wav")
    w = sf.read(f)[0].astype(np.float32)
    rms = R.frame_rms(R.pad_or_trim(w))
    a.plot(tr, rms); a.axvline(et, color="C1", ls=":"); a.set_ylabel(v); a.set_xlim(et - 1, et + 1.5)
    display(Markdown(f"**{v}**")); display(Audio(f))
axs[-1].set_xlabel("time (s)"); plt.suptitle("loudness of the generated audio around the edited hit"); plt.tight_layout(); plt.show()
""")
md("""
---
## Summary
* **Architecture:** 13.5 M trainable weights; frozen Synchformer + DINOv2 + frame-difference streams aligned to true frame
  times; Conv + Transformer trunk; event head with frame votes; differentiable renderer; event-informed 64-class dense head.
* **Against Video-Foley's released model:** F1@25 ms 0.388 → 0.647, ±3 dB accuracy 36.8% → 45.4%, median timing error
  21.6 → 12.4 ms (all p < 0.001), with 6× fewer weights.
* **Generated audio (same generator):** F1@50 0.517 → 0.705 at the same FAD/CLAP quality; single events can be removed,
  moved or lengthened.
* **Honest limits:** a ReWaS-style L2 regressor has lower linear E-L1; strict within-frame timing could not be shown on raw
  labels; one dataset; Stage 2 generator is Video-Foley's (own generator = Phase II).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
