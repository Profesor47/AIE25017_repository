# Stage 1 Paper Plan: EnvFormer (video → sound envelope)

**Version 1.0 · 2 Nov 2026** · Part of the FoleyScore system (`docs/FOLEYSCORE_DESIGN.md`). This document narrows the first paper to **Stage 1 only**: predicting the sound's loudness envelope (RMS) from silent video.

> **Working title:** *Seeing Between Frames: Event-Aware Sub-Frame Envelope Prediction for Video-to-Foley*
> **Model name:** **EnvFormer** (tentative)

---

## 1. The goal

Given a silent video, predict **when sounds happen and how loud they are**, at 8 ms resolution, as accurately as possible. The prediction should also be **interpretable**: a list of sound events, each with an onset time, strength and decay.

Why this is worth a paper:
- In two-stage Foley systems (Video-Foley TASLP'25, FolAI, and our future FoleyScore), **this step decides timing**. If it is wrong, the generated sound is out of sync, however good the audio generator is.
- The current best model, **Video2RMS, is weak**: 16.5% / 36.1% / 50.6% accuracy within ±1/3/6 dB on Greatest Hits. Nobody has improved it since (checked Nov 2026).
- Its training signal is **free** (RMS comes from the audio, no labels), so a better model can also be trained on much more video.

## 2. What is new (four contributions, each with its own measurement)

| # | Contribution | What it fixes | How we prove it |
|---|---|---|---|
| **C1** | **Multi-rate visual encoder.** Frozen Synchformer (audio-visual sync features) + DINOv2 per-frame features + frame-difference motion maps at the video's native 30 fps (+ optional CLIP semantics) | Video2RMS uses a 2015 ImageNet CNN + expensive RAFT optical flow. Synchformer alone has only ~80 ms true time resolution (16-frame windows → 8 tokens) | Feature ablation table |
| **C2** | **Event branch with frame voting and a differentiable envelope renderer.** For every video frame the model predicts: is there a sound onset here, how strong, how fast it decays. **Every frame within ±3 frames of a hit also votes for its exact time** (signed distance + learned uncertainty, β-NLL); votes are merged by a differentiable mean-shift. A differentiable renderer turns the events into an RMS curve at 125 fps | Frame-level models can't place a hit more precisely than one video frame (33 ms) and give no interpretable events; a single-frame offset gets timing supervision from only ~6% of frames | Onset timing error in **ms**, onset F1 at ±10/25/50 ms; votes vs single-frame offset ablation; decay-vs-material analysis |
| **C3** | **Event-informed dense decoder.** The rendered event curve is fed as a *prior* into a 125-fps classification head (64 µ-law bins, Video-Foley's loss). The dense head can use or ignore it, so the event branch can't make results worse | Keeps full compatibility with Video-Foley's metrics and RMS-ControlNet | Main table: E-L1, ±dB accuracy |
| **C4** | **Annotation-free event supervision.** Event targets (onset, sub-frame offset, peak, decay) come from **automatic analysis of the training audio**. Greatest Hits human hit labels are used **only for evaluation** | No human labels needed, so it scales to VGGSound | Compare automatic vs human-label training; optional VGGSound pre-training |

### Closest prior work (checked 2 Nov 2026; cite and compare)

| Work | What it predicts from video | Gap we fill |
|---|---|---|
| Video2RMS (Video-Foley, TASLP'25), FolAI | RMS envelope, µ-law classes | frame-level timing, no events |
| ReWaS (AAAI'25, arXiv 2407.05551) | energy curve: frozen Synchformer + 2 Transformer blocks + MLP, L2 regression, ~45 ms segments | coarse timing, no events; **baseline row: sync-only + regression** |
| SyncFusion (arXiv 2310.15247), ReWaS-Onset | binary onset per video frame | no sub-frame time, no strength/decay; **baseline row: our model with offset/votes off** |
| Action Dubber / TA²Net (ICML'25, arXiv 2506.13320) | timing of audible actions from motion (no audio), Audible623 benchmark | timing only, no loudness/decay, not used for Foley; code public, so try it as a timing baseline |
| EchoFoley (CVPR'26, arXiv 2512.24731) | editable symbolic sound events for generation | its events are not grounded in sub-frame video timing |

Also: a **reproduction of the baseline** with the released Video2RMS checkpoint on our data pipeline, and a **downstream test**: we plug our predicted RMS into Video-Foley's *own released* RMS-ControlNet. Same audio generator, better Stage 1, so any improvement in the final audio comes from our contribution.

## 3. Architecture

```
10 s silent video (30 fps)
 ├─ Synchformer visual (frozen) ── 16-frame windows → tokens, true res ≈ 80 ms ─┐
 ├─ DINOv2-S/14 per frame (frozen) ── CLS + patch-change grid, 30 fps ──────────┤  resample all to 30 fps,
 ├─ frame-difference grid (8×8, no network), 30 fps ────────────────────────────┤  project to d=384, sum
 └─ CLIP ViT-H/14 (frozen, optional, MMAudio's) ── 8 fps semantics ─────────────┘  + stream embeddings
                                    │
                    2 × Conv1d block (k=5) + 6 × Transformer (d=384, 6 heads, RoPE)   ≈ 12M params
                                    │  H: 300 tokens (one per video frame)
             ┌──────────────────────┴───────────────────────┐
     EVENT HEAD (per frame i)                         DENSE PATH
     p_i  onset probability                           H interpolated 30 → 125 fps
     δ_i  sub-frame offset ∈ (0,1)                            │
     A_i  peak RMS                                   concat [ H↑, µ(E(t)), Δµ(E(t)) ]   ← event prior
     τ_i  decay time                                          │
             │                                       2 × Conv1d + Linear → 64 µ-law bins @125 fps
     DIFFERENTIABLE RENDERER                                  │
     t_i = (i+δ_i)/30 s                              CE with Gaussian label smoothing (Video-Foley loss)
     e_i(t) = A_i·σ((t−t_i)/α)·exp(−(t−t_i)₊/τ_i)              │
     E(t) = sqrt(Σ_i p_i·e_i(t)²) → same zero-phase           ▼
            low-pass as the ground truth ─────────►  RMS curve (classes / continuous)  +  event list
```

### Losses

`L = CE_GLS(dense) + λ_ev·[ FocalBCE(p, ŷ) + ŷ·(|δ−δ*| + |µA−µA*| + |log τ − log τ*|) ] + λ_r·L1(µ(E), µ(RMS*))` (+ optional brightness auxiliary)

- `CE_GLS` is Video-Foley's exact loss (64 bins, W=2), so the dense head is directly comparable.
- Event targets ŷ, δ*, A*, τ* come from the audio: spectral-flux onsets with parabolic peak refinement → frame index and sub-frame offset; peak RMS after onset; decay = slope of log-RMS after the peak.
- Render loss: the events alone must already explain the envelope (L1 in µ-law domain).

### Decoding (inference)

`argmax` (Video-Foley compatible) · `expectation` (continuous curve for RMS-ControlNet) · `Viterbi` with a smoothness penalty on bin jumps (removes per-frame jitter; training-free).

## 4. Evaluation protocol (copied exactly from Video-Foley's code)

- **Data:** Greatest Hits, Video-Foley's split files (`external/video-foley/filelists`): **2,212 train / 732 test** 10 s clips. Clip `name_k` = seconds [10k, 10k+10). Audio 16 kHz mono, video 30 fps.
- **Target:** RMS with window 512, hop 128, 192 samples of reflect padding each side → **1250 frames**. Zero-phase elliptic low-pass (`ellip(4, 0.01, 120, 0.125)`, `filtfilt`). Discretised to **64 bins**: µ-law (µ=63), `rms_min = 0.01`, `bucketize(right=True)`.
- **Metrics per clip, then averaged:** drop frames where *both* prediction and target are class 0 (silent). **E-L1** = mean |undiscretised prediction − continuous target| in linear RMS. **Acc ±1/3/6 dB** = prediction within ±2/5/8 bins of target.
- **Onset metrics (new):** against Greatest Hits human hit annotations (`*_times.txt`): CondFoleyGen onset Acc/AP (±0.1 s), **F1 at ±25/±50 ms, median timing error (ms)**.
- **Validation:** 10% of *training videos* (grouped by recording, so no leakage) for early stopping. The test set is never used for tuning.

### Tables in the paper

| Table | Rows | Columns |
|---|---|---|
| **T1 Main (Greatest Hits)** | random · regression · Video2RMS (published) · **Video2RMS (reproduced, our pipeline, released ckpt)** · Video2RMS architecture + our features · EnvFormer dense-only · **EnvFormer full** · (+ VGGSound pre-training) | E-L1, Acc ±1/3/6 dB, params |
| **T2 Timing** | Video2RMS · EnvFormer dense-only · EnvFormer full | Onset Acc/AP, F1@25/50 ms, median error (ms) |
| **T3 Downstream audio** (RMS-ControlNet, released) | GT RMS (oracle) · Video2RMS → RMS-ControlNet (= Video-Foley) · **EnvFormer → RMS-ControlNet** | E-L1, FAD-P, FAD-C, CLAP (text and audio prompts, Video-Foley settings) |
| **T4 Ablations** | Feature streams · backbone (BiLSTM vs Transformer) · event branch parts (**votes vs single-frame offset** / no offset / no render loss / no prior) · decoding · auto vs human event labels | E-L1, Acc, F1@10/25 ms, median ms |

**Synthetic evidence for votes (2 Nov, 2 seeds, small model, 60 epochs):** median timing error 4.9 → 2.9 ms, F1@10 ms 0.81 → 0.98, Acc ±3 dB 0.279 → 0.284, E-L1 0.0648 → 0.0683 (within the vote runs' seed spread 0.064–0.072). Real-data verdict comes from Job 2 (`envformer_full` vs `envformer_novote`).
| **F1–F3 Figures** | RMS curves vs GT; predicted decay per material (metal ≫ cloth); timing-error histogram | — |
| **T5 Open-domain (if time)** | AVSync15 / VGGSound test: Video2RMS-arch vs EnvFormer vs **envelope of MMAudio's generated audio** | E-L1, onset F1 |

T5's last row tests the question raised by the MMAudio authors: *do explicit envelopes beat what an end-to-end model implicitly produces?*

## 5. Compute and data (Kaggle T4)

| Job | Estimate |
|---|---|
| Download Greatest Hits low-res (20 GB) + cut 2,944 clips + audio targets | ~1–1.5 h |
| DINOv2-S @30 fps + frame-diff (883k frames) | ~0.5 h |
| Synchformer (88k windows) | ~1 h |
| CLIP ViT-H @8 fps (optional, 236k images) | ~2–3 h |
| **Baseline reproduction:** RAFT flow + BN-Inception on 732 test clips, evaluate released Video2RMS | ~3–5 h (background) |
| EnvFormer training (~12M params, 2.2k clips) | **~20–40 min per run**, so dozens of ablations are cheap |
| Downstream RMS-ControlNet generation (732 clips × 2 systems, 200 DDIM steps) | ~4–6 h |
| *(Optional)* VGGSound pre-training features (~15k clips) | ~6–8 h |

Saved features are about 1 MB per clip (~3 GB total), which fits Kaggle's 20 GB output limit. **No paid GPU is needed for Stage 1.**

## 6. Timeline

| Dates | Work | Done when |
|---|---|---|
| 2 Nov ✅ | Code: targets, exact metrics, CE-GLS, Video2RMS re-implementation, EnvFormer, training/eval; local tests | **Done:** 12 tests pass; synthetic run learns (event onsets F1 0.996 vs 0.84 from curves) |
| 3–4 Nov | Kaggle job 1: download Greatest Hits, cut clips, targets, DINOv2/frame-diff/Synchformer features | Feature dataset saved |
| 5 Nov | First runs: Video2RMS-arch on our features, EnvFormer dense-only | **M1: beat 0.080 / 0.361** |
| 5–6 Nov | Kaggle job 2 (background): baseline reproduction with released checkpoint | Our metrics reproduce Table I |
| 6–8 Nov | Event branch + render loss; onset evaluation | **M2: sub-frame timing gain (ms)** |
| 9–10 Nov | Ablations (T4); downstream RMS-ControlNet (T3) | Tables T1–T4 |
| 11–13 Nov | Optional: VGGSound pre-training, AVSync15 open-domain (T5); figures | — |
| 14 Nov | **Freeze results** | — |
| 15–18 Nov | Write paper (IEEE 4–6 pages) | Draft |
| 19 Nov | Supervisor review | **Draft done** |

**Venue:** ICME 2027 (listed deadline 30 Dec 2026, verify), IEEE Signal Processing Letters (rolling), or Interspeech 2027. The full FoleyScore system (Stage 1 + 2) becomes the follow-up journal paper.

## 7. Risks

| Risk | Plan |
|---|---|
| New features don't beat optical flow on timing | The frame-diff stream is a cheap flow substitute. If needed, add the RAFT flow we already compute for the reproduction |
| Event branch doesn't improve E-L1/accuracy | The dense head can ignore the prior, so it never hurts. The paper's timing claims rest on T2 (ms error, F1@25 ms) and interpretability |
| Our pipeline differs from Video-Foley's (low-res video, re-encoded audio) | Reproduction job: evaluate their released checkpoint on our pipeline and report both numbers |
| Small dataset overfits a transformer | Strong dropout, frozen features, early stopping on validation; optional VGGSound pre-training |

## 8. Code map

```
foleyscore/
  rms.py            exact Video-Foley RMS / µ-law / bins / zero-phase filter (numpy + torch)
  targets.py        audio → RMS targets, event targets (onset, offset, peak, decay), brightness
  metrics.py        E-L1 + Acc±k (exact protocol), onset metrics (F1@tol, ms error, Acc/AP)
  losses.py         CE-GLS (exact), focal BCE, event + render losses
  decode.py         argmax / expectation / Viterbi
  models/video2rms.py   re-implementation of Video2RMS (any input features)
  models/envformer.py   EnvFormer + differentiable envelope renderer
  data/greatest_hits.py split lists, annotation parsing, clip cutting (ffmpeg)
  data/dataset.py       feature dataset (one .npz per clip)
  features/             frame-diff, DINOv2, Synchformer/CLIP (MMAudio) extractors
  train_stage1.py, eval_stage1.py
configs/stage1_*.yaml
kaggle/             notebooks/scripts for each Kaggle job
tests/              synthetic tests (run locally on CPU)
```
