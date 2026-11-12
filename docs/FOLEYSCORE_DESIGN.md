# FoleyScore — Final System Design

**Version 1.0 · 2 Nov 2026** · Supersedes `docs/archive/NEW_SYSTEM_PROPOSAL.md` and `docs/archive/RESEARCH_PLAN.md`

> **Working title:** *FoleyScore: Grounded, Editable Multi-Track Foley Generation from Video via Predicted Acoustic Scores*

---

## 1. What we want (the goal in one paragraph)

A video-to-Foley system that works **like a real Foley artist**. It looks at a silent video and decides **which sounds are present**. For each sound it writes a **cue sheet** (the *Foley Score*: when, how loud, how bright). It then **performs** each sound as a separate stem and mixes them. The user can **edit** the score or prompts and regenerate. The system must be **fully automatic by default**, **refuse to invent sounds that aren't in the video**, and **beat Video-Foley** on its own benchmark while being **competitive with MMAudio** on open-domain video.

---

## 2. What the deep study found (why this design)

### 2.1 Video-Foley (TASLP 2025): our starting point, studied from paper + official code + released checkpoints

Pipeline: video → **Video2RMS** → RMS curve → **RMS-ControlNet + frozen AudioLDM (16 kHz)** → sound.

| Component | What it actually is (from code) |
|---|---|
| Video features | BN-Inception (ImageNet, 2015 model) on RGB + RAFT optical flow, 30 fps, 2048-d per frame |
| Video2RMS | 3 Conv1d + 2-layer BiLSTM + **linear layer over the time axis** (300 → 1250 frames, position-specific). 64 µ-law classes, Gaussian label smoothing |
| RMS2Sound | ControlNet copy of AudioLDM-S encoder, continuous RMS at 100 fps, CLAP prompt, **DDIM 200 steps**, CFG 3.5 on prompt only |
| Training data | Video2RMS: Greatest Hits (6 h). RMS-ControlNet: Freesound audio (~6,000 h), 300k steps |

**Weaknesses found** (beyond the four the authors list):

1. **Stage 1 is the bottleneck.** Video2RMS loudness accuracy is only **16.5% within ±1 dB, 36.1% within ±3 dB, 50.6% within ±6 dB** (Table I), with E-L1 0.080 vs 0.018 for the quantised ground truth. The features (2015-era ImageNet CNN + optical flow) and the position-specific linear upsampler are weak.
2. **It is not automatic.** Its headline numbers (FAD-P 27.2) use **the ground-truth audio as the prompt**. With the realistic text prompt (built from *human annotations* of material/action), FAD-P is **66.8**, which is *worse than plain AudioLDM text-to-audio (59.8)*. The system never infers *what* sound to make from the video.
3. Loudness only: no timbre/brightness control (authors' W5).
4. One sound source, no background, prompt ignored by Video2RMS (authors' W1–W4).
5. Slow (200 diffusion steps) and 16 kHz.

### 2.2 MMAudio (CVPR 2025): the strongest open engine

- Flow-matching transformer; **157M (S)** to 1.03B (L). It is also a top **text-to-audio** model (S-16k: FD_PANNs 14.42 on AudioCaps, better than AudioLDM 2-L and TANGO 2).
- It has a **frame-aligned conditioning path**: `c_f = Upsample(ConvMLP(F_sync)) + c_g`, injected per token through adaLN in every audio block. **This is the natural place to plug our score in** with one zero-initialised encoder.
- Open MIT code **with training scripts**; weights CC-BY-NC (fine for research). Latent rate 31.25 fps at 16 kHz, so our 125 fps score maps to it **exactly ×4**.
- Its authors argue *against* hand-crafted proxies (RMS, onsets) in favour of Synchformer features. **This gives our paper a clear scientific question** (see §3).

### 2.3 What others have done, and what is still open

| Work | What it does | What is still missing |
|---|---|---|
| Video-Foley (TASLP'25), FolAI (2025) | Video → **one** loudness/envelope curve → audio | Multi-feature, multi-source, automatic semantics |
| Sketch2Sound (ICASSP'25), Audio Palette (2025) | Loudness/brightness/pitch curves control text-to-audio | Curves come from **audio**, never predicted **from video** |
| SynSonic (2025) | Energy-envelope ControlNet for text-to-audio | No video |
| FoleyDirector (CVPR'26) | Time-segment *text scripts* steer V2A | Semantic segments, not acoustic curves; scripts supplied |
| MMAudio, HunyuanVideo-Foley, ThinkSound | End-to-end V2A, single mixed output | Not editable, no stems, hallucinate (Insertion Hallucination, 2510.08078) |
| Negative Audio Guidance (ECCV'26 sub.) | Generates tracks step by step | Text-driven; no explicit timing/loudness scores |
| FoleyGenEx / ControlFoley (2026) | Add reference-audio/text control to MMAudio | No interpretable per-source score |

**Open gap:** nobody predicts **source-specific, multi-feature acoustic scores from video**, trains them to **reject absent sources**, and uses them to drive a modern flow-matching generator with **editable stems**.

---

## 3. The scientific question of the paper

> *In the era of deep sync features, do explicit, interpretable acoustic scores still help video-to-audio generation, and what do they enable that end-to-end models cannot?*

Hypotheses we test:
- **H1:** A modern score predictor (Synchformer + CLIP + transformer) beats Video2RMS by a large margin on Greatest Hits.
- **H2:** Adding the predicted score on top of MMAudio's own video features (hybrid mode) **improves timing (E-L1, onset AP, DeSync) without hurting quality**.
- **H3:** Query-grounded scores with negative-query training **reduce hallucinated sounds**.
- **H4:** Scores enable **multi-source stems and precise editing**, which end-to-end models can't do.

---

## 4. Architecture

```
                         ┌───────────────────── frozen encoders (from MMAudio pipeline) ─────────────────────┐
 silent video ──────────►│ Synchformer visual (24 fps, 768-d)     CLIP DFN5B ViT-H/14 visual (8 fps, 1024-d)  │
                         └───────────────┬──────────────────────────────────────┬────────────────────────────┘
                                         │                                      │
                         ┌───────────────▼──────────────────────────────────────▼────────────────────────────┐
 query text (track) ───► │  STAGE 1 · Grounded Score Predictor (GSP)   ~25M params, trained by us            │
 (CLIP text, same space  │  fuse → 8-layer Transformer (d=512, RoPE) · query via adaLN-Zero + cross-attn     │
  as CLIP visual)        │  → interp+conv upsampler 24 → 125 fps                                             │
 "" (null query = mix) ─►│  heads: Loudness L(t) 64 µ-law bins · Brightness B(t) 32 log-Hz bins              │
                         │         Onset O(t) (aux) · Presence gate g (clip-level) · Source tagger (310 cls) │
                         └───────────────────────────────┬───────────────────────────────────────────────────┘
                                                         │  FOLEY SCORE per track k: {L_k(t), B_k(t), g_k}
                                                         │  ◄── user may EDIT (shift / scale / brighten)
                         ┌───────────────────────────────▼───────────────────────────────────────────────────┐
 track prompt ──────────►│  STAGE 2 · Score-to-Sound (S2S) = MMAudio-S (frozen) + Score Adapter              │
 (+ video feats in       │  ScoreEnc: Conv1d stack, stride 4 (125 → 31.25 fps), zero-init output             │
  hybrid mode)           │  c_f' = c_f + ScoreEnc(L,B)  → per-token adaLN in every audio block               │
                         │  trainable: ScoreEnc (~1M) + LoRA r=16 on audio-stream blocks (~3M)               │
                         └───────────────────────────────┬───────────────────────────────────────────────────┘
                                                         ▼
                      stems (one per track) ──► score-matched mixer ──► final soundtrack + editable stems
```

### 4.1 The Foley Score (representation)

For each track *k*, at **125 fps** (8 ms; identical to Video-Foley so Table I is directly comparable):

| Channel | Definition | Encoding |
|---|---|---|
| **L_k(t) Loudness** | Frame RMS (win 512, hop 128 @ 16 kHz), zero-phase smoothed (exact Video-Foley recipe) | µ-law, 64 bins (Video-Foley compatible) |
| **B_k(t) Brightness** | Spectral centroid (n_fft 1024, hop 128), log-frequency 50 Hz–8 kHz | 32 bins; masked where L is silent |
| **O_k(t) Onset** (aux only) | Spectral-flux onsets (librosa) | Binary, ±1 frame soft |
| **g_k Presence** | Is this source audible in the clip? | Binary |

*Why these:* loudness carries timing and intensity (proven by Video-Foley/T-Foley). Brightness carries **material and timbre** (metal and glass are bright; cloth and carpet are dull), which addresses FlatSounds' finding that models ignore physics. Pitch is left out: it is irrelevant for most Foley and leaks timbre (Sketch2Sound).

### 4.2 Stage 1: Grounded Score Predictor (GSP)

- **Inputs:** Synchformer (motion/timing) + CLIP visual (material/object), both frozen and both already used by MMAudio, so **one feature extraction serves both stages and the MMAudio baseline**.
- **Query** is encoded with the *same CLIP model's text encoder*, so query and visual features share one embedding space, which makes grounding easier.
- **Fusion:** CLIP repeated to 24 fps; `x = W_s·sync + W_c·clip + RoPE`.
- **Backbone:** 8-layer bidirectional Transformer, d=512, 8 heads. The query enters through adaLN-Zero (global) **and** cross-attention to the 77 query tokens.
- **Upsampler:** linear interpolation 24 → 125 fps + 2 Conv1d (k=5). This is translation-equivariant, unlike Video-Foley's position-specific time-axis Linear.
- **Losses:** `CE_GLS(L) + λ_B·CE_GLS(B)·mask + λ_O·BCE(O) + λ_g·BCE(g) + λ_tag·CE(tag)`.
- **Query sampling** (the key training idea):

| Query type | Prob. | Target |
|---|---|---|
| **Positive** (class label / annotation text, with templates) | 0.55 | Score of the clip's audio |
| **Null** `""` | 0.15 | Score of the full mix (= Video2RMS behaviour, for direct comparison and hybrid mode) |
| **Hard negative** (a class from a *different* AudioSet top-level category) | 0.20 | Silence, g = 0 |
| **Composite query** (Mix-and-Score, below) | 0.10 | Score of that source only |

- **Mix-and-Score compositing:** two clips of different classes are placed side by side (each squeezed to half width), with audio = a + γ·b, γ ∈ [−6, +6] dB. Query A → score(a), query B → score(γ·b), null → score(mix). This gives **exact multi-source supervision with zero annotation**. It is new for V2A: mix-and-separate tricks exist only in separation and localisation work.

### 4.3 Stage 2: Score-to-Sound (S2S)

- **Engine:** MMAudio-S-16k (157M) for all experiments. MMAudio-S-44.1k (same size) for the final high-quality demo if time allows.
- **Score Adapter:** `ScoreEnc(L, B)` = Conv1d 2→128→256 (GELU), stride 4 → Linear 256→448, **zero-initialised**, added to `c_f`. At step 0 the model is exactly MMAudio, so training is stable.
- **Training data** (no annotation needed; scores are computed from the audio):
  - VGGSound train-subset audio + label text (video features kept 50% of the time, so hybrid mode is learned)
  - Greatest Hits train audio + annotation-template text (video features 50%)
  - Clotho (audio-text) for diversity (video = MMAudio's learned empty tokens)
- **Score-noise augmentation (new; fixes two-stage error propagation):** with p=0.5, blur (σ ≤ 2 frames), time jitter (±2 frames), gain offset (±3 dB), random B-channel drop (so L-only mode works). 10% full score dropout enables score-CFG.
- **Inference guidance (decoupled):**
  `v̂ = v(∅,∅) + w_t·[v(T,∅) − v(∅,∅)] + w_s·[v(T,S) − v(T,∅)]`, with a separate text weight `w_t` and score weight `w_s`. Euler, 25 steps (vs Video-Foley's 200 DDIM), so it is **about 8× faster**.

### 4.4 Composition and modes

| Mode | What happens |
|---|---|
| **Auto** (default) | Tagger proposes top-k sources (k ≤ 3, p ≥ τ) → GSP scores each and drops tracks with g < 0.5 → S2S makes one stem per track → **score-matched mixer** (per-stem gains fitted so the mix's RMS matches the null-query score) |
| **Prompted** | User supplies track prompts (like Video-Foley's text mode, a fair comparison) |
| **Hybrid** | Single track, S2S also receives MMAudio's video features. This is the **direct "MMAudio + score" comparison for H2** |
| **Edit** | User edits L/B curves (move a hit, ×2 louder, brighter) → regenerate one stem only |

### 4.5 Stretch modules (only if ahead of schedule, in this order)

1. **Latent Score Probe Guidance (training-free):** a tiny conv probe maps MMAudio latents to (L, B) and is trained in minutes on cached latents. During sampling, a gradient step pushes the predicted clean latent's probe output toward the target score, which tightens control adherence with no retraining.
2. **VLM planner:** Qwen2.5-VL (4-bit) proposes open-vocabulary track prompts and GSP's gate verifies them ("propose-and-verify").
3. **Ambience track:** a scene-level prompt with a flat, low score.

---

## 5. Data

| Dataset | Use | Size / access |
|---|---|---|
| **Greatest Hits** (low-res 456×256) | Stage 1 train/test with **Video-Foley's exact split files** (`external/video-foley/filelists`); Stage 2 train; main comparison | 20 GB, CC-BY 4.0, andrewowens.com/vis |
| **VGGSound** subset | Stage 1 + 2 training (~20k clips), test subset (~1–1.5k) | HF mirror `Loie/VGGSound`, 2–3 archives of ~17 GB, test IDs from CSV |
| **Clotho v2** | Stage 2 audio-text diversity | Zenodo, small |
| **FoleyBench** (ICASSP'26) | Extra open-domain test, if released | check |
| **Mix-and-Score composites** | Multi-source train/test | Generated by us from the above |

All features (Synchformer, CLIP visual/text, VAE latents, scores) are precomputed once on Kaggle with MMAudio's own extraction scripts, then training runs from small feature files.

---

## 6. Evaluation

### 6.1 Main comparisons

| # | Experiment | Metrics | Compared with |
|---|---|---|---|
| **T1** | Stage 1 on Greatest Hits (10 s, Video-Foley protocol) | E-L1, Acc ±1/3/6 dB; plus brightness error, onset AP | Video2RMS (published Table I); ablations of our GSP |
| **T2** | Stage 2 with oracle (ground-truth) scores | E-L1, FAD-P/FAD-C (fadtk), CLAP | Video-Foley RMS2Sound with ground-truth RMS (we have the checkpoint); MMAudio text-only |
| **T3** | End-to-end on Greatest Hits (text mode + auto mode) | FAD-P, FAD-C, E-L1, CLAP, onset AP | Video-Foley (published Table II text row + our rerun), MMAudio-S/L |
| **T4** | End-to-end on VGGSound test subset | av-benchmark: FD_PaSST/PANNs/VGG, KL, IS, IB-score, DeSync + E-L1, onset AP | MMAudio-S-16k, MMAudio-L-44k-v2, Video-Foley (label prompt) |
| **T5** | Multi-source (Mix-and-Score test set) | Per-stem E-L1 and CLAP, mix FAD | MMAudio with combined prompt |
| **T6** | Hallucination (absent-source queries) | False-sound rate (energy above threshold), gate AUROC | MMAudio/FoleyCrafter with the same prompt |
| **T7** | Controllability (edited scores) | Correlation of target vs generated L/B | Video-Foley (L only) |
| **T8** | Human study (20 raters × ~12 clips, Video-Foley style) | MOS: quality, timing, material, action | Video-Foley, MMAudio, ground truth |

**Sync-metric caution:** DeSync uses Synchformer, which our model also uses, and a 2026 study (2608.25157) questions what sync metrics measure. We therefore always report E-L1 + onset AP + human MOS alongside DeSync.

### 6.2 Ablations

Video features (sync / CLIP / both) · BiLSTM vs Transformer · score channels (L / L+B / L+B+flatness) · negative queries on/off (→ T6) · composites on/off (→ T5) · score-noise augmentation on/off (robustness to predicted scores) · adapter-only vs +LoRA · score-guidance weight w_s · hybrid vs score-only.

---

## 7. Compute plan

| Job | Where | Estimate |
|---|---|---|
| Feature extraction: GH (~2.9k × 10 s) + VGGSound (~22k × 8 s) + composites (~5k) | Kaggle T4 | ~8–10 GPU-h |
| Score extraction (librosa) | Kaggle CPU | ~1–2 h |
| Stage 1 runs (~25M params on cached features) | Kaggle T4 | ~2–4 h per run × ~6 runs |
| Stage 2 adapter on MMAudio-S-16k (~30k steps) | Kaggle T4 (2 sessions) **or** A100 ~3 h | ~15 T4-h or ~$10 A100 |
| Generation + evaluation + baselines | Kaggle T4 | ~15–20 GPU-h |
| Optional 44.1 kHz variant / extra sweeps | Cloud A100 | ~$30–60 |

Total: about **50–70 Kaggle GPU-hours over 2.5 weeks** (Kaggle gives about 30/week) plus **$20–60 of cloud** as a safety margin. The local RTX 3050 (4 GB) is used only for writing and testing code.

---

## 8. Timeline (Day 1 = Mon 2 Nov 2026 → draft paper Thu 19 Nov)

| Dates | Work | Milestone / check |
|---|---|---|
| **2–3 Nov** | Project skeleton; Kaggle env; download GH low-res + 2 VGGSound archives; run MMAudio + feature extraction; score extraction; check MMAudio at 10 s | Features cached |
| **4–5 Nov** | GSP v1 (positive + null queries) on GH | **M1: beat Video2RMS Table I** |
| **4–8 Nov** (parallel) | Stage 2 Score Adapter training on MMAudio-S-16k | — |
| **6–8 Nov** | GSP v2: + VGGSound, negatives, brightness, tagger | Gate AUROC, brightness accuracy |
| **9 Nov** | **Go/no-go:** does S2S with ground-truth score beat RMS2Sound on E-L1? If not, fall back to RMS-ControlNet as Stage 2 (Stage 1 stays new) | **M2** |
| **9–11 Nov** | Mix-and-Score composites; full pipeline (auto/hybrid/edit); stretch 1 if ahead | End-to-end demo |
| **12–14 Nov** | T1–T7 + ablations; send human-study form | Tables |
| **15 Nov** | **Freeze results**; figures (architecture, score plots, edit demo, stems) | **M3** |
| **16–18 Nov** | Write paper (6-page IEEE format) | Full draft |
| **19 Nov** | Polish, supervisor review | **Draft done** |
| 20 Nov → 30 Dec | Human-study results, extra sweeps, revisions, arXiv, ICME 2027 submission (listed deadline **30 Dec**, verify) | Submission |

---

## 9. Risks and fallbacks

| Risk | Likelihood | Fallback |
|---|---|---|
| Stage 2 adapter doesn't follow the score well | Medium | Unfreeze adaLN MLPs fully; raise w_s; last resort: Video-Foley's released RMS-ControlNet (paper becomes "Grounded Multi-Track Score Prediction") |
| MMAudio quality drops at 10 s on Greatest Hits | Medium | Evaluate GH at 8 s and rerun Video-Foley ourselves (needs RAFT flow, ~6 GPU-h) |
| Composites don't transfer to real multi-source scenes | Medium | Report composite results honestly + qualitative real examples; still novel training signal |
| VGGSound false negatives (unlabelled sounds) hurt negative queries | Medium | Negatives only from different AudioSet top-level categories; report gate precision |
| Kaggle quota / disk | Medium | Stream archives and keep only features; cloud A100 for Stage 2 |
| Overlapping paper appears | Low–Med | arXiv check every 3 days; our combination + H2 analysis is the defence |

---

## 10. Why this is a strong paper (reviewer view)

| Capability | Video-Foley | MMAudio | FoleyDirector | **FoleyScore** |
|---|:-:|:-:|:-:|:-:|
| Infers *what* to sound from video (no human prompt) | ✗ | ✓ | ✓ | **✓** |
| Explicit, editable timing/intensity | ✓ (RMS) | ✗ | ~ (text segments) | **✓ (L+B)** |
| Timbre/brightness control | ✗ | ✗ | ✗ | **✓** |
| Multiple sources as separate stems | ✗ | ✗ | ~ | **✓** |
| Trained to reject absent sounds | ✗ | ✗ | ✗ | **✓** |
| Generator trainable from audio-only data | ✓ | — | ✗ | **✓** |
| Sampling steps / sample rate | 200 / 16 kHz | 25 / 16–44.1 kHz | — | **25 / 16 (44.1) kHz** |

**Paper contributions (final):**
1. **Foley Score**, a multi-track, multi-feature, editable intermediate representation for V2A.
2. **Grounded Score Predictor**: query-conditioned, trained with hard-negative queries and Mix-and-Score compositing, giving per-source scores and presence from video.
3. **Score-to-Sound**: a zero-initialised score adapter in MMAudio's frame-aligned adaLN path, trained annotation-free with score-noise augmentation and decoupled score guidance.
4. **Evidence** that explicit scores complement deep sync features (H2), plus large gains over Video-Foley, fewer hallucinations, and stem-level editing.

---

## 11. Code layout (to be created)

```
EnvFormer\
├── docs\                    design docs (this file), paper drafts
├── external\video-foley\    official Video-Foley code (reference only)
├── video-foley-assets\      released Video-Foley checkpoints + test videos
├── papers\                  reading list
└── foleyscore\
    ├── configs\             yaml configs
    ├── data\                dataset lists, score extraction, compositing
    ├── features\            wrappers around MMAudio feature extractors
    ├── stage1_gsp\          Grounded Score Predictor model + training
    ├── stage2_s2s\          Score adapter + MMAudio fine-tuning
    ├── pipeline\            auto / prompted / hybrid / edit inference + mixer
    ├── eval\                metrics (E-L1, onset AP, av-benchmark/fadtk wrappers)
    └── kaggle\              notebooks for each Kaggle job
```

## 12. Key references

Video-Foley (arXiv 2408.11915) · MMAudio (2412.15322) · FolAI (2412.15023) · Sketch2Sound (2412.08550) · Audio Palette (2510.12175) · SynSonic (2509.18603) · FoleyDirector (2603.19857) · CAFA (ICCV'25) · T-Foley (ICASSP'24) · SyncFusion (ICASSP'24) · CondFoleyGen (CVPR'23) · Negative Audio Guidance (2506.20995) · Foley-Omni (2606.03672) · Insertion Hallucination (2510.08078) · FlatSounds (2605.30339) · FoleyBench (2511.13219) · Sync-metrics study (2608.25157) · Greatest Hits (Owens et al., CVPR'16)
