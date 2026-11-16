# Paper evidence plan (3 Nov 2026)

What we can claim, what proves it, and which result decides each claim. Every test below
is fixed **before** the runs, so the paper reports what the data says, not what we hoped.

## 1. Where we stand after Jobs 2 and 3

| Claim | Evidence now | Status |
|---|---|---|
| Event representation (onset, peak, decay + differentiable renderer) times hits better than reading onsets off a dense loudness curve | Same model: event head F1@25 0.604 vs dense curve 0.553; F1@50 0.782 vs 0.724; AP 0.72 vs 0.63 (1 seed) | Promising; needs seeds + significance |
| Predicted decay is physically meaningful | Spearman 0.66 with audio decay over 8,396 hits; materials ordered correctly (metal 60/69 ms, rock 15/13) | Strong; needs within-material test and baselines |
| Better loudness than Video2RMS with fewer weights | E-L1 0.0364 vs 0.0409, ±3 dB 43.8 vs 40.2 %, 13.5 M vs 82.7 M weights, 7× faster training; wins under all 6 scoring rules (1 seed) | Promising; needs seeds |
| Sub-frame timing ("between frames") | Inside-frame error 9.3 ms, no better than guessing the frame centre (8.1 ms) | **Not supported yet**: the frame times were wrong by up to 30 ms, so the sub-frame target was mostly noise. Retest after the fix. |
| Frame voting helps | No gain on real data | Dropped as a contribution; kept as an ablation |
| Common preprocessing (ffmpeg fps=30 on 29.97 fps video) shifts frames | Measured on all 943 clips: mean 8.5 ms, max 30 ms, 585 clips with a repeated frame; correcting times after training improves every model, the opposite sign hurts | Proven |
| Video-Foley's accuracy rule has a loophole | "Always quietest class" scores 79.5 % at ±1 dB (drop both-silent) but 19.9 % on active steps | Proven |
| Greatest Hits has per-recording timing offsets between visible motion and labelled hit | Model-free audit over 813 recordings, 18,602 hits: per-recording lag std 23.5 ms, split-half r = 0.93; ~11 ms of it explained by material (soft surfaces later), ~21 ms per recording. Barely clusters by recording day (ICC 0.06, between-day std 5 ms vs within-day 21 ms), stable within a recording (halves r = 0.76): behaves like a per-file A/V start offset | Proven that it exists; cause most likely per-file A/V offset (capture style not excluded). Bounds F1@10 ms for any video-only model. |
| Re-synced training (new, 3 Nov): remove each training recording's offset from its sound targets, keep the material part | Built; corrections from training recordings only (615 of 731, typical 15 ms, empirical-Bayes shrinkage); test labels untouched | To test in Job 2b (C7) |

## 2. Paper story (revised)

**Main contribution: explicit sound events from silent video.** ImpactFormer predicts a list of sound
events (time, peak, decay), renders them with a differentiable envelope model and uses them
as a prior for Video-Foley's 64-class loudness head. Events are editable controls for a
generator, and they are measurably physical (decay per material).

**Second contribution: timing done right — diagnose, then fix.** (a) Feature pipelines that resample
29.97 fps video to 30 fps misplace frames by up to a frame; we keep real frame times end to end
(timestamp-exact multi-rate fusion). (b) A model-free audit (equivalent-time sampling of
hit-locked motion) shows per-recording motion/sound offsets of about ±20 ms in Greatest Hits, larger
than half a frame, so they swamp any sub-frame training signal and cap 10 ms timing for any video-only
model. (c) **Audit-guided re-synced training**: we remove each training recording's offset from
its sound targets (keeping the visible material part), so the model learns from consistent timing.
(d) We show the model's remaining per-recording bias follows the audit lag, and report timing after
calibration with K = 1, 3, 10 labelled hits of the same recording (never the scored clip) — a
practical Foley workflow: tap one hit, the rest of the scene snaps into sync.

Why this is the strongest version of the story: the offset noise (std ~20 ms) is larger than half
a frame (16.7 ms), which explains why the sub-frame head could not beat the frame-centre guess.
If re-synced training lets it beat the frame-level baseline (C1 on the re-synced pair), the paper
has a causal chain: problem found by a model-free test → fix → measurable gain.

**Third contribution: a fairer loudness metric.** Active-step accuracy closes the silence loophole.

Title depends on test C1:
- C1 passes: "Seeing Between Frames: Event-Aware Sub-Frame Envelope Prediction for Video-to-Foley"
- C1 fails: "Seeing Sound Events: Explicit, Physically Grounded Event Prediction for Video-to-Foley Envelopes"

## 3. Runs (Job 1b + Job 2b) and what each one proves

Data v2 = Job 1b features with true frame times. Data v1 = old features. 3 seeds unless noted.

| Run group | Purpose |
|---|---|
| v2_envformer_novote | main model |
| v2_envformer_resync | main model + re-synced training (candidate final model) |
| v2_envformer_resyncframe | frame-level events + re-synced training (fair sub-frame test on clean labels) |
| v2_envformer_full (1 seed) | + frame votes (ablation) |
| v2_envformer_frame | events placed at the frame centre (no sub-frame offset) = frame-level onset baseline (SyncFusion / ReWaS-onset style) |
| v2_envformer_dense | no event branch (dense head only) |
| v2_rewas | ReWaS-style energy regressor: frozen Synchformer, 2 Transformer blocks, MLP, L2 |
| v2_v2rms (1 seed) | Video2RMS architecture and recipe (Video-Foley) on our features |
| v1_envformer_novote | same main model on the old frame times |
| vf_released (Job 4) | Video-Foley's released Video2RMS checkpoint run through Video-Foley's own preprocessing (their ffmpeg cut, RAFT flow, BN-Inception), scored by their evaluate.py and by our analysis on the same labels |

## 4. Decision rules (recording-level paired bootstrap, 2,000 resamples, one-sided p)

| Test | Pass if | Claim it decides |
|---|---|---|
| C1 sub-frame | on either pair (novote vs frame, or resync vs resyncframe): event F1@10 higher, raw or recording-calibrated (p < 0.05), **and** inside-frame error < frame-centre guess | "sub-frame" in title and abstract |
| C8 published system | final ImpactFormer better than vf_released on official E-L1 and active ±3 dB (p < 0.05), and on timing F1@25; also report vf_released under their own evaluate.py next to their paper's table (does their checkpoint reproduce their numbers?) | "outperforms Video-Foley" is stated against their own released model and pipeline, not a reimplementation |
| C7 re-sync | v2_resync > v2_novote on recording-calibrated F1@10 or F1@25 (p < 0.05), raw F1@25 not worse, E-L1 not worse (CI ≤ +0.001); supporting: model bias vs audit lag r > 0.3 | re-synced training is a method contribution; resync becomes the final model and the baselines (C3, C5) are re-checked against it |
| C2 timestamps | v2_novote > v1_novote on F1@10 and F1@25 (p < 0.05) | timestamp-exact pipeline is a method contribution, not just a bug fix |
| C3 events | v2_novote events > v2_dense curve on F1@25, F1@50, AP (p < 0.05) and E-L1 not worse (95 % CI of difference ≤ +0.001) | main contribution |
| C4 decay | event-head ρ > material-only ρ and > curve-fit ρ; within-material ρ ≥ 0.3 | "physically grounded" |
| C5 baselines | v2_novote better than v2_rewas and v2_v2rms on official E-L1 and active ±3 dB (p < 0.05) | loudness claim |
| C6 votes | report as ablation either way | – |

All thresholds/biases are fitted on validation recordings; test is touched once per run.
`tools/analyze_runs.py results/job2b` produces every number in this table.

## 4b. Verdicts from Job 2b + Job 4 (4 Nov 2026; `results/job2b/analysis/report.md`)

Main model = **v2_envformer_novote** (3 seeds). All p from the recording-level paired bootstrap.

| Test | Result | Verdict |
|---|---|---|
| C1 sub-frame | Event F1@10 0.343 vs frame-level 0.299 (+0.044, p<0.001); calibrated +0.105. But inside-frame MAE 8.2 ms vs centre guess 7.9 ms. Mechanism: of the +4.3 pt recall@10, +3.3 pt are hits in the *adjacent* frame (predicted onset just across a frame boundary), which a frame-quantised output can never reach within 10 ms | **Fails as pre-registered** (second condition). Report as "continuous-time events beat frame-quantised events at 10 ms, mainly at frame boundaries"; do not claim within-frame localisation. Use the C1-fails title |
| C2 timestamps | v2 vs v1: F1@10 +0.046, F1@25 +0.034, calibrated F1@10 +0.127, E-L1 and active acc also better (all p<0.001) | **Passes** |
| C3 events | events vs dense curve: F1@10 +0.038, F1@25 +0.058, F1@50 +0.061 (p<0.001); E-L1 +0.0002 [0, 0.0004] (within the ≤0.001 margin) | **Passes** (dense curve has no AP, so AP not compared) |
| C4 decay | event ρ 0.663 > curve fit 0.572 > material only 0.243; within material 0.479 | **Passes** |
| C5 baselines | vs Video2RMS arch on our features: E-L1 −0.0043, active ±3 dB +0.030, F1@25 +0.124. vs ReWaS: active ±3 dB +0.044 and active E-L1 0.0369 vs 0.0392, **but official E-L1 worse (0.035 vs 0.019)** | Passes vs Video2RMS. ReWaS: official metric gamed (below); fair rerun = Job 2c |
| C6 votes | full vs novote (1 seed): F1@10 +0.011 (p=0.009), F1@50 +0.012, active acc +0.006 | Small gain; 2 more seeds in Job 2c |
| C7 re-sync | resync worse: F1@10 −0.039, calibrated −0.025 (p<0.001). Bias-vs-audit r rises 0.37 → 0.58 | **Fails** → one-sentence negative result. Reading: the model trained on raw labels already predicts ~28 % of each recording's offset from video (slope 0.28, r 0.37), so part of the offset is visible (capture style), not a pure file offset |
| C8 published system | vs vf_released: E-L1 −0.009, active ±3 dB +0.082, F1@25 +0.247, decay ρ 0.66 vs 0.40 (p<0.001) | **Passes** |

**C1 follow-up (post-hoc, 4 Nov; label it post-hoc in the paper).** Same-frame hits, 3 seeds pooled,
recording-level bootstrap (2,000):
- Raw labels: the predicted position inside the frame follows the true position, phase r = 0.29
  [0.24, 0.33]; the frame-level model has r = 0.00. So the event head *does* carry within-frame
  timing; its inside-frame MAE is still 0.3 ms above the centre guess because of per-recording offsets.
- After removing each recording's offset (median error of *other* clips of that recording, no label of
  the scored clip): inside-frame MAE 7.24 ms vs centre guess 7.71 ms (−0.47 [−0.67, −0.25], p < 0.001)
  and vs the frame-level model 8.67 ms (−1.43 ms, p < 0.001); phase r 0.46.
- Same result against audio onsets instead of human labels (raw r 0.29; calibrated 7.38 vs 7.68 ms).
- Reading: within-frame skill exists, and the dataset's ~20 ms per-recording offsets hide it from raw metrics.
  Claim in paper: "continuous-time events carry within-frame timing that dataset label offsets mask";
  pre-registered raw test reported as failed. (Fixed in passing: hits before the first frame time no longer
  count as "same frame" in analyze_runs.)

**Video-Foley reproduction (Job 4).** Their released checkpoint through their pipeline and their
evaluate.py gives acc ±1/3/6 dB 16.4/35.7/50.0 % vs 16.5/36.1/50.6 % published; µ-law E-L1 (all steps)
0.083 vs 0.080 published. So the published Table I is reproduced, and its E-L1 is the µ-law, all-steps variant.
Their architecture on our features (v2_v2rms) already improves to 0.072 / 41.9 % active ±3 dB.

**Metric finding, now with a trained model.** The official rule drops steps only where prediction
*and* target are silent, so each model is scored on a different set of steps. The ReWaS-style regressor
never outputs exact silence: under the official rule it scores 83 % ±3 dB and E-L1 0.019 (best in the table),
but on active steps it is worse than ImpactFormer (40.5 vs 45.0 %). Its validation score under the official
rule is best at epoch 10 (near-silent output) and gets worse as the model learns, so checkpoint selection
by the official metric picks the degenerate model. Job 2c reruns it with selection on active steps
(`train.select_drop=target`).

**Job 2c verdicts (4 Nov).**
- **C6 votes: passes with 3 seeds.** full vs novote: F1@10 +0.015, F1@25 +0.013, F1@50 +0.014 (all p ≤ 0.001),
  active ±3 dB +0.0044 (p = 0.006), E-L1 −0.0002 (p = 0.07), AP 0.771 vs 0.745.
  **Final model becomes v2_envformer_full** (ImpactFormer with frame votes): E-L1 0.035, active ±1/3/6 dB
  23.1/45.4/61.4 %, event F1@10/25/50 0.358/0.647/0.793, median 12.4 ms, AP 0.771, decay ρ 0.659.
  vs vf_released: F1@25 +0.260, active ±3 dB +0.086, E-L1 −0.009; vs v2_v2rms: F1@25 +0.136, ±3 dB +0.035;
  vs frame-level events: F1@10 +0.059; vs dense curve: F1@25 +0.071 (all p < 0.001).
  Ablations (C1–C3, C7) stay on the no-vote base, so each removes one component from the same model.
  Job 5 uses novote_s0 curves (built before this result); state that, since it is the weaker model.
- **C5 vs ReWaS: not settled by Job 2c.** Choosing on active-step E-L1 picked a flat epoch-5 model in seeds 0
  and 2 (val active E-L1 0.0338 vs 0.0339 at epoch 35, but ±3 dB 0.34 vs 0.44; no onsets). Seed 1 picked
  epoch 30: official E-L1 0.026, active ±1/3/6 dB 23.7/43.9/58.8 %, curve F1@25 0.51, AP 0.66. So a properly
  selected regressor is close to us on loudness (wins linear E-L1, ±1 dB about level; loses ±3/±6 dB) and
  far behind on timing. **Job 2d** reruns it selected on active ±3 dB (`train.select=acc_3db`), 3 seeds.
  Paper framing: an L2 regressor predicts the conditional mean, which minimises linear-amplitude L1
  but blurs onsets; dB accuracy and onset F1 are the measures that separate the two.
- **Job 2d (5 Nov): C5 vs ReWaS settled, partly passes.** v2_rewasacc (selected on active ±3 dB; epochs 50/40/35,
  all 3 seeds consistent): official E-L1 0.028, active ±1/3/6 dB 23.5/44.2/59.5 %, active E-L1 0.0351,
  µ-law E-L1 0.067, curve F1@10/25/50 0.245/0.532/0.736, median 17.9 ms, decay (curve fit) ρ 0.54.
  Final model vs it: active ±3 dB +0.012 (p = 0.001), ±6 dB +1.9 pt, F1@10 +0.112, F1@25 +0.115,
  F1@50 +0.057, calibrated F1@10 +0.177 (all p < 0.001); decay ρ 0.66 vs 0.54.
  **It wins linear E-L1** (official 0.028 vs 0.035, active steps 0.0351 vs 0.0367, so not only the loophole);
  ±1 dB and µ-law E-L1 tie. Pre-registered C5 (better on official E-L1 *and* active ±3 dB) **fails vs ReWaS
  on E-L1**; passes vs Video2RMS. Report the trade-off openly: the L2 regressor gives the lowest
  linear-amplitude error; ImpactFormer gives better dB accuracy at ±3/±6 dB, much better timing and decay, and
  editable events. Report ReWaS under all three selection rules (official / active E-L1 / active ±3 dB)
  as part of the metric finding: its ranking depends on the selection rule, ours does not.
  To do (Job 6): ReWaS curves through the generator, so the trade-off is also measured on audio.

**K-shot calibration (main model, events).** Raw F1@10 / F1@25 0.343 / 0.634; K=1 0.331 / 0.618 (one hit is
too noisy), K=3 0.387 / 0.671, K=10 0.434 / 0.699, all other clips 0.454 / 0.709. Claim: three labelled
hits of a scene give +4.4 pt F1@10.

## 4c. Job 5: audio through Video-Foley's own generator (built 4 Nov)

`kaggle/vf_generate.py` + `05_vf_generate.ipynb`; inputs from `tools/make_job5_inputs.py`
(`kaggle/job5_items.npz`); scoring `tools/analyze_job5.py results/job5/gen`.
Video-Foley's RMS-ControlNet with their settings (DDIM 200, guidance 3.5, their text prompts and
conditioning path, checked equal to their code to 3e-8). Only change: the training-only loss module is not
built; all weights load strictly from their checkpoint (0 missing).

240 test clips (155 recordings) × {gt, ours, vf}, same prompt and seed per clip; 40 clips × 4 edits.

| Test | Pass if | Claim |
|---|---|---|
| C9 end-to-end | ours − vf on generated audio: F1@50 vs human labels higher and E-L1 (their evaluate_v2s) lower, p < 0.05 (recording bootstrap) | "with the same generator, our envelopes give better-synchronised audio" |
| C10 editing | REMOVE: hit present in < 30 % of edited clips vs > 70 % in base; SHIFT: onset at the new time in > 50 % vs chance in base; rest of the clip RMS corr > 0.9. DECAY: report the measured ratio either way | "events are usable controls" |

CPU rehearsal (20 steps, 1 clip): generated loudness follows the condition (r 0.95); remove and shift edits
worked; decay ×4 came out ×1.2 (quantised classes + ControlNet may blunt decay edits — report as measured).
**Job 5 results (5 Nov; `results/job5/gen/analysis/report.md`). C9 and C10 pass.** All 880 files valid
(10.24 s, 16 kHz, none silent or clipped). Their generator scales every output to peak 0.8
(ddpm.py, "Normalize the energy"), for all conditions alike; state it next to the E-L1 numbers.

| audio from | F1@25 | F1@50 | F1@100 (human labels) | E-L1 (evaluate_v2s) |
|---|---|---|---|---|
| ground-truth curve | 0.751 | 0.799 | 0.812 | 0.0087 |
| ours (novote_s0) | 0.518 | 0.690 | 0.751 | 0.0138 |
| Video-Foley curve | 0.346 | 0.517 | 0.621 | 0.0160 |

- C9: ours − vf F1@50 +0.173 [+0.143, +0.202], F1@25 +0.172, E-L1 −0.0022 [−0.0029, −0.0016], all p < 0.001
  (155 recordings); same against real-audio onsets (F1@50 +0.164). Ours closes 61 % of the F1@50 gap
  between Video-Foley and the ground-truth curve. Hit-count error: no difference (p = 0.37).
- C10 (40 clips): REMOVE hit present 2.5 % vs 97.5 % in base; SHIFT onset at the new time 95 % vs 15 % chance,
  0 % at the old time; rest-of-clip RMS corr 0.994; DECAY ×4 gives measured ×3.36 (95 % of clips longer).
  The CPU rehearsal's ×1.2 came from 20 sampling steps.
- Caveat: used the no-vote model (s0), so these are conservative for the final model.

Note: Video-Foley's prompt code keeps the label string "None" (it checks Python None), so their prompts
contain "a person None None"; we keep their behaviour, identical across conditions.

## 4d. Job 6: final model, ReWaS and MMAudio on the same clips, plus audio quality (built 5 Nov; rules fixed before any result)

Same 240 test clips (155 recordings) and seeds as Job 5.
- **6a** (`06a_vf_generate_more.ipynb`, `kaggle/job6_items.npz`, ~2.7 h on T4 x2): Video-Foley's generator driven by
  **full** (final ImpactFormer, s0) and **rewas** (v2_rewasacc_s0) curves; same prompts as Job 5.
- **6b** (`06b_mmaudio.ipynb`, `kaggle/job6_mmaudio.npz`, ~1–2 h on T4 x2): MMAudio large_44k_v2 from the video
  (demo settings: Euler 25 steps, CFG 4.5, 10 s), **mmaudio** = video + clean label prompt (material/action
  words without Video-Foley's "None" placeholders, so MMAudio gets at least the information their generator gets),
  **mmaudio_notext** = video only. Output resampled to 16 kHz and peak-normalised to 0.8 like Video-Foley's
  generator (raw peaks in peaks_*.csv). Locally tested with random weights (10 s: 80 CLIP / 250 sync frames,
  latent 431, sync seq 240).
- **Scoring:** `python tools/analyze_job5.py results/job5/gen --more results/job6/gen --out results/job6/analysis`
  (timing, E-L1; main = full) and `python tools/audio_quality.py results/job5/gen results/job6/gen`
  (FAD = PANNs Wavegram-Logmel as fadtk panns-wavegram-logmel, the FAD of Video-Foley's paper;
  CLAP-A / CLAP-T as their evaluate_v2s, with their random 10 % unconditional-embedding swap turned off).
  PANNs port checked: checkpoint loads strictly, tags real clips Hammer / Slap / Tap / Chop / Wood.
  Fast exact Fréchet distance (SVD of the 240 x 240 cross matrix) equals scipy's sqrtm form to 1e-7.

| Test | Pass if | Claim |
|---|---|---|
| C11 vs MMAudio | full − mmaudio and full − mmaudio_notext: F1@25 and F1@50 (human labels) higher, p < 0.05 | "explicit events give better-timed Foley than a state-of-the-art video-to-audio model" |
| C12 vs ReWaS on audio | full − rewas: F1@50 higher, p < 0.05; E-L1 reported either way | the regressor's lower curve E-L1 does not give better-timed audio |
| C13 quality kept | full vs vf: upper 95 % CI of FAD(full) − FAD(vf) < 0.1 × FAD(vf), and lower 95 % CI of CLAP-A difference > −0.01 | "better timing at no cost in audio quality" (same generator) |
| (Job 5 data, 5 Nov) | ours (novote) vs vf: FAD 68.7 vs 69.7, diff −0.98 [−3.15, +1.88]; CLAP-A 0.586 vs 0.585, diff +0.001 [−0.005, +0.008]; CLAP-T 0.207 vs 0.206; gt curve FAD 69.2 | C13 already holds for the no-vote model (bounds +1.88 < 6.97 and −0.005 > −0.01); formal test on full in Job 6. FAD ≈ 69 is on the scale of Video-Foley's published FAD-P (66.8, FAD-∞ on their set), a sanity check. FAD barely moves even with the ground-truth curve, so FAD does not measure timing; our onset F1 is needed. Per-condition bootstrap CIs of FAD are biased upward (repeated clips); use the paired difference |
| **Job 6 verdicts (5 Nov)** | see table below | **C11, C12, C13 pass** |
| report only | FAD / CLAP of MMAudio vs full | MMAudio is expected to sound better (stronger generator); stated openly — our claim is timing and control, not fidelity |

**Job 6 results (5 Nov; `results/job6/analysis/report.md`, `results/quality/report.md`).** All 960 files valid
(MMAudio raw peaks median 0.85, so peak-0.8 scaling barely changes its level). 240 clips, 155 recordings.

| audio from | F1@25 | F1@50 | F1@100 | E-L1 | hit-count err | FAD ↓ | CLAP-A ↑ | CLAP-T ↑ |
|---|---|---|---|---|---|---|---|---|
| ground-truth curve | 0.751 | 0.799 | 0.812 | 0.0087 | 4.78 | 69.2 | 0.590 | 0.202 |
| **full (final ImpactFormer)** | **0.533** | **0.705** | **0.763** | **0.0135** | 4.65 | 68.9 | 0.587 | 0.205 |
| ours (no votes, Job 5) | 0.518 | 0.690 | 0.751 | 0.0138 | 4.83 | 68.7 | 0.586 | 0.207 |
| ReWaS-style curve | 0.472 | 0.644 | 0.725 | 0.0145 | 6.27 | 68.6 | 0.585 | 0.204 |
| Video-Foley curve | 0.346 | 0.517 | 0.621 | 0.0160 | 4.97 | 69.7 | 0.585 | 0.206 |
| MMAudio (video + label prompt) | 0.138 | 0.269 | 0.502 | 0.0255 | 5.49 | **48.9** | **0.645** | **0.255** |
| MMAudio (video only) | 0.137 | 0.264 | 0.460 | 0.0449 | 12.06 | 84.8 | 0.533 | 0.204 |

- **C11 passes.** full − mmaudio: F1@25 +0.395 [+0.353, +0.436], F1@50 +0.436 [+0.391, +0.478]; full − mmaudio_notext:
  +0.396 / +0.441 (all p < 0.001); E-L1 also lower (−0.012 / −0.031). Checks: our video cut matches the original
  at frame offset 0 (4 clips); MMAudio onsets are late (median +60 ms vs labels, +47 ms without text) and widely
  spread, so even with its best constant shift (post-hoc, +80 ms) F1@50 is only 0.382 vs 0.705 for ours unshifted
  (ours' best shift +10 ms -> 0.717). Consistent with FoleyBench (MMAudio DeSync ~0.4 s).
- **C12 passes.** full − rewas: F1@50 +0.061 [+0.045, +0.078], F1@25 +0.061, hit-count error −1.6 (p < 0.001).
  Through the generator the regressor's E-L1 edge disappears: audio E-L1 full 0.0135 vs rewas 0.0145 (p < 0.001).
- **C13 passes.** full − vf: FAD −0.77 [−3.32, +2.30] (bound +2.30 < 6.97), CLAP-A +0.002 [−0.005, +0.009]
  (bound −0.005 > −0.01). Same generator → same quality, much better timing (F1@50 +0.188 [+0.156, +0.220]).
- full − ours (votes, on audio): F1@50 +0.015 (p = 0.02), E-L1 −0.0003 — the C6 gain carries through to audio.
- **Reported openly:** MMAudio with its prompt sounds better (FAD 48.9 vs 68.9, CLAP-A +0.06, p < 0.001) — a
  stronger 44 kHz generator that also received the label words; without the prompt it is worse than ours (FAD 84.8).
  Story: state-of-the-art V2A sounds good but places hits ~60 ms late and smeared; explicit events fix timing,
  and putting ImpactFormer events into a strong generator (Stage 2) is the natural next step.

## 4e. Listening test (built 5 Nov; rule fixed before any data)

Page: a private link sent to participants ("Drumstick Sync Test", no sign-in needed to take it;
listeners send back a result code). Media: `python tools/make_listening_test.py` (key in `results/listening/key.json`,
never shown to the page). Scoring: `python tools/analyze_listening.py results/listening/codes.txt`.

- 2AFC, same silent video with two soundtracks, ~12 min. 26 pairs, order and sides random per listener:
  12 clips full vs vf (same generator), 12 clips full vs mmaudio (with its label prompt), 2 attention checks
  (real audio vs the same audio 300 ms late, placed at pairs 8–10 and 18–20). Clips drawn at random
  (seed 2026) from the 240 test clips with >= 3 labelled hits, no clip twice.
- Both soundtracks of a pair have the same integrated loudness (−26 LUFS, or lower so that neither peak passes
  −1 dBFS; linear gain only; measured after AAC encoding within 0.1 LU).
- Each pair: (1) "In which video do the sounds happen at the right moments?" (2) "Which sounds more like a real
  recording?" Answers unlock only after both videos played to the end.
- Exclusion: a listener who picks the late copy on the timing question in either attention check.

| Test | Pass if | Claim |
|---|---|---|
| C14 listeners prefer our timing | with >= 15 analysed listeners: share choosing ours on the timing question > 0.5 vs vf, one-sided p < 0.05 (t-test of per-listener shares), two-way bootstrap CI reported | "with the same audio generator, listeners judge Foley driven by our envelopes better synchronised than Video-Foley's" |
| report only | timing vs mmaudio; realism vs vf and vs mmaudio | all reported in full with CIs and p; no win claimed vs MMAudio. Expected: MMAudio preferred on realism (stronger generator) |

Rule change, 5 Nov 2026, after the author pilot below and before any participant data: the pass rule first required
a timing win vs vf **and** vs mmaudio. It now tests vf only, because that pair shares the generator and so isolates
the conditioning signal, while the timing answer vs MMAudio looks confounded with overall sound quality. The
MMAudio comparison stays in the test and in the paper, reported in full.

Analysis checked on simulated listeners (true 0.8 / 0.9 recovered as 0.79 / 0.88) and on a code produced by the
page itself (checksum matches).

Author pilot (5 Nov 2026, one run by the author, kept out of the analysis in results/listening/pilot_author.txt):
both attention checks passed; timing share for ours 10/12 vs vf, 3/12 vs mmaudio; realism 11/12 vs vf, 4/12 vs
mmaudio. The timing and realism answers agreed on 22 of 24 pairs, so the timing question may partly measure overall
preference. MMAudio's onsets are a median of +60 ms late, which is inside the range where late sound often goes
unnoticed, so the C14 vs-MMAudio half is at risk. This is one listener who knows the project, so it changes nothing yet.

Before sharing: confirm with the guide whether the institute needs ethics approval
for an anonymous listening test; the page has a consent tick box.

## 5. Still to do for a complete paper

1. Job 1b (features with true times, ~2–3 h) → Job 2b (23 runs, ~7.5 h on T4 ×2) → local analysis.
   If C7 fails, re-synced training is reported in one sentence as a negative result (the offset is
   then more likely capture style that video partly sees), and the audit + K-shot calibration still stand.
2. Figures: hit-locked motion profile + lag histogram (done: results/audit), timing error breakdown,
   decay per material, an event-editing example (change decay → rendered envelope).
3. Optional, if time: score the released Video2RMS checkpoint (needs RAFT + BN-Inception features);
   Stage-2 audio demo through Video-Foley's RMS-ControlNet; Action Dubber timing comparison on Greatest Hits.
4. Related work to cite: Video-Foley, ReWaS, SyncFusion, Action Dubber (TA²Net), T-DEED, E2E-Spot,
   CondFoleyGen, MMAudio/Synchformer, TARO, EchoFoley, FolAI.

Timeline: Job 1b + 2b by 6–7 Nov, analysis 8 Nov, figures 9–12 Nov, results frozen 14 Nov, draft 15–19 Nov.
