<p align="center">
  <a href="https://profesor47.github.io/ImpactFormer/"><img src="assets/banner.png" width="100%" alt="Seeing Sound Events: ImpactFormer predicts every hit in a silent video"></a>
</p>

<h1 align="center">ImpactFormer</h1>

<p align="center">
  <b>Explicit, editable sound-event prediction for well-timed video-to-Foley generation</b>
</p>

<p align="center">
  <a href="https://profesor47.github.io/ImpactFormer/"><img alt="Project page" src="https://img.shields.io/badge/project-page-2a78d6"></a>
  <a href="https://profesor47.github.io/ImpactFormer/#demo"><img alt="Listening demo" src="https://img.shields.io/badge/demo-listen-1baf7a"></a>
  <a href="https://github.com/Profesor47/ImpactFormer/releases/tag/v1.0"><img alt="Model v1.0" src="https://img.shields.io/badge/model-v1.0-6250d6"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-eda100"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c">
</p>

<p align="center">
  <a href="https://profesor47.github.io/ImpactFormer/">Project page</a> ·
  <a href="https://profesor47.github.io/ImpactFormer/#demo">Listen</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-experiments">Reproduce</a> ·
  <a href="reports/">Reports</a>
</p>

---

ImpactFormer reads a silent video and writes down every impact it expects to hear: **when it happens, how loud it peaks and how long it rings**. A differentiable renderer turns that event list into the loudness envelope that drives an envelope-conditioned audio generator (Video-Foley's RMS2Sound), which is used unchanged. It is Stage 1 of FoleyScore, a two-stage video-to-Foley system.

Envelope predictors such as Video-Foley's Video2RMS regress one loudness value per video frame: they have no notion of an individual hit, onsets are blurred, and a single sound cannot be edited. ImpactFormer predicts the hits themselves.

> **Name.** The model was developed under the working name *EnvFormer*. Run IDs, config files and `foleyscore/models/envformer.py` keep that name, and `EnvFormer` remains an alias of the `ImpactFormer` class.

## Highlights

| | |
|---|---|
| **Explicit events** | every hit has a continuous onset time, a peak level and an exponential decay |
| **Finer than a frame** | neighbouring frames vote on each onset time (mean shift with learned uncertainty) |
| **No labels needed** | event targets are measured from the training audio; human labels are used only to test |
| **True frame times** | 29.97 fps video is kept on its real timestamps instead of being resampled to 30 fps (an error of up to 30 ms) |
| **Editable** | delete, move or lengthen one hit, re-render, and the generated audio follows |
| **Small** | 13.5 M trained parameters, six times fewer than Video2RMS (80.2 M) |

## How it works

<p align="center"><img src="assets/architecture.png" width="100%" alt="ImpactFormer architecture"></p>

1. **Three frozen views of the video.** Synchformer (which motions make a sound, 124 × 768), DINOv2-S/14 (what is being struck, 300 × 400) and frame difference (exactly when the picture changes, 300 × 64).
2. **Fusion at the true frame times.** Each stream is projected to 384 dimensions, interpolated to the real time of each of the 300 frames, tagged and summed, then processed by two Conv1d blocks and six Transformer blocks with rotary positions.
3. **Event head.** For every frame: hit probability, position inside the frame, peak and decay, plus a vote on the exact hit time and its uncertainty.
4. **Differentiable renderer** (no weights). Each hit rises in 4 ms and decays exponentially; energies add; the curve is smoothed exactly like the target. Training through it teaches the model times, peaks and decays from the real loudness curve.
5. **Dense head.** Predicts Video-Foley's 64 µ-law loudness classes at 125 Hz, with the rendered curve as a (stop-gradient) hint, so the output drives Video-Foley's generator directly.

The full model is one file: [`foleyscore/models/envformer.py`](foleyscore/models/envformer.py).

## Results

On the Greatest Hits test set (732 clips, three seeds). Accuracy is measured on steps with sound; onset F1 against human hit labels.

| Model | E-L1 ↓ | Acc ±1 dB | ±3 dB | ±6 dB | F1@10 ms | F1@25 ms | F1@50 ms | Params |
|---|---|---|---|---|---|---|---|---|
| Video-Foley (released) | .044 | 18.2 | 36.8 | 51.0 | .174 | .388 | .580 | 80.2 M |
| Video2RMS arch., our features | .040 | 21.2 | 41.9 | 57.2 | .241 | .511 | .713 | 82.7 M |
| ReWaS-style | **.028** | **23.5** | 44.2 | 59.5 | .245 | .532 | .736 | 4.0 M |
| **ImpactFormer** | .035 | 23.1 | **45.4** | **61.4** | **.358** | **.647** | **.793** | 13.5 M |

**Generated audio** (240 test clips). The first four rows use Video-Foley's released RMS2Sound with the same prompt and seed, so only the envelope differs.

| Envelope / system | F1@25 ms | F1@50 ms | E-L1 ↓ | FAD ↓ | CLAP-A ↑ |
|---|---|---|---|---|---|
| ground truth (upper limit) | .751 | .799 | .0087 | 69.2 | .590 |
| **ImpactFormer** | **.533** | **.705** | **.0135** | 68.9 | .587 |
| ReWaS-style | .472 | .644 | .0145 | 68.6 | .585 |
| Video-Foley | .346 | .517 | .0160 | 69.7 | .585 |
| MMAudio (video + text) | .138 | .269 | .0255 | **48.9** | **.645** |

- Better envelopes give better-timed audio at the same quality, closing two thirds of the gap to the ground-truth envelope.
- The predicted decay follows the material (Spearman 0.66 with the decay measured in the audio).
- Removing, shifting or lengthening a single event changes the generated audio as intended.
- MMAudio sounds more realistic but places hits about 60 ms late.

<table>
<tr>
<td width="50%"><img src="assets/tolerance.png" alt="Onset F1 against tolerance"><br><sub>Onset F1 as the matching tolerance grows.</sub></td>
<td width="50%"><img src="assets/example.png" alt="Median test clip"><br><sub>A test clip at the median of our per-clip F1.</sub></td>
</tr>
<tr>
<td width="50%"><img src="assets/edit.png" alt="Editing one event"><br><sub>Editing one predicted event, then generating again.</sub></td>
<td width="50%"><img src="assets/decay.png" alt="Decay per material"><br><sub>Decay per material: predicted from video vs measured in audio.</sub></td>
</tr>
</table>

Per-seed numbers, ablations and bootstrap tests are in [`reports/`](reports/).

## Listen

<p align="center">
  <a href="https://profesor47.github.io/ImpactFormer/#demo"><img src="assets/demo.png" width="85%" alt="Listening demo: five test clips, five soundtracks"></a>
</p>
<p align="center"><sub>Five test clips, five soundtracks (real, ImpactFormer, Video-Foley, ReWaS-style, MMAudio), switchable while the video plays. <a href="https://profesor47.github.io/ImpactFormer/#demo">Open the demo</a>.</sub></p>

## Quick start

```bash
git clone https://github.com/Profesor47/ImpactFormer.git
cd ImpactFormer
pip install -r requirements.txt
python -m pytest tests -q
```

Load the trained model ([release v1.0](https://github.com/Profesor47/ImpactFormer/releases/tag/v1.0), saved as `models/envformer_final/best.pt`):

```python
import torch
from foleyscore.engine import build_model

ck = torch.load("models/envformer_final/best.pt", map_location="cpu", weights_only=True)
model = build_model(ck["cfg"])
model.load_state_dict(ck["model"])
model.eval()   # 13,534,086 parameters
```

Run it on a Greatest Hits clip (needs the [Synchformer weights](https://github.com/hkchengrex/MMAudio/releases/download/v0.1/synchformer_state_dict.pth) in `.cache/mmaudio/ext_weights/`):

```python
import sys; sys.path.insert(0, "tools")
import torch, guide_demo as G

model, cfg, epoch, kind = G.load_model("final")
feats, frames = G.live_features("2015-02-16-17-27-53_2", kind)   # "<recording>_<k>" = seconds [10k, 10k+10)
with torch.no_grad():
    out = model(feats)
events = model.events(out, thresh=0.5)[0]   # [(time_s, prob, peak_rms, decay_s), ...]
envelope = out["logits"].argmax(1)[0]       # 1,250 loudness classes at 125 Hz
```

## Data and external code

- **Greatest Hits** (Owens et al., CVPR 2016): download from the [project page](https://andrewowens.com/vis/) into `Dataset/`. The code reads `<recording>_denoised.mp4` and the hit labels in `<recording>_times.txt`, with Video-Foley's split (2,944 ten-second clips, 732 for testing).
- Two projects are used but not copied here:

```bash
git clone https://github.com/jnwnlee/video-foley.git external/video-foley   # split lists, reference evaluation, RMS2Sound
git clone https://github.com/hkchengrex/MMAudio.git external/MMAudio        # Synchformer extractor
```

## Reproducing the experiments

The GPU jobs ran on Kaggle (NVIDIA T4). Each is a notebook in [`kaggle/`](kaggle/):

| Job | Notebook | What it does |
|---|---|---|
| 1b | `01_gh_features` | cut the clips; audio targets; three feature streams at true frame times |
| 2b–2d | `02_train_stage1` | train ImpactFormer, ablations and baselines with three seeds |
| 3 | `03_diagnostics` | frame-time offsets, scoring variants, timing breakdown |
| 4 | `04_vf_reference` | Video-Foley's released model through its own pipeline |
| 5, 6a | `05_vf_generate`, `06a_vf_generate_more` | audio from Video-Foley's generator with each envelope; editing |
| 6b | `06b_mmaudio` | MMAudio on the same clips |

Then `tools/analyze_runs.py`, `tools/analyze_job5.py` and `tools/audio_quality.py` recompute every table from the saved predictions. Inputs, settings and outputs of every step: [`docs/WORKFLOW.md`](docs/WORKFLOW.md). To train directly on extracted features:

```bash
python -m foleyscore.train_stage1 --config configs/stage1_envformer.yaml --data_root <features>/clips --out runs/envformer
```

## Evaluation

- **Loudness:** Video-Foley's exact targets and metrics (RMS at 125 Hz, 64 µ-law classes, E-L1, accuracy within ±1/3/6 dB). Accuracy is also reported on **active steps** (where the target is not silent): about 75% of steps are silent, and under the official rule a model that predicts near-silence everywhere scores 83% at ±3 dB.
- **Timing:** predicted onsets matched one-to-one to human hit labels (Hungarian matching) within ±10, 25 and 50 ms.
- **Statistics:** paired bootstrap over test recordings; the pass rule of every claim was fixed before its experiment ([`docs/PAPER_EVIDENCE_PLAN.md`](docs/PAPER_EVIDENCE_PLAN.md)).

## Repository layout

```
ImpactFormer/
├── foleyscore/          model, feature extractors, targets, losses, metrics, training
│   └── models/envformer.py   ImpactFormer, frame voting, differentiable renderer
├── configs/             training settings (envformer_final.yaml = released model)
├── kaggle/              GPU jobs as notebooks, with their scripts and inputs
├── tools/               analysis, statistics, figures, demos, project page
├── tests/               unit tests on synthetic data
├── reports/             analysis reports behind every number
├── docs/                workflow guide and pre-registered evaluation plan
└── assets/              images for this page
```

## Citation

A paper describing this work is under review; citation details will be added afterwards.

## Licence and acknowledgements

The code is released under the [MIT licence](LICENSE). Third-party code, weights and data keep their own terms ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); Greatest Hits is not redistributed here.

This work builds on [Video-Foley](https://github.com/jnwnlee/video-foley) (code, checkpoints and evaluation protocol), [MMAudio](https://github.com/hkchengrex/MMAudio) (Synchformer extractor and a comparison system), [Greatest Hits](https://andrewowens.com/vis/), DINOv2, Synchformer and PANNs.
