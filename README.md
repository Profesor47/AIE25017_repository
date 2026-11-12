# EnvFormer: seeing sound events in silent video

EnvFormer reads a silent video and predicts **when each sound happens, how loud it peaks and how quickly it fades**. It is Stage 1 of FoleyScore, a two-stage video-to-Foley system. Its loudness envelope drives an existing envelope-conditioned audio generator, Video-Foley's RMS2Sound, without changing it.

[Project website](https://profesor47.github.io/EnvFormer/) · [Pretrained model](https://github.com/Profesor47/EnvFormer/releases/tag/v1.0) · [Results reports](reports/) · [Full workflow](docs/WORKFLOW.md) · [Project handbook (PDF)](docs/FoleyScore_Project_Handbook.pdf)

<p align="center"><img src="assets/architecture.png" width="100%" alt="EnvFormer architecture: three frozen video feature streams, a Transformer trunk at the true frame times, an event head, a differentiable renderer and a dense 64-class head"></p>

Envelope predictors such as Video-Foley's Video2RMS regress one loudness value per video frame. They have no idea of an individual hit, so onsets are blurred and single sounds cannot be edited.

EnvFormer predicts an explicit **event list** instead. Each event has:
- an onset time, finer than one video frame;
- a peak level;
- an exponential decay.

A differentiable renderer draws the envelope from these events. A dense head then turns it into Video-Foley's 64-class µ-law format, so the generator works unchanged.

## Highlights

- **Sub-frame event timing.** Every video frame predicts whether a hit is close, plus that hit's exact time, peak and decay. Three neighbouring frames then vote on each onset (K = 3, mean-shift, β-NLL).
- **No human labels for training.** Event targets come from onset detection on the training audio. The human hit labels are used only for evaluation.
- **True frame times.** Greatest Hits runs at 29.97 fps, and resampling it to 30 fps moves frames by up to 30 ms. Every feature stream is aligned to the real frame timestamps instead.
- **Editable.** You can delete, move or lengthen one event and re-render the envelope. The generated audio follows the edit.
- **Small.** 13.5 M trained parameters, one sixth of Video-Foley's released Video2RMS (80.2 M). The video encoders stay frozen.

## Results on the Greatest Hits test set

**Envelope prediction.** Results on 732 clips, averaged over 3 seeds. Accuracy is measured on active steps. Onset F1 is measured against the human hit labels.

| Model | E-L1 ↓ | Acc ±1 dB | ±3 dB | ±6 dB | F1@10 ms | F1@25 ms | F1@50 ms | Params |
|---|---|---|---|---|---|---|---|---|
| Video-Foley (released) | .044 | 18.2 | 36.8 | 51.0 | .174 | .388 | .580 | 80.2 M |
| Video2RMS arch., our features | .040 | 21.2 | 41.9 | 57.2 | .241 | .511 | .713 | 82.7 M |
| ReWaS-style | **.028** | **23.5** | 44.2 | 59.5 | .245 | .532 | .736 | 4.0 M |
| **EnvFormer (ours)** | .035 | 23.1 | **45.4** | **61.4** | **.358** | **.647** | **.793** | 13.5 M |

**Generated audio.** Results on 240 test clips. The first four rows use Video-Foley's released RMS2Sound with the same prompt and seed, so only the envelope differs.

| Envelope / system | F1@25 ms | F1@50 ms | E-L1 ↓ | FAD ↓ | CLAP-A ↑ |
|---|---|---|---|---|---|
| ground truth (oracle) | .751 | .799 | .0087 | 69.2 | .590 |
| **EnvFormer (ours)** | **.533** | **.705** | **.0135** | 68.9 | .587 |
| ReWaS-style | .472 | .644 | .0145 | 68.6 | .585 |
| Video-Foley | .346 | .517 | .0160 | 69.7 | .585 |
| MMAudio (video + text) | .138 | .269 | .0255 | **48.9** | **.645** |
| MMAudio (video only) | .137 | .264 | .0449 | 84.8 | .533 |

- Better envelopes give better-timed audio, with no loss in audio quality.
- The predicted decay follows the material. For matched hits it correlates with the decay measured in the audio at Spearman 0.66, and it orders the materials from ringing metal to damped rock and grass.
- MMAudio, an end-to-end model, sounds more realistic, but it places hits about 60 ms late.

<table>
<tr>
<td width="50%"><img src="assets/tolerance.png" alt="Onset F1 as the matching tolerance grows"><br><sub>Onset F1 as the matching tolerance grows.</sub></td>
<td width="50%"><img src="assets/example.png" alt="Predicted and real loudness of a median test clip"><br><sub>A test clip at the median of our per-clip F1@25 ms.</sub></td>
</tr>
<tr>
<td width="50%"><img src="assets/edit.png" alt="Editing one predicted event"><br><sub>Editing one predicted event, then re-rendering the condition.</sub></td>
<td width="50%"><img src="assets/decay.png" alt="Predicted versus measured decay per material"><br><sub>Decay per material: predicted from video versus measured in audio.</sub></td>
</tr>
</table>

The [reports](reports/) give per-seed numbers, the ablations and the bootstrap tests.

## Repository layout

| Path | Contents |
|---|---|
| [`foleyscore/`](foleyscore/) | Python package: targets, metrics, feature extractors, models, losses, training |
| [`foleyscore/models/envformer.py`](foleyscore/models/envformer.py) | EnvFormer, the voting event head and the differentiable envelope renderer |
| [`configs/`](configs/) | Training configs; `envformer_final.yaml` is the released model |
| [`kaggle/`](kaggle/) | Kaggle jobs: features, training, Video-Foley reference, audio generation, MMAudio, diagnostics |
| [`tools/`](tools/) | Analysis, statistics, figures, demos and document builders |
| [`tests/`](tests/) | Unit tests on synthetic data |
| [`docs/`](docs/) | Design notes, the pre-registered evaluation plan, the workflow guide, the project handbook |
| [`reports/`](reports/) | Analysis reports from the final runs |

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/Profesor47/EnvFormer.git
cd EnvFormer
pip install -r requirements.txt
python -m pytest tests -q
```

Two projects are used but not copied into this repository:

```bash
git clone https://github.com/jnwnlee/video-foley.git external/video-foley
git clone https://github.com/hkchengrex/MMAudio.git external/MMAudio
```

- **Video-Foley** provides the train/test split lists, the reference evaluation and the RMS2Sound generator.
- **MMAudio** provides the Synchformer feature extractor.

**Data.** Download [Greatest Hits](https://andrewowens.com/vis/) (Owens et al., CVPR 2016) and put it under `Dataset/`. The code reads `<recording>_denoised.mp4` and the hit labels in `<recording>_times.txt`. The clips follow Video-Foley's split: 2,944 ten-second clips, of which 732 are for testing.

## Using the pretrained model

1. Download `best.pt` from the [v1.0 release](https://github.com/Profesor47/EnvFormer/releases/tag/v1.0) and put it at `models/envformer_final/best.pt`.
2. The checkpoint stores its own config. Load it like this:

   ```python
   import torch
   from foleyscore.engine import build_model

   ck = torch.load("models/envformer_final/best.pt", map_location="cpu", weights_only=True)
   model = build_model(ck["cfg"])
   model.load_state_dict(ck["model"])
   model.eval()   # 13,534,086 parameters
   ```

3. To run it on a Greatest Hits clip on the CPU, you also need the Synchformer weights. Put them at `.cache/mmaudio/ext_weights/synchformer_state_dict.pth`. They come from [MMAudio's release](https://github.com/hkchengrex/MMAudio/releases/download/v0.1/synchformer_state_dict.pth) (MD5 `5b2f5594b0730f70e41e549b7c94390c`). Then run:

   ```python
   import sys; sys.path.insert(0, "tools")
   import torch, guide_demo as G

   model, cfg, epoch, kind = G.load_model("final")
   feats, frames = G.live_features("2015-02-16-17-27-53_2", kind)   # "<recording>_<k>" = seconds [10k, 10k+10)
   with torch.no_grad():
       out = model(feats)
   events = model.events(out, thresh=0.5)[0]   # [(time_s, prob, peak_rms, decay_s), ...]
   envelope = out["logits"].argmax(1)[0]       # 1250 µ-law classes at 125 Hz (Video-Foley's format)
   ```

   - The event threshold (0.5) was chosen on validation clips.
   - So was a timing bias of −2.8 ms: add 2.8 ms to the event times to match the paper's scoring.

## Reproducing the experiments

The heavy jobs ran on Kaggle (2 × T4). Each is a notebook in `kaggle/`, and `tools/make_notebooks.py` regenerates them:

1. `tools/make_kaggle_bundle.py` packs the code as a Kaggle dataset.
2. **Job 1b** (`01_gh_features`) cuts the clips. It computes the audio targets and the frozen video features at the true frame times.
3. **Job 2b** (`02_train_stage1`) trains every model group with 3 seeds. Then `tools/analyze_runs.py` produces the tables and bootstrap tests.
4. **Job 4** (`04_vf_reference`) scores Video-Foley's released model with its own preprocessing and evaluation code.
5. **Jobs 5 and 6** (`05_vf_generate`, `06a_vf_generate_more`, `06b_mmaudio`) generate audio. Then `tools/analyze_job5.py` and `tools/audio_quality.py` score timing, FAD and CLAP.

[docs/WORKFLOW.md](docs/WORKFLOW.md) gives the inputs, settings and outputs of every job. To train directly on extracted features:

```bash
python -m foleyscore.train_stage1 --config configs/stage1_envformer.yaml --data_root <features>/clips --out runs/envformer
```

## Evaluation protocol

- **Targets and loudness metrics** follow Video-Foley exactly: RMS at 125 Hz (1,250 steps per clip), 64 µ-law classes, E-L1 and accuracy within ±1/3/6 dB. Accuracy is reported on **active steps**, where the target is not silent. About 75% of target steps are silent. Under the official rule, a model that predicts the quietest non-silent class everywhere would score about 80% at ±1 dB.
- **Onset F1** matches predicted onsets to the human hit labels one-to-one, using the Hungarian algorithm, within ±10, 25 and 50 ms.
- **Significance** comes from a paired bootstrap over recordings.
- **Pass rules** for the claims were written down in advance, and any later change is dated. They are in [docs/PAPER_EVIDENCE_PLAN.md](docs/PAPER_EVIDENCE_PLAN.md).

## Licence

The code in this repository is released under the [MIT licence](LICENSE). Third-party code, weights and data keep their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Greatest Hits is not redistributed here.

## Acknowledgements

This work builds on:
- **Video-Foley** (Lee et al.): code, released checkpoints and the evaluation protocol.
- **MMAudio** (Cheng et al.): the Synchformer extractor, and a comparison system.
- **Greatest Hits** (Owens et al.): the dataset.
- **DINOv2** (Oquab et al.), **Synchformer** (Iashin et al.) and **PANNs** (Kong et al.).

A paper describing this work is under review; citation details will follow. This repository accompanies an M.Tech (Artificial Intelligence) dissertation, Phase I, 2026.
