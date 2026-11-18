# Workflow: every job, analysis and output

This guide covers the whole project, from cutting the clips to building the figures and demos. It names some folders that are not in the repository, because they hold data, downloads or generated outputs. Create them locally:

| Local folder | What it holds | How to get it |
|---|---|---|
| `Dataset/` | Greatest Hits videos and hit labels | the dataset's project page (Owens et al., CVPR 2016) |
| `external/video-foley/` | official Video-Foley code; its train/test split lists are used | `git clone https://github.com/jnwnlee/video-foley.git external/video-foley` |
| `external/MMAudio/` | MMAudio code; its Synchformer extractor is used | `git clone https://github.com/hkchengrex/MMAudio.git external/MMAudio` |
| `video-foley-assets/` | Video-Foley's released checkpoints and sample videos | links in Video-Foley's README |
| `.cache/` | Synchformer and evaluation weights | downloaded on first use (see below) |
| `models/envformer_final/` | the trained ImpactFormer (`best.pt`) | this repository's v1.0 release |
| `results/` | Kaggle outputs and analyses | the jobs below; the final reports are copied into `reports/` |
| `dist/` | code and data bundles for Kaggle | `tools/make_kaggle_bundle.py`, `tools/make_gh_slim.py` |
| `notebooks/`, `website/` | demo page, demo notebook, comparison demo, project website | the build tools below |
| `paper/` | figures written by `tools/make_paper_figs.py` | created by the tool |

## Running on Kaggle

1. **Code bundle.** `python tools/make_kaggle_bundle.py` writes `dist/foleyscore-code.zip`. Upload it as a Kaggle dataset named **foleyscore-code**.
2. **Data.** Any Kaggle upload of Greatest Hits that contains `<rec>_denoised.mp4` and `<rec>_times.txt` works:
   - the full 256-px or full-resolution folder;
   - or `python tools/make_gh_slim.py`, which writes `dist/gh-slim.zip` (1.64 GB) with only the files needed.

   Dataset names don't matter: the notebooks find files by their content. Full-resolution video is scaled to 256 px high.
3. **Job 1b: features** (`01_gh_features`).
   - Settings: GPU T4, Internet ON. Inputs: foleyscore-code + Greatest Hits.
   - It cuts Video-Foley's 2,944 clips and saves the targets and features with true frame times (data version 2). Every real 29.97 fps frame is used once: its time is stored in `vid_t`, and the Synchformer token times in `sync_t`.
   - Save the output as dataset **gh-feats-v2**.
   - `--timing fps30` reproduces the old Job 1 pipeline (data version 1).
4. **Job 2b: training** (`02_train_stage1`).
   - Settings: GPU T4 ×2. Inputs: foleyscore-code + gh-feats-v2 + the old gh-feats.
   - It trains every model group with 3 seeds, two runs at a time, and saves the results and every prediction.
   - Download `results_small.zip` into `results/job2b`, then run `python tools/analyze_runs.py results/job2b`.
5. **Job 4: Video-Foley reference** (`04_vf_reference`).
   - Settings: GPU T4 ×2, Internet ON. Inputs: foleyscore-code + Greatest Hits + video-foley-assets + gh-feats-v2.
   - It runs Video-Foley's released checkpoint through Video-Foley's own preprocessing, scores it with their `evaluate.py`, and saves `runs/vf_released` for our analysis.
   - Unzip `results_vf.zip` into `results/job2b`.
6. **Job 5: generation** (`05_vf_generate`).
   - Settings: GPU T4 ×2, Internet ON. Inputs: foleyscore-code + video-foley-assets with `ControlNetstep300000.pth`.
   - It generates audio on 240 test clips with Video-Foley's RMS-ControlNet, from the ground-truth, our and Video-Foley's loudness curves, plus event edits on 40 clips.
   - `python tools/make_job5_inputs.py` builds the inputs.
   - Unzip `results_gen.zip` into `results/job5`, then run `python tools/analyze_job5.py results/job5/gen`.
7. **Job 6: more generation** (code zip 2026.11.05.1). `python tools/make_job6_inputs.py` builds the inputs. Two notebooks, which can run at the same time:
   - **06a_vf_generate_more** (GPU T4 ×2, Internet ON; inputs foleyscore-code + video-foley-assets).
     - Runs the final model's curves and the ReWaS curves through Video-Foley's generator, with the same clips and seeds as Job 5.
     - Unzip `results_gen6a.zip` into `results/job6`.
   - **06b_mmaudio** (GPU T4 ×2, Internet ON; inputs foleyscore-code + Greatest Hits).
     - Runs MMAudio large_44k_v2 from the video, with and without a label prompt.
     - Unzip `results_mm.zip` into `results/job6`.
   - Then run both of these (FAD + CLAP weights go in `.cache/eval`):
     - `python tools/analyze_job5.py results/job5/gen --more results/job6/gen --out results/job6/analysis`
     - `python tools/audio_quality.py results/job5/gen results/job6/gen`
8. **Job 3: diagnostics** (`03_diagnostics`, first data version only). Covers frame-offset measurement, scoring variants, the timing breakdown and decay per material.

`python tools/make_notebooks.py` regenerates the notebooks. `docs/PAPER_EVIDENCE_PLAN.md` lists what each run must show, including the pass rules fixed before the results were seen.

Bump `__version__` in `foleyscore/__init__.py` for every new code zip. The notebooks use the highest version they find, so older copies inside other inputs are ignored.

## Local checks

```bash
python -m pytest tests -q -p no:warnings
python tools/check_gh_local.py --n 80   # automatic onsets vs human hit labels on real clips
python tools/av_audit.py --video_dir Dataset/dataset-20gb/vis-data-256 --out results/audit   # motion vs sound timing audit (model-free)
python tools/resync_map.py   # per-recording sound/video corrections for re-synced training (train recordings only) -> foleyscore/data/resync_gh.json
python tools/analyze_runs.py results/job2b   # seeds, bootstrap tests, decay, calibrated timing
```

Local data:
- `Dataset/dataset-20gb/vis-data-256/`: Greatest Hits at low resolution, 977 recordings.
- `Dataset/vis-data.zip`: full resolution, 50 GB. Not needed for Stage 1.

## Figures

`python tools/make_paper_figs.py` regenerates every figure from the saved results (written to `paper/figs/`).

## Pretrained model and live demo

`tools/guide_demo.py` runs ImpactFormer on one real clip on the CPU. It uses the **final** model when these files exist:

1. `models/envformer_final/best.pt`, from the repository's v1.0 release. This is the Job 2b output `runs/v2_envformer_full_s0/best.pt`. Its config is `configs/envformer_final.yaml`, and it is also stored inside the checkpoint.
2. `.cache/mmaudio/ext_weights/synchformer_state_dict.pth`, from https://github.com/hkchengrex/MMAudio/releases/download/v0.1/synchformer_state_dict.pth (MD5 `5b2f5594b0730f70e41e549b7c94390c`).

## Demo page and notebook

**The page** is built by `python tools/make_guide_page.py` (about 1–2 minutes) and written to `notebooks/guide_demo/index.html`. Open it in Chrome or Edge. It shows:
- the architecture with the full `envformer.py`, `losses.py` and config source;
- tensor shapes and weight counts;
- training curves;
- the live demo;
- all results tables and figures;
- videos of one test clip with every soundtrack, and the event edits.

**The notebook** has the same material as runnable code. Build it with `python tools/make_guide_notebook.py`, then run all cells. It is written to `notebooks/ImpactFormer_guide_demo.ipynb`.

## Comparison demo

`python tools/make_comparison_demo.py` writes `notebooks/comparison_demo/index.html` and a zip next to it.
- **Contents:** five test clips, each a silent video whose soundtrack you switch live (real / ImpactFormer / Video-Foley / ReWaS-style / MMAudio), with a hit timeline per system against the human labels.
- **How the clips are chosen:** a fixed rule picks the 20th, 40th, 50th, 60th and 80th percentiles of our audio F1@50 among the 240 generated clips.
- **Testing over HTTP:** run `python tools/serve_range.py 8767 notebooks/comparison_demo`. Media seeking needs range requests, which this server supports.

## Project website

Live page: https://aie25017-website.vercel.app (Vercel project `aie25017-website`). A copy is served by GitHub Pages from the repository's `gh-pages` branch at https://profesor47.github.io/AIE25017_repository/ (only while the repository is public).

To rebuild and publish it:
1. Run `python tools/make_website.py`, which assembles `website/` from `tools/website_template.html`. It cuts the four listening-demo clips (`WEB_CLIPS`) from the source videos and the generated audio itself, so the comparison demo does not need to be rebuilt first. `website/index.html` is a complete static page.
2. Vercel: from `website/`, run `vercel deploy --prod --yes`. The `.vercel/` link and `.env.local` in that folder are kept by the build and are not served.
3. GitHub Pages: replace the files on the `gh-pages` branch with the contents of `website/` (without `.vercel/`, `.env.local` and `.gitignore`), then push.

The demo clips are chosen by a stated rule (every system finds most labelled hits and ImpactFormer scores highest, one per material group); the page says so and gives the all-clip averages beside them.

To test locally, run `python tools/serve_range.py 8768 website`, then open `/index.html`.
