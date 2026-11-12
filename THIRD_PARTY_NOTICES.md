# Third-party notices

This repository's own code is under the MIT licence (see [LICENSE](LICENSE)). The items below come from other projects and keep their own terms.

## Code included in this repository

**PANNs**: [qiuqiangkong/audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn), MIT licence.
- `foleyscore/eval/panns_wlc14.py` ports the `Wavegram_Logmel_Cnn14` model definition, inference only.
- The port keeps the original layer and parameter names, so that the released checkpoint loads.
- Licence notice:

```
Copyright (c) 2018-2020 Qiuqiang Kong

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Code used but not included

These projects are cloned or installed separately, by you or by the Kaggle notebooks.

**Video-Foley**: [jnwnlee/video-foley](https://github.com/jnwnlee/video-foley).
- Used for the train/test split lists, the reference evaluation (`evaluate.py`), the RMS2Sound generator, and the CLAP model of its evaluation code.
- Its released checkpoints are downloaded from the links in its README.
- No Video-Foley files are included here. Its repository had no licence file when we used it.
- To make results directly comparable, this project wrote its own versions of Video-Foley's targets, loss, metrics and Video2RMS architecture, in `foleyscore/rms.py`, `foleyscore/losses.py`, `foleyscore/metrics.py` and `foleyscore/models/video2rms.py`.
- `video2rms.py` keeps the original layer and parameter names, so that the released checkpoint loads.

**MMAudio**: [hkchengrex/MMAudio](https://github.com/hkchengrex/MMAudio), MIT licence.
- Provides the Synchformer feature extractor and serves as a comparison system (`kaggle/mmaudio_generate.py`).
- The Synchformer weights come from MMAudio's v0.1 release.

## Pretrained weights downloaded at run time

Each of these is fetched from its own source and keeps its own licence:

- **DINOv2 ViT-S/14** (`vit_small_patch14_dinov2.lvd142m`, through timm), Apache-2.0.
- **Synchformer** (Iashin et al.), from MMAudio's release.
- **PANNs Wavegram-Logmel-CNN14** checkpoint, used for FAD.
- **CLIP DFN5B ViT-H/14**, only for the optional `clip` feature stream, which the final model does not use.

## Data

**Greatest Hits** (Owens et al., "Visually Indicated Sounds", CVPR 2016) is available from [the project page](https://andrewowens.com/vis/) for research use. It is **not** redistributed here.

These files in this repository are derived from it and come under the same terms:
- `foleyscore/data/resync_gh.json`: per-recording timing corrections for training recordings.
- `kaggle/job5_items.npz`, `kaggle/job6_items.npz` and `kaggle/job6_mmaudio.npz`: clip ids, Video-Foley-style text prompts, loudness classes and seeds for the generation jobs.
- The reports and figures.
