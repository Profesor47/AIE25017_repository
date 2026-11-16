# Reports

These are the analysis reports from the final runs. Each is a copy of a file the analysis tools write into `results/`, a local folder that is not part of the repository. The numbers in the main README and in the paper come from these files.

| Report | What it covers | Written by |
|---|---|---|
| [envelope_results.md](envelope_results.md) | Envelope prediction on the 732 test clips: every model group, mean ± std over 3 seeds, ablations, paired recording-bootstrap tests, decay per material | `tools/analyze_runs.py results/job2b` |
| [envelope_results_summary.json](envelope_results_summary.json) | The same results in machine-readable form, per seed | `tools/analyze_runs.py` |
| [generation_all_systems.md](generation_all_systems.md) | Generated audio on 240 test clips: Video-Foley's RMS2Sound driven by each loudness curve (ground truth, ImpactFormer, ReWaS-style, Video-Foley), plus MMAudio from the video | `tools/analyze_job5.py ... --more results/job6/gen` |
| [generation_job5.md](generation_job5.md) | The first generation run (Job 5), with the earlier ImpactFormer, including the event-editing experiment | `tools/analyze_job5.py results/job5/gen` |
| [audio_quality.md](audio_quality.md) | FAD (PANNs Wavegram-Logmel embeddings) and CLAP similarity of the generated audio | `tools/audio_quality.py` |
| [av_sync_audit.md](av_sync_audit.md) | Model-free audit of motion-to-sound timing in Greatest Hits | `tools/av_audit.py` |
| [diagnostics.md](diagnostics.md) | Frame-time offsets from 29.97 → 30 fps resampling, scoring variants, timing breakdown | `kaggle/03_diagnostics.ipynb` (Job 3) |

**Group names** in the reports:
- `v2_*`: models trained on data version 2, which keeps the true frame times.
- `v1_*`: models trained on the first data version, with frames resampled to 30 fps.
- `v2_envformer_full`: the final ImpactFormer.
- The ablations remove one part each: `novote`, `frame` (frame-level events), `dense` (no event branch), and `resync` (per-recording timing correction).
- `vf_released`: Video-Foley's released checkpoint, scored with its own preprocessing.
- `v2_rewas`: the ReWaS-style baseline.

In the generation reports:
- `full`: the final ImpactFormer.
- `ours`: the earlier ImpactFormer (first data version).
- `gt`: the ground-truth envelope.
- `vf`: Video-Foley's released Video2RMS.
- `rewas`: the ReWaS-style curve.
- `mmaudio` and `mmaudio_notext`: MMAudio with and without the text prompt.

**Accuracy.** Each accuracy column states its rule:
- **"official"** follows Video-Foley's evaluation code.
- **"active-step"** scores only the steps where the target is not silent.

About 75% of target steps are silent. Under the official rule, a model that predicts the quietest non-silent class everywhere gets very high ±1 dB accuracy. The active-step rule closes that loophole. The main tables use active-step accuracy.
