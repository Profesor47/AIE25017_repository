"""Build the inputs of Job 6 on exactly the 240 test clips, prompts and seeds of Job 5.

Job 6a (Video-Foley's RMS-ControlNet, kaggle/vf_generate.py), more loudness curves:
  full   ImpactFormer final model (frame votes, seed 0)
  rewas  ReWaS-style regressor, checkpoint chosen on active-step ±3 dB (Job 2d, seed 0)
Job 6b (MMAudio, kaggle/mmaudio_generate.py): the same clips, same seeds; MMAudio sees the video
  and, in one of its two conditions, a clean version of the label prompt (the material/action words
  of Video-Foley's prompt without their "None" placeholders).

    python tools/make_job6_inputs.py   # writes kaggle/job6_items.npz and kaggle/job6_mmaudio.npz
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import analyze_runs as A  # noqa: E402
from foleyscore.data.greatest_hits import recording_of  # noqa: E402

VERB = {"hit": "hitting", "scratch": "scratching"}


def clean_prompt(times_dir, clip_id, length=10):
    """Material/action words of the labelled hits in the clip, without 'None' placeholders."""
    video, index = clip_id.rsplit("_", 1)
    start, end = int(index) * length, (int(index) + 1) * length
    pairs = []
    with open(os.path.join(times_dir, video + "_times.txt")) as f:
        for line in f:
            t, material, action, _ = line.split()
            if start <= float(t) < end:
                m = None if material == "None" else material
                v = VERB.get(action) if action != "None" else None
                if (v, m) not in pairs:
                    pairs.append((v, m))
    words = []
    for v, m in pairs:
        if v and m:
            w = f"{v} {m}"
        elif v:
            w = f"{v} something"
        elif m:
            w = f"hitting {m}"
        else:
            continue
        if w not in words:
            words.append(w)
    if not words:
        words = ["hitting something"]
    return "A person " + ", then ".join(words) + " with a wooden drumstick."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job5", default=os.path.join(ROOT, "kaggle/job5_items.npz"))
    ap.add_argument("--full", default=os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0"))
    ap.add_argument("--rewas", default=os.path.join(ROOT, "results/job2b/results_small_D/runs/v2_rewasacc_s0"))
    ap.add_argument("--times_dir", default=os.path.join(ROOT, "Dataset/dataset-20gb/vis-data-256"))
    ap.add_argument("--out", default=os.path.join(ROOT, "kaggle/job6_items.npz"))
    ap.add_argument("--out_mm", default=os.path.join(ROOT, "kaggle/job6_mmaudio.npz"))
    a = ap.parse_args()

    z = np.load(a.job5)
    gt = [i for i, c in enumerate(z["cond"]) if str(c) == "gt"]
    clips = [str(z["clip"][i]) for i in gt]
    prompt = {str(z["clip"][i]): str(z["prompt"][i]) for i in gt}
    seed = {str(z["clip"][i]): int(z["seed"][i]) for i in gt}
    gt_cls = {str(z["clip"][i]): z["cls"][i] for i in gt}

    items = []
    for cond, run in (("full", a.full), ("rewas", a.rewas)):
        p = A.load_preds(os.path.join(run, "preds_test.npz"))
        idx = {str(c): i for i, c in enumerate(p["ids"])}
        missing = [c for c in clips if c not in idx]
        assert not missing, f"{cond}: {len(missing)} Job 5 clips not in {run}"
        agree = np.mean([(p["gt_cls"][idx[c]] == gt_cls[c]).mean() for c in clips])
        assert agree > 0.99, f"{cond}: ground truth differs from Job 5 ({agree:.3f})"
        for c in clips:
            items.append((f"{cond}/{c}", c, cond, prompt[c], p["pred_cls"][idx[c]].astype(np.int8), seed[c]))

    np.savez_compressed(
        a.out, name=np.array([x[0] for x in items]), clip=np.array([x[1] for x in items]),
        cond=np.array([x[2] for x in items]), prompt=np.array([x[3] for x in items]),
        cls=np.stack([x[4] for x in items]), seed=np.array([x[5] for x in items], np.int64))
    mm_prompt = [clean_prompt(a.times_dir, c) for c in clips]
    np.savez_compressed(a.out_mm, clip=np.array(clips), seed=np.array([seed[c] for c in clips], np.int64),
                        prompt=np.array(mm_prompt), start_s=np.array([int(c.rsplit("_", 1)[1]) * 10.0 for c in clips]))
    print(f"{len(items)} Video-Foley items ({len(clips)} clips x full/rewas, "
          f"{len({recording_of(c) for c in clips})} recordings) -> {a.out}")
    print(f"{len(clips)} MMAudio clips -> {a.out_mm}")
    for c in clips[:3]:
        print(" ", c, "|", mm_prompt[clips.index(c)], "| VF prompt:", prompt[c][:90])


if __name__ == "__main__":
    main()
