"""Build the media for the listening test (2AFC, same video, two soundtracks).

Trials (clips drawn at random with a fixed seed from the 240 Job 5/6 test clips with >= 3 labelled hits;
no clip is used twice):
  12 x full vs vf        (same generator, different loudness curve)
  12 x full vs mmaudio   (MMAudio with its label prompt, the stronger MMAudio condition)
   2 x catch: real audio vs the same audio 300 ms late (attention check)
Both soundtracks of a trial are gain-matched to the same integrated loudness (-26 LUFS, or lower when a
file's peak would pass -1 dBFS; one linear gain per file, no compression), then muxed with the clip's
silent 10 s video. File names are random, and the
page never learns which file is which: the key stays in results/listening/key.json.

    python tools/make_listening_test.py      # -> listening_test/media/*.mp4, listening_test/trials.json
"""
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import analyze_runs as A  # noqa: E402
from analyze_job5 import ffmpeg_exe, read_audio  # noqa: E402
from foleyscore.data.greatest_hits import recording_of  # noqa: E402

SR, TARGET_LUFS, PEAK_MAX, CATCH_DELAY = 16000, -26.0, 10 ** (-1 / 20), 0.3
GEN = {"full": "results/job6/results_gen6a/gen", "vf": "results/job5/gen", "mmaudio": "results/job6/results_mm/gen"}


def lufs(wav):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.wav")
        sf.write(p, wav, SR)
        err = subprocess.run([ffmpeg_exe(), "-nostats", "-i", p, "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    return float(m[-1])


def match_pair(pair):
    """Both files of a trial to the SAME integrated loudness: the target, or lower if a file's peak
    would pass -1 dBFS at the target (impact sounds are peaky). One linear gain per file."""
    lu = {c: lufs(w) for c, w in pair.items()}
    reach = {c: lu[c] + 20 * np.log10(PEAK_MAX / max(float(np.abs(w).max()), 1e-9)) for c, w in pair.items()}
    level = min(TARGET_LUFS, min(reach.values()))
    return {c: ((w * 10 ** ((level - lu[c]) / 20)).astype(np.float32), level - lu[c], lu[c], level)
            for c, w in pair.items()}


def mux(video_src, start, wav, out):
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a.wav")
        sf.write(a, wav[: 10 * SR], SR)
        subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", "10", "-i", video_src, "-i", a,
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "slow", "-crf", "24",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1",
                        "-movflags", "+faststart", "-shortest", out], check=True)


def main():
    out_dir, key_dir = os.path.join(ROOT, "listening_test"), os.path.join(ROOT, "results", "listening")
    media = os.path.join(out_dir, "media")
    os.makedirs(media, exist_ok=True)
    os.makedirs(key_dir, exist_ok=True)
    video_dir = os.path.join(ROOT, "Dataset/dataset-20gb/vis-data-256")

    z = np.load(os.path.join(ROOT, "kaggle/job6_mmaudio.npz"))
    d = A.load_preds(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_novote_s0/preds_test.npz"))
    idx = {str(c): i for i, c in enumerate(d["ids"])}
    clips = [str(c) for c in z["clip"] if len(d["gt_list"][idx[str(c)]]) >= 3]
    rng = np.random.default_rng(2026)
    order = [clips[i] for i in rng.permutation(len(clips))]
    plan = [(c, "vf") for c in order[:12]] + [(c, "mmaudio") for c in order[12:24]] + [(c, "catch") for c in order[24:26]]

    trials, key = [], {}
    for n, (cid, comp) in enumerate(plan):
        rec, k = cid.rsplit("_", 1)
        src, start = os.path.join(video_dir, rec + "_denoised.mp4"), int(k) * 10.0
        if comp == "catch":
            real = read_audio(video_dir, cid)
            late = np.concatenate([np.zeros(int(CATCH_DELAY * SR), np.float32), real])[: len(real)]
            pair = {"real": real, "real_late300ms": late}
        else:
            pair = {c: sf.read(os.path.join(ROOT, GEN[c], c, cid + ".wav"), dtype="float32")[0] for c in ("full", comp)}
        files = {}
        for cond, (wav_m, gain_db, lu_in, level) in match_pair(pair).items():
            name = secrets.token_hex(6) + ".mp4"
            mux(src, start, wav_m, os.path.join(media, name))
            files[name] = {"cond": cond, "gain_db": round(gain_db, 2), "lufs_in": round(lu_in, 2),
                           "lufs_out": round(level, 2)}
        tid = f"t{n:02d}"
        names = sorted(files)                      # page order carries no information
        trials.append({"id": tid, "files": names})
        key[tid] = {"clip": cid, "recording": recording_of(cid), "comparison": comp, "files": files}
        print(tid, cid, comp, {f: v["cond"] for f, v in files.items()}, flush=True)

    with open(os.path.join(out_dir, "trials.json"), "w") as f:
        json.dump(trials, f)
    with open(os.path.join(key_dir, "key.json"), "w") as f:
        json.dump({"target_lufs": TARGET_LUFS, "catch_delay_s": CATCH_DELAY, "seed": 2026, "trials": key}, f, indent=1)
    size = sum(os.path.getsize(os.path.join(media, x)) for x in os.listdir(media))
    print(f"{len(trials)} trials, {len(os.listdir(media))} videos, {size / 1e6:.1f} MB -> {media}")


if __name__ == "__main__":
    main()
