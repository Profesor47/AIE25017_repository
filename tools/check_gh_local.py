"""Local sanity check on real Greatest Hits data (no ffmpeg needed).

Reads audio from <rec>_denoised.wav (96 kHz -> 16 kHz), cuts Video-Foley clips,
and compares our automatic onsets (used as training targets) with the human
hit annotations (*_times.txt). Also prints RMS-target statistics.

python tools/check_gh_local.py --data Dataset/dataset-20gb/vis-data-256 --n 80
"""
import argparse
import os
import sys
import wave

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
from foleyscore.data import greatest_hits as GH  # noqa: E402


def read_wav16k(path):
    with wave.open(path) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        x = np.frombuffer(w.readframes(w.getnframes()), {2: np.int16, 4: np.int32}[sw]).astype(np.float32)
    x = x.reshape(-1, ch).mean(1) / float(2 ** (8 * sw - 1))
    g = np.gcd(sr, 16000)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Dataset/dataset-20gb/vis-data-256")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=80)
    args = ap.parse_args()
    clips = [c for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, args.split)]
    rng = np.random.default_rng(0)
    clips = [clips[i] for i in sorted(rng.choice(len(clips), min(args.n, len(clips)), replace=False))]
    cache, auto, human, silent, n_ev = {}, [], [], [], []
    for c in clips:
        rec, k = GH.recording_of(c), GH.clip_index(c)
        if rec not in cache:
            cache = {rec: (read_wav16k(os.path.join(args.data, f"{rec}_denoised.wav")),
                           GH.parse_times(os.path.join(args.data, f"{rec}_times.txt")))}
        wav, rows = cache[rec]
        seg = wav[k * 160000:(k + 1) * 160000]
        tg = T.all_targets(seg)
        auto.append(tg["auto_onsets"])
        human.append(GH.clip_annotations(rows, k)["onsets"])
        silent.append(float((tg["rms_cls"] == 0).mean()))
        n_ev.append(int(tg["ev_y"].sum()))
    bias = M.calibrate_bias(auto, human)
    meter = M.OnsetMeter()
    for a, h in zip(auto, human):
        meter.add(a - bias, h)
    r = meter.result()
    print(f"{len(clips)} {args.split} clips | human hits {sum(map(len, human))} | auto onsets {sum(map(len, auto))}")
    print(f"auto vs human: constant offset {bias * 1000:+.1f} ms (removed), "
          f"F1@25ms {r['onset_f1@25ms']:.3f}, F1@50ms {r['onset_f1@50ms']:.3f}, F1@100ms {r['onset_f1@100ms']:.3f}, "
          f"median error {r['onset_med_err_ms']:.1f} ms")
    print(f"precision@50ms {r['onset_p@50ms']:.3f} | recall@50ms {r['onset_r@50ms']:.3f}")
    print(f"silent RMS frames: {np.mean(silent) * 100:.1f}% | event frames per clip: {np.mean(n_ev):.1f}")


if __name__ == "__main__":
    main()
