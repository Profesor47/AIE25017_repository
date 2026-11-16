"""Score the audio generated in Job 5 (Video-Foley's RMS-ControlNet driven by different loudness curves).

Main comparison (same clips, prompts and seeds; only the loudness curve differs):
  gt (quantised ground truth, ceiling) / ours (ImpactFormer) / vf (Video-Foley's released Video2RMS)
Metrics per generated clip:
  E-L1 (Video-Foley's evaluate_v2s: L1 between frame RMS of generated and ground-truth audio,
        512/128 framing, no filter, 10 s) and the same on the filtered target curve (our protocol)
  hit timing: onsets detected in the generated audio vs the human hit labels, F1@25/50/100 ms
              (no bias calibration, identical for all conditions), and vs onsets of the real audio
  hit count error |#generated onsets - #labelled hits|
Paired recording-level bootstrap for ours - vf and ours - gt.
Editing subset: is the edited hit removed / moved / longer, and is the rest of the clip unchanged?

    python tools/analyze_job5.py <gen_dir> [--video_dir Dataset/dataset-20gb/vis-data-256]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import analyze_runs as A  # noqa: E402
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
from foleyscore.data.greatest_hits import recording_of  # noqa: E402

TOLS = (0.025, 0.05, 0.1)
NEAR = 0.04          # an onset "at" a time: within 40 ms


def ffmpeg_exe():
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def read_audio(video_dir, cid, sr=16000):
    rec, k = cid.rsplit("_", 1)
    path = os.path.join(video_dir, rec + "_denoised.mp4")
    if not os.path.exists(path):
        return None
    cmd = [ffmpeg_exe(), "-v", "error", "-ss", f"{int(k) * 10:.3f}", "-t", "10.000", "-i", path,
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()


def their_rms(wav):
    """Video-Foley RMS.get_rms (512/128, reflect pad, no filter) on the first 10 s."""
    return R.frame_rms(R.pad_or_trim(wav.astype(np.float32)))


def load_gen(gen_dir):
    out = {}
    for f in glob.glob(os.path.join(gen_dir, "*", "*.wav")):
        cond = os.path.basename(os.path.dirname(f))
        out[(cond, os.path.basename(f)[:-4])] = f
    return out


def clip_metrics(wav, gt_onsets, real_onsets, gt_cont, gt_rms_theirs):
    on = np.asarray(T.detect_onsets(wav.astype(np.float32)), float)
    on = on[on < 10.0]
    m = {"n_on": len(on), "n_gt": len(gt_onsets),
         "el1_ours": float(np.abs(R.rms_target(R.pad_or_trim(wav.astype(np.float32))) - gt_cont).mean())}
    if gt_rms_theirs is not None:
        m["el1_theirs"] = float(np.abs(their_rms(wav) - gt_rms_theirs).mean())
    for t in TOLS:
        m[f"tp{int(t * 1000)}"] = len(M.match_onsets(on, gt_onsets, t))
        m[f"tpa{int(t * 1000)}"] = len(M.match_onsets(on, real_onsets, t))
    m["n_real"] = len(real_onsets)
    return m


def f1(rows, t, ref="gt"):
    tp = sum(r[f"tp{int(t * 1000)}" if ref == "gt" else f"tpa{int(t * 1000)}"] for r in rows)
    n_ref = sum(r["n_gt"] if ref == "gt" else r["n_real"] for r in rows)
    return 2 * tp / max(sum(r["n_on"] for r in rows) + n_ref, 1)


def summarise(rows):
    s = {f"F1@{int(t * 1000)} (labels)": f1(rows, t) for t in TOLS}
    s.update({f"F1@{int(t * 1000)} (real-audio onsets)": f1(rows, t, "real") for t in TOLS})
    s["E-L1 (evaluate_v2s)"] = float(np.mean([r["el1_theirs"] for r in rows])) if all("el1_theirs" in r for r in rows) else float("nan")
    s["E-L1 (filtered curve)"] = float(np.mean([r["el1_ours"] for r in rows]))
    s["hit count error"] = float(np.mean([abs(r["n_on"] - r["n_gt"]) for r in rows]))
    return s


def bootstrap(per, a, b, recs, n=2000, seed=0):
    """Paired over recordings: metric(a) - metric(b)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for cid in per[a]:
        if cid in per[b]:
            by[recording_of(cid)].append(cid)
    keys = sorted(by)
    base = {k: summarise([per[a][c] for c in sum((by[r] for r in keys), [])])[k] -
            summarise([per[b][c] for c in sum((by[r] for r in keys), [])])[k] for k in summarise([next(iter(per[a].values()))])}
    draws = defaultdict(list)
    for _ in range(n):
        rs = rng.choice(keys, len(keys))
        cids = [c for r in rs for c in by[r]]
        sa, sb = summarise([per[a][c] for c in cids]), summarise([per[b][c] for c in cids])
        for k in sa:
            draws[k].append(sa[k] - sb[k])
    out = {}
    for k, v in draws.items():
        v = np.array(v)
        lower_better = "E-L1" in k or "error" in k
        p = float(np.mean(v >= 0)) if lower_better else float(np.mean(v <= 0))
        out[k] = (base[k], float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), p)
    return out, len(keys)


def edit_analysis(z, gen, sr=16000):
    rows = []
    for cid, t, tau in zip(z["edit_clip"], z["edit_t"], z["edit_tau"]):
        cid = str(cid)
        w = {}
        for v in ("base", "remove", "shift", "decay"):
            f = gen.get((f"edit_{v}", cid))
            if f is None:
                break
            w[v] = sf.read(f)[0].astype(np.float32)
        if len(w) < 4:
            continue
        on = {v: np.asarray(T.detect_onsets(x), float) for v, x in w.items()}
        near = lambda o, x: bool(np.any(np.abs(o - x) <= NEAR))  # noqa: E731
        rt = R.rms_frame_times(R.N_RMS)
        lin = {v: R.frame_rms(R.pad_or_trim(x)) for v, x in w.items()}
        tau_m = {v: T.fit_decay(lin[v], rt, t, t + 0.6)[1] for v in ("base", "decay")}
        far = np.abs(rt - t) > 0.6
        keep = {v: float(np.corrcoef(lin["base"][far], lin[v][far])[0, 1]) for v in ("remove", "shift", "decay")}
        rows.append({"clip": cid, "t": float(t),
                     "base_has_hit": near(on["base"], t), "remove_has_hit": near(on["remove"], t),
                     "shift_at_new": near(on["shift"], t + float(z["shift_s"])), "shift_at_old": near(on["shift"], t),
                     "base_at_new": near(on["base"], t + float(z["shift_s"])),
                     "tau_base": tau_m["base"], "tau_decay": tau_m["decay"], "rest_corr": keep})
    if not rows:
        return {}, rows
    m = lambda k: float(np.mean([r[k] for r in rows]))  # noqa: E731
    res = {
        "clips": len(rows),
        "hit present in base audio": m("base_has_hit"),
        "hit present after REMOVE": m("remove_has_hit"),
        "onset at new time after SHIFT": m("shift_at_new"),
        "onset at new time in base (chance)": m("base_at_new"),
        "onset at old time after SHIFT": m("shift_at_old"),
        "median decay ratio DECAY/base (target x%g)" % float(z["decay_x"]):
            float(np.median([r["tau_decay"] / max(r["tau_base"], 1e-3) for r in rows])),
        "share with longer decay": float(np.mean([r["tau_decay"] > r["tau_base"] for r in rows])),
        "RMS corr. away from the edit (remove/shift/decay)":
            [float(np.mean([r["rest_corr"][v] for r in rows])) for v in ("remove", "shift", "decay")],
    }
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen_dir", help="Job 5 gen dir (report goes to <gen_dir>/analysis unless --out)")
    ap.add_argument("--more", nargs="*", default=[], help="more gen dirs (Job 6a/6b) scored on the same clips")
    ap.add_argument("--items", default=os.path.join(ROOT, "kaggle", "job5_items.npz"))
    ap.add_argument("--preds", default=os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_novote_s0/preds_test.npz"))
    ap.add_argument("--video_dir", default=os.path.join(ROOT, "Dataset/dataset-20gb/vis-data-256"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = a.out or os.path.join(a.gen_dir, "analysis")
    os.makedirs(out, exist_ok=True)

    z = np.load(a.items)
    gen = {}
    for d_ in [a.gen_dir] + a.more:
        gen.update(load_gen(d_))
    d = A.load_preds(a.preds)
    idx = {str(c): i for i, c in enumerate(d["ids"])}
    auto = [[] for _ in d["ids"]]
    for t, c in zip(d["auto_onsets"], d["auto_clip"]):
        auto[int(c)].append(t)

    per = defaultdict(dict)
    cache = {}
    for (cond, cid), f in sorted(gen.items()):
        if cond.startswith("edit_") or cid not in idx:
            continue
        i = idx[cid]
        if cid not in cache:
            real = read_audio(a.video_dir, cid)
            cache[cid] = None if real is None else their_rms(real)
        wav = sf.read(f)[0]
        per[cond][cid] = clip_metrics(wav, d["gt_list"][i], np.array(auto[i]), d["gt_cont"][i].astype(np.float64), cache[cid])

    order = ("gt", "full", "ours", "rewas", "vf", "mmaudio", "mmaudio_notext")
    conds = [c for c in order if per.get(c)] + sorted(c for c in per if c not in order and per[c])
    common = set.intersection(*(set(per[c]) for c in conds)) if conds else set()
    per = {c: {k: v for k, v in per[c].items() if k in common} for c in conds}
    report = {"clips": len(common), "recordings": len({recording_of(c) for c in common}),
              "conditions": {c: summarise(list(per[c].values())) for c in conds if per[c]}}
    lines = [f"# Generated audio: Video-Foley's RMS-ControlNet driven by loudness curves (gt/full/ours/rewas/vf), "
             f"and MMAudio from the video\n\n{len(common)} test clips "
             f"({report['recordings']} recordings) generated under every condition; same seed per clip.\n",
             "| condition | " + " | ".join(next(iter(report["conditions"].values())).keys()) + " |",
             "|---" * (1 + len(next(iter(report["conditions"].values())))) + "|"] if report["conditions"] else []
    for c, s in report["conditions"].items():
        lines.append(f"| {c} | " + " | ".join(f"{v:.4f}" if "E-L1" in k else f"{v:.3f}" for k, v in s.items()) + " |")
    report["paired"] = {}
    main_c = "full" if "full" in per else "ours"
    pairs = [(main_c, c) for c in conds if c != main_c] + [("ours", "vf"), ("vf", "gt")]
    pairs = list(dict.fromkeys(p for p in pairs if p[0] != p[1]))
    for pa, pb in pairs:
        if pa in per and pb in per and common:
            b, nrec = bootstrap(per, pa, pb, None, n=a.boot)
            report["paired"][f"{pa}-{pb}"] = b
            lines += [f"\n## {pa} - {pb} (paired over {nrec} recordings; one-sided p that {pa} is not better)\n",
                      "| metric | difference | 95% CI | p |", "|---|---|---|---|"]
            for k, (m_, lo, hi, p) in b.items():
                lines.append(f"| {k} | {m_:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.3f} |")
    er, erows = edit_analysis(z, gen)
    report["edits"] = er
    if er:
        lines += ["\n## Editing one predicted event (same seed and prompt as the unedited clip)\n",
                  "| measure | value |", "|---|---|"]
        lines += [f"| {k} | {v if not isinstance(v, float) else round(v, 3)} |" for k, v in er.items()]
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump({**report, "per_clip": per, "edit_rows": erows}, f, indent=1, default=str)
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
