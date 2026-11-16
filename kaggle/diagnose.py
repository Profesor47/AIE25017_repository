"""Kaggle job 3: diagnostics for the Stage-1 results of Job 2 (no training).

1. Frame timing. Greatest Hits videos are 29.97 fps. Job 1 converted them to 30 fps with
   ffmpeg's fps filter (repeating a frame now and then), so the frame we call "frame n" can show
   a moment up to ~30 ms away from n/30 s. This measures that offset for every val/test clip
   (one ffmpeg pass per clip with two showinfo filters; frames are matched by checksum).
2. Loudness scores under several scoring variants (linear or µ-law E-L1; which silent steps are
   dropped), for every model plus trivial baselines, to line up with Video-Foley's Table I.
3. Timing: per-hit errors, whole-frame vs inside-frame errors, per-clip bias spread, and how much
   an exact frame-time correction would help the models we already have.
4. Decay time per material (event models).

python kaggle/diagnose.py --runs auto --clips auto --video_dir auto --out /kaggle/working/diag
Writes <out>/report.md, report.json, offsets.npz and figures.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from foleyscore import decode as D  # noqa: E402
from foleyscore import engine as E  # noqa: E402
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore.data import greatest_hits as GH  # noqa: E402
from foleyscore.data.dataset import ClipFeatureDataset, collate  # noqa: E402

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FPS = 30
PAPER = {"random": {"e_l1": 0.299, "acc_1db": 0.077, "acc_3db": 0.165, "acc_6db": 0.248},
         "quantised GT": {"e_l1": 0.018, "acc_1db": 1.0, "acc_3db": 1.0, "acc_6db": 1.0},
         "Video2RMS (published)": {"e_l1": 0.080, "acc_1db": 0.165, "acc_3db": 0.361, "acc_6db": 0.506}}


# ------------------------------------------------------------------ finding inputs
def find_clips(root="/kaggle/input"):
    best, n_best = None, 0
    for dp, _, fs in os.walk(root, followlinks=True):
        n = sum(f.endswith(".npz") for f in fs)
        if os.path.basename(dp) == "clips" and n > n_best:
            best, n_best = dp, n
    return best


def find_runs(root="/kaggle/input"):
    """{run name: best.pt path} from any attached Job 2 output."""
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "**", "runs", "*", "best.pt"), recursive=True)):
        out.setdefault(os.path.basename(os.path.dirname(p)), p)
    return out


# ------------------------------------------------------------------ 1. frame timing
_LINE = re.compile(r"Parsed_showinfo_(\d+).*?\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:(\S+).*?checksum:([0-9A-Fa-f]+)")


def frame_offsets(path: str, start: float, dur: float = 10.0, n: int = 300) -> np.ndarray | None:
    """For the frames Job 1 produced (`-ss start -t dur -i path -vf fps=30`, first n frames):
    true time of the shown picture minus the assumed time i/30, in seconds, shape (n,)."""
    cmd = [FFMPEG, "-v", "info", "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", path,
           "-an", "-vf", f"showinfo,fps={FPS},showinfo", "-f", "null", "-"]
    try:
        err = subprocess.run(cmd, capture_output=True, text=True, errors="ignore", timeout=600).stderr
    except Exception:
        return None
    rows = [(int(f), float(t), c.upper()) for f, _n, _pts, t, c in _LINE.findall(err)]  # (filter, pts_time, checksum)
    if not rows:
        return None
    ids = sorted({r[0] for r in rows})
    if len(ids) < 2:
        return None
    nat = [(t, c) for f, t, c in rows if f == ids[0]]
    fps_out = [(int(round(t * FPS)), c) for f, t, c in rows if f == ids[-1]]   # output ticks of 1/30 s
    # Job 1 wrote raw video, which has no timestamps, so ffmpeg fills every tick from 0 on:
    # output frame i shows the last fps-filter frame with tick <= i (the first one before it starts).
    out = []
    j = 0
    for i in range(n):
        while j + 1 < len(fps_out) and fps_out[j + 1][0] <= i:
            j += 1
        out.append((i, fps_out[j][1]))
    by_sum = {}
    for t, c in nat:
        by_sum.setdefault(c, []).append(t)
    e = np.full(n, np.nan)
    for i, (_, c) in enumerate(out[:n]):
        ts = by_sum.get(c)
        if ts:
            t_true = min(ts, key=lambda x: abs(x - i / FPS))
            e[i] = t_true - i / FPS
    if np.isnan(e).all():
        return None
    last = np.where(~np.isnan(e))[0]
    e[last[-1] + 1:] = e[last[-1]]                       # Job 1 repeats the last frame when short
    for i in range(n):                                   # rare unmatched frames: carry previous value
        if np.isnan(e[i]):
            e[i] = e[i - 1] if i else e[~np.isnan(e)][0]
    return e


def offset_at(e: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Frame-time offset (s) at clip times t (s), interpolated between frames."""
    return np.interp(np.asarray(t, float) * FPS, np.arange(len(e)), e)


# ------------------------------------------------------------------ 2. predictions
@torch.no_grad()
def predict_run(ckpt_path: str, clips: str, ids: list[str], device) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = E.build_model(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    streams = cfg["data"]["streams"]
    ds = ClipFeatureDataset(clips, ids, streams, cache=False)
    dl = DataLoader(ds, 16, num_workers=2, collate_fn=collate)
    res = {}
    for batch in dl:
        feats = {s: batch[s].to(device) for s in streams}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(feats)
        logits = out["logits"].float()
        cls = logits.argmax(1).cpu().numpy().astype(np.int16)
        curve = D.expectation_mu(logits).cpu().numpy().astype(np.float32)
        ev = None
        if "ev_logit" in out:
            ev = {"p": torch.sigmoid(out["ev_logit"].float()).cpu().numpy(),
                  "t_off": out.get("ev_t", out["ev_off"]).float().cpu().numpy(),
                  "amp": out["ev_amp"].float().cpu().numpy(),
                  "logtau": out["ev_logtau"].float().cpu().numpy()}
        for b, cid in enumerate(batch["id"]):
            res[cid] = {"cls": cls[b], "curve": curve[b],
                        "ev": None if ev is None else {k: v[b] for k, v in ev.items()}}
    return {"cfg": cfg, "epoch": ck.get("epoch"), "params": sum(p.numel() for p in model.parameters()),
            "pred": res}


def load_targets(clips: str, ids: list[str]) -> dict:
    keys = ["rms_cls", "rms_cont", "ev_y", "ev_off", "ev_logtau", "auto_onsets", "gt_onsets"]
    out = {}
    for cid in ids:
        p = os.path.join(clips, f"{cid}.npz")
        if os.path.exists(p):
            with np.load(p, allow_pickle=False) as z:
                out[cid] = {k: z[k] for k in keys if k in z.files}
    return out


def events_np(ev: dict, thresh: float, nms: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same rule as ImpactFormer.events: local maxima of p above thresh. Returns times, probs, taus."""
    p = ev["p"]
    pad = np.pad(p, nms, constant_values=-1)
    pm = np.max(np.stack([pad[i:i + len(p)] for i in range(2 * nms + 1)]), 0)
    idx = np.nonzero((p >= thresh) & (p == pm))[0]
    return ((idx + ev["t_off"][idx]) / FPS).astype(np.float64), p[idx], np.exp(ev["logtau"][idx])


# ------------------------------------------------------------------ scoring helpers
EDGES = R.get_mu_bins().clone()
EDGES[0] = 0.0
EDGES_MU = R.mu_law(EDGES).numpy()
EDGES = EDGES.numpy()


def loud_variants(pairs) -> dict:
    """pairs: list of (pred_cls, gt_cls, gt_cont). Clip-averaged scores under 6 variants."""
    acc = {}
    for dom in ("lin", "mu"):
        for drop in ("both-silent", "target-silent", "none"):
            e, a = [], [[], [], []]
            for p, g, c in pairs:
                p, g = np.asarray(p, int), np.asarray(g, int)
                c = np.clip(np.asarray(c, float), 0, None)
                keep = {"both-silent": ~((p == 0) & (g == 0)), "target-silent": g > 0,
                        "none": np.ones_like(g, bool)}[drop]
                if keep.sum() == 0:
                    continue
                if dom == "lin":
                    pv, tv = EDGES[p[keep]], c[keep]
                else:
                    pv, tv = EDGES_MU[p[keep]], R.mu_law(c[keep]).numpy()
                e.append(float(np.abs(pv - tv).mean()))
                for j, t in enumerate((2, 5, 8)):
                    a[j].append(float((np.abs(p[keep] - g[keep]) <= t).mean()))
            acc[f"{dom} / drop {drop}"] = {"e_l1": float(np.mean(e)), "acc_1db": float(np.mean(a[0])),
                                           "acc_3db": float(np.mean(a[1])), "acc_6db": float(np.mean(a[2]))}
    return acc


def onset_block(pred_lists, gt_lists, scores=None) -> dict:
    r = E.onset_scores(pred_lists, gt_lists, scores)
    keep = ["onset_f1@10ms", "onset_f1@25ms", "onset_f1@50ms", "onset_f1@100ms", "onset_med_err_ms",
            "onset_mean_err_ms", "onset_ap"]
    return {k: float(r[k]) for k in keep if k in r}


def matched_errors(pred_lists, gt_lists, tol=0.1):
    """Signed errors (s) of one-to-one matches, with clip index and the matched true time."""
    out = []
    for ci, (p, g) in enumerate(zip(pred_lists, gt_lists)):
        p, g = np.asarray(p, float), np.asarray(g, float)
        m = M.match_onsets(p, g, tol)
        for a, b in m:
            out.append((ci, p[a] - g[b], g[b], p[a]))
    return np.array(out, float).reshape(-1, 4)


def timing_analysis(name, val_ids, test_ids, tg, pred_val, pred_test, offs) -> dict:
    """pred_*: {cid: times (s)} already thresholded; bias fitted on val. offs: {cid: offset array}."""
    out = {}
    gv = [tg[c]["gt_onsets"] for c in val_ids]
    gt = [tg[c]["gt_onsets"] for c in test_ids]
    pv = [pred_val[c] for c in val_ids]
    pt = [pred_test[c] for c in test_ids]
    bias = M.calibrate_bias(pv, gv)
    pt_b = [p - bias for p in pt]
    out["bias_ms"] = bias * 1000
    out["test"] = onset_block(pt_b, gt)
    me = matched_errors(pt_b, gt)
    if len(me):
        err = me[:, 1]
        f_pred, f_gt = np.floor(me[:, 3] * FPS), np.floor(me[:, 2] * FPS)
        df = (f_pred - f_gt).astype(int)
        out["frame_error_share"] = {k: float(np.mean(v)) for k, v in
                                    {"same frame": df == 0, "off by 1": np.abs(df) == 1,
                                     "off by 2+": np.abs(df) >= 2}.items()}
        same = df == 0
        if same.any():
            centre = (f_gt[same] + 0.5) / FPS
            out["inside_frame_mae_ms"] = {"model": float(np.mean(np.abs(err[same])) * 1000),
                                          "frame-centre guess": float(np.mean(np.abs(centre - me[same, 2])) * 1000)}
        per_clip = {}
        for ci, e in zip(me[:, 0].astype(int), err):
            per_clip.setdefault(ci, []).append(e)
        meds = [np.median(v) for v in per_clip.values() if len(v) >= 3]
        out["per_clip_bias_ms"] = {"std": float(np.std(meds) * 1000), "iqr": float(np.subtract(
            *np.percentile(meds, [75, 25])) * 1000), "n_clips": len(meds)}
        # oracle: remove each clip's own median error (upper bound for any per-clip constant fix)
        clip_med = {ci: np.median(v) for ci, v in per_clip.items() if len(v) >= 3}
        pt_o = [p - clip_med.get(i, 0.0) for i, p in enumerate(pt_b)]
        out["oracle_per_clip_bias"] = onset_block(pt_o, gt)
        out["_signed_err_ms"] = (err * 1000).tolist()
    # exact frame-time correction (from measured offsets), both signs; bias refit on val
    if offs:
        for sign, label in ((1, "plus"), (-1, "minus")):
            cv = [p + sign * offset_at(offs[c], p) if c in offs else p for c, p in zip(val_ids, pv)]
            ct = [p + sign * offset_at(offs[c], p) if c in offs else p for c, p in zip(test_ids, pt)]
            b2 = M.calibrate_bias(cv, gv)
            out[f"frame_time_corrected_{label}"] = onset_block([p - b2 for p in ct], gt)
            if label == "plus":
                me2 = matched_errors([p - b2 for p in ct], gt)
                out["_signed_err_corrected_ms"] = (me2[:, 1] * 1000).tolist() if len(me2) else []
    return out


# ------------------------------------------------------------------ report
def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def f3(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="auto", help="folder with <run>/best.pt, or 'auto' (search /kaggle/input)")
    ap.add_argument("--clips", default="auto", help="gh-feats clips folder, or 'auto'")
    ap.add_argument("--video_dir", default="auto", help="Greatest Hits folder (videos + times), or 'auto'")
    ap.add_argument("--input_root", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/diag")
    ap.add_argument("--max_offset_clips", type=int, default=0, help="limit frame-offset measurement (0 = all)")
    ap.add_argument("--limit", type=int, default=0, help="debug: only N val and N test clips")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clips = find_clips(args.input_root) if args.clips == "auto" else args.clips
    runs = find_runs(args.input_root) if args.runs == "auto" else {
        os.path.basename(os.path.dirname(p)): p for p in sorted(glob.glob(os.path.join(args.runs, "*", "best.pt")))}
    vdir = GH.find_video_dir(args.input_root) if args.video_dir == "auto" else args.video_dir
    print("clips:", clips, "| runs:", list(runs), "| videos:", vdir, "| device:", device, flush=True)
    assert clips and runs, "attach gh-feats and the Job 2 output (runs/*/best.pt)"

    train_all = [c for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, "train")]
    test_ids = [c for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, "test")]
    _, val_ids = GH.train_val_split(train_all, 0.1, seed=0)
    have = {f[:-4] for f in os.listdir(clips) if f.endswith(".npz")}
    val_ids, test_ids = [c for c in val_ids if c in have], [c for c in test_ids if c in have]
    if args.limit:
        val_ids, test_ids = val_ids[:args.limit], test_ids[:args.limit]
    print(f"val {len(val_ids)} | test {len(test_ids)} clips", flush=True)
    tg = load_targets(clips, val_ids + test_ids)
    report = {"clips": {"val": len(val_ids), "test": len(test_ids)}}

    # ---- 1. frame offsets
    offs = {}
    if vdir and os.path.isdir(vdir):
        todo = val_ids + test_ids
        if args.max_offset_clips:
            todo = val_ids[:args.max_offset_clips // 4] + test_ids[:args.max_offset_clips]
        for i, cid in enumerate(todo):
            p = os.path.join(vdir, f"{GH.recording_of(cid)}_denoised.mp4")
            if os.path.exists(p):
                e = frame_offsets(p, 10 * GH.clip_index(cid))
                if e is not None:
                    offs[cid] = e
            if (i + 1) % 100 == 0:
                print(f"frame offsets {i + 1}/{len(todo)} | {(time.time() - t0) / 60:.1f} min", flush=True)
        np.savez_compressed(os.path.join(args.out, "offsets.npz"), **offs)
        if offs:
            allv = np.concatenate(list(offs.values())) * 1000
            first = np.array([v[0] for v in offs.values()]) * 1000
            report["frame_offsets_ms"] = {
                "clips": len(offs), "mean_abs": float(np.abs(allv).mean()), "p95_abs": float(np.percentile(
                    np.abs(allv), 95)), "max_abs": float(np.abs(allv).max()), "min": float(allv.min()),
                "max": float(allv.max()), "first_frame_mean": float(first.mean()),
                "clips_with_repeat": int(sum(np.any(np.diff(v) < -0.02) for v in offs.values()))}
    print("frame offsets:", report.get("frame_offsets_ms"), flush=True)

    # ---- 2. predictions
    preds = {}
    for name, path in runs.items():
        print("predicting", name, flush=True)
        preds[name] = predict_run(path, clips, val_ids + test_ids, device)

    # loudness variants (test)
    loud = {}
    tp = [(tg[c]["rms_cls"], tg[c]["rms_cont"]) for c in test_ids]
    rng = np.random.default_rng(0)
    loud["quantised GT"] = loud_variants([(g, g, c) for g, c in tp])
    loud["random"] = loud_variants([(rng.integers(0, 64, len(g)), g, c) for g, c in tp])
    loud["all silent (class 0)"] = loud_variants([(np.zeros_like(g), g, c) for g, c in tp])
    loud["always class 1"] = loud_variants([(np.ones_like(g), g, c) for g, c in tp])
    for name, pr in preds.items():
        loud[name] = loud_variants([(pr["pred"][c]["cls"], *tp[i]) for i, c in enumerate(test_ids)])
    sil = float(np.mean([np.mean(g == 0) for g, _ in tp]))
    report["loudness_variants"] = loud
    report["silent_share_test"] = sil

    # ---- 3. timing
    timing = {}
    gv = [tg[c]["gt_onsets"] for c in val_ids]
    # ceiling: our automatic audio onsets (the training targets) vs human labels
    timing["auto onsets (training targets)"] = timing_analysis(
        "auto", val_ids, test_ids, tg, {c: tg[c]["auto_onsets"] for c in val_ids + test_ids},
        {c: tg[c]["auto_onsets"] for c in val_ids + test_ids}, {})
    for name, pr in preds.items():
        cur = {c: M.onsets_from_curve(pr["pred"][c]["curve"])[0].astype(np.float64) for c in val_ids + test_ids}
        timing[f"{name} · curve"] = timing_analysis(name, val_ids, test_ids, tg, cur, cur, offs)
        if pr["pred"][test_ids[0]]["ev"] is not None:
            grid = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
            th = max(grid, key=lambda g: E.onset_scores(
                [events_np(pr["pred"][c]["ev"], g)[0] for c in val_ids], gv)["onset_f1@50ms"])
            evs = {c: events_np(pr["pred"][c]["ev"], th)[0] for c in val_ids + test_ids}
            timing[f"{name} · events"] = timing_analysis(name, val_ids, test_ids, tg, evs, evs, offs)
            timing[f"{name} · events"]["threshold"] = th
    report["timing"] = timing

    # ---- 4. decay per material (event runs), matched hits at 50 ms
    decay = {}
    if vdir and os.path.isdir(vdir):
        anns = {}
        for c in test_ids:
            tp_ = os.path.join(vdir, f"{GH.recording_of(c)}_times.txt")
            if os.path.exists(tp_):
                anns[c] = GH.clip_annotations(GH.parse_times(tp_), GH.clip_index(c))
        for name, pr in preds.items():
            if pr["pred"][test_ids[0]]["ev"] is None:
                continue
            th = timing[f"{name} · events"]["threshold"]
            bias = timing[f"{name} · events"]["bias_ms"] / 1000
            rows = []
            for c in test_ids:
                if c not in anns:
                    continue
                t, _, tau = events_np(pr["pred"][c]["ev"], th)
                g = tg[c]["gt_onsets"]
                for a, b in M.match_onsets(t - bias, g, 0.05):
                    fi = int(np.floor(g[b] * FPS))
                    lo, hi = max(0, fi - 1), min(len(tg[c]["ev_y"]), fi + 2)
                    pos = [j for j in range(lo, hi) if tg[c]["ev_y"][j] > 0.5]
                    tau_t = float(np.exp(tg[c]["ev_logtau"][pos[0]])) if pos else np.nan
                    rows.append((anns[c]["materials"][b], anns[c]["actions"][b], float(tau[a]), tau_t))
            per = {}
            for m, a, tp1, tt in rows:
                per.setdefault(m, []).append((tp1, tt))
            tab = {m: {"n": len(v), "pred_tau_ms": float(np.median([x[0] for x in v]) * 1000),
                       "target_tau_ms": float(np.nanmedian([x[1] for x in v]) * 1000)}
                   for m, v in per.items() if len(v) >= 10}
            ok = np.array([(x[2], x[3]) for x in rows if not np.isnan(x[3])])
            from scipy.stats import spearmanr
            rho = float(spearmanr(ok[:, 0], ok[:, 1]).correlation) if len(ok) > 10 else float("nan")
            decay[name] = {"per_material": tab, "spearman_pred_vs_target": rho, "n_hits": len(rows)}
    report["decay"] = decay

    # ---- figures
    try:
        figures(report, offs, args.out)
    except Exception as ex:                              # figures are a bonus; never fail the job
        print("figures failed:", ex)

    # ---- write
    slim = json.loads(json.dumps(report, default=float))
    for v in slim.get("timing", {}).values():
        v.pop("_signed_err_ms", None)
        v.pop("_signed_err_corrected_ms", None)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(slim, f, indent=1)
    md = write_md(slim, runs, preds)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {args.out}")


def write_md(r, runs, preds):
    s = "# Job 3 diagnostics\n\n"
    s += f"Clips: val {r['clips']['val']}, test {r['clips']['test']}. Silent share of test target steps: " \
         f"{r.get('silent_share_test', float('nan')):.3f}\n\n"
    fo = r.get("frame_offsets_ms")
    if fo:
        s += "## 1. Frame-time offsets (shown picture time − assumed time)\n\n"
        s += md_table(["clips", "mean |offset| ms", "95% |offset| ms", "max |offset| ms", "range ms",
                       "first frame mean ms", "clips with a repeated frame"],
                      [[fo["clips"], f"{fo['mean_abs']:.1f}", f"{fo['p95_abs']:.1f}", f"{fo['max_abs']:.1f}",
                        f"{fo['min']:.1f} … {fo['max']:.1f}", f"{fo['first_frame_mean']:.1f}",
                        fo["clips_with_repeat"]]]) + "\n"
    s += "## 2. Loudness scores under each scoring variant (test)\n\n"
    s += "Published Video-Foley rows: random 0.299 / 7.7 / 16.5 / 24.8 %, quantised GT 0.018, " \
         "Video2RMS 0.080 / 16.5 / 36.1 / 50.6 %.\n\n"
    lv = r["loudness_variants"]
    for var in next(iter(lv.values())):
        s += f"**{var}**\n\n"
        s += md_table(["model", "E-L1", "±1 dB", "±3 dB", "±6 dB"],
                      [[m, f"{v[var]['e_l1']:.4f}", f"{v[var]['acc_1db'] * 100:.1f}",
                        f"{v[var]['acc_3db'] * 100:.1f}", f"{v[var]['acc_6db'] * 100:.1f}"] for m, v in lv.items()])
        s += "\n"
    s += "## 3. Timing against human hit labels (test; threshold and bias chosen on val)\n\n"
    rows = []
    for k, v in r["timing"].items():
        t = v["test"]
        rows.append([k, f3(t.get("onset_f1@10ms")), f3(t.get("onset_f1@25ms")), f3(t.get("onset_f1@50ms")),
                     f"{t.get('onset_med_err_ms', float('nan')):.1f}", f"{v['bias_ms']:+.1f}"])
    s += md_table(["source", "F1@10", "F1@25", "F1@50", "median ms", "bias ms"], rows) + "\n"
    s += "**With exact frame-time correction** (offsets above added to predicted times; bias refit on val; " \
         "'minus' = opposite sign, as a check):\n\n"
    rows = []
    for k, v in r["timing"].items():
        for lab in ("plus", "minus"):
            t = v.get(f"frame_time_corrected_{lab}")
            if t:
                rows.append([f"{k} ({lab})", f3(t.get("onset_f1@10ms")), f3(t.get("onset_f1@25ms")),
                             f3(t.get("onset_f1@50ms")), f"{t.get('onset_med_err_ms', float('nan')):.1f}"])
    s += md_table(["source", "F1@10", "F1@25", "F1@50", "median ms"], rows) + "\n"
    s += "**Where the errors come from** (matched hits within 100 ms):\n\n"
    rows = []
    for k, v in r["timing"].items():
        fe, inside, pcb, orc = v.get("frame_error_share"), v.get("inside_frame_mae_ms"), \
            v.get("per_clip_bias_ms"), v.get("oracle_per_clip_bias")
        if fe:
            rows.append([k, f"{fe['same frame'] * 100:.0f}%", f"{fe['off by 1'] * 100:.0f}%",
                         f"{fe['off by 2+'] * 100:.0f}%",
                         f"{inside['model']:.1f} / {inside['frame-centre guess']:.1f}" if inside else "–",
                         f"{pcb['std']:.1f}", f3(orc.get("onset_f1@10ms")) if orc else "–"])
    s += md_table(["source", "same frame", "off by 1", "off by 2+", "inside-frame MAE ms (model / centre guess)",
                   "per-clip bias std ms", "F1@10 if per-clip bias removed"], rows) + "\n"
    if r.get("decay"):
        s += "## 4. Decay time per material (matched test hits)\n\n"
        for name, d in r["decay"].items():
            s += f"**{name}**: Spearman(predicted τ, target τ) = {d['spearman_pred_vs_target']:.2f} over " \
                 f"{d['n_hits']} hits\n\n"
            tab = sorted(d["per_material"].items(), key=lambda kv: -kv[1]["target_tau_ms"])
            s += md_table(["material", "hits", "predicted τ ms (median)", "target τ ms (median)"],
                          [[m, v["n"], f"{v['pred_tau_ms']:.0f}", f"{v['target_tau_ms']:.0f}"] for m, v in tab])
            s += "\n"
    s += "## Runs\n\n" + md_table(["run", "best epoch", "weights"], [[n, preds[n]["epoch"], f"{preds[n]['params']:,}"]
                                                                   for n in runs]) + "\n"
    return s


def figures(report, offs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if offs:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
        allv = np.concatenate(list(offs.values())) * 1000
        axs[0].hist(allv, bins=60, color="#2a78d6")
        axs[0].set_xlabel("shown picture time − assumed time (ms)")
        axs[0].set_title("Frame-time offset, all val/test frames", loc="left", fontsize=9)
        for v in list(offs.values())[:8]:
            axs[1].plot(np.arange(len(v)) / FPS, v * 1000, lw=1)
        axs[1].set_xlabel("time in clip (s)")
        axs[1].set_ylabel("offset (ms)")
        axs[1].set_title("Offset along 8 example clips", loc="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "frame_offsets.png"), dpi=150)
        plt.close(fig)
    tm = report.get("timing", {})
    ev = [k for k in tm if k.endswith("· events")]
    if ev:
        k = ev[0]
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        bins = np.arange(-100, 101, 4)
        ax.hist(tm[k].get("_signed_err_ms", []), bins=bins, alpha=0.6, color="#2a78d6", label="as trained")
        ax.hist(tm[k].get("_signed_err_corrected_ms", []), bins=bins, alpha=0.6, color="#eb6834",
                label="with frame-time correction")
        for x in (-33.3, 33.3):
            ax.axvline(x, color="#8a8984", lw=0.8, ls="--")
        ax.set_xlabel("predicted − true hit time (ms); dashed = ±1 frame")
        ax.set_title(k, loc="left", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "timing_errors.png"), dpi=150)
        plt.close(fig)
    for name, d in report.get("decay", {}).items():
        tab = sorted(d["per_material"].items(), key=lambda kv: kv[1]["target_tau_ms"])
        if not tab:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(tab) + 1))
        y = np.arange(len(tab))
        ax.barh(y - 0.2, [v["target_tau_ms"] for _, v in tab], 0.4, color="#8a8984", label="from audio (target)")
        ax.barh(y + 0.2, [v["pred_tau_ms"] for _, v in tab], 0.4, color="#2a78d6", label="predicted from video")
        ax.set_yticks(y)
        ax.set_yticklabels([m for m, _ in tab])
        ax.set_xlabel("median decay time τ (ms)")
        ax.legend(fontsize=8)
        ax.set_title(f"Decay per material · {name}", loc="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"decay_{name}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
