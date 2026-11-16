"""Build the inputs of Job 5 (audio generation through Video-Foley's RMS-ControlNet).

Every generation is one item: a 1250-step loudness class sequence (Video-Foley's format), a
text prompt (built from the hit labels exactly like Video-Foley's text-prompt mode) and a seed.
The seed depends only on the clip, so all conditions of a clip start from the same noise and
differ only in the loudness curve.

Conditions on the same test clips:
  gt    quantised ground-truth loudness (ceiling)
  ours  ImpactFormer (main model, seed 0)
  vf    Video-Foley's released Video2RMS through their own pipeline (Job 4)
Editing items (subset): the envelope rendered from our predicted events, then one event
removed / moved 150 ms later / with 4x longer decay.

    python tools/make_job5_inputs.py            # writes kaggle/job5_items.npz
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import analyze_runs as A  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore.data.greatest_hits import recording_of  # noqa: E402

SHIFT_S, DECAY_X = 0.15, 4.0


def text_prompt(times_dir, clip_id, length=10,
                template="a person {action} {material} with a wooden stick."):
    """Video-Foley's VideoAnnotation.get_text_prompt, same rules and template."""
    video, index = clip_id.rsplit("_", 1)
    start, end = int(index) * length, (int(index) + 1) * length
    hits = {}
    with open(os.path.join(times_dir, video + "_times.txt")) as f:
        for line in f:
            t, material, action, _ = line.split()
            t = float(t)
            if start <= t < end:
                hits[t - start] = (material, action)
    parts = [template.format(material=m, action=a) for _, (m, a) in sorted(hits.items())
             if m is not None and a is not None]
    if not parts:
        parts = [template.format(material="something", action="hit")]
    s = " After that, ".join(parts)
    return s[0].upper() + s[1:]


def render_events(ev, n=R.N_RMS, attack=0.004):
    """Linear RMS envelope (1250 steps) from events [(t, amp, tau)], as EnvelopeRenderer (p = 1)."""
    t_rms = R.rms_frame_times(n)
    E2 = np.zeros(n)
    for t0, a, tau in ev:
        u = t_rms - t0
        e = a / (1 + np.exp(-np.clip(u / attack, -60, 60))) * np.exp(-np.maximum(u, 0) / max(tau, 0.005))
        E2 += e ** 2
    E = np.sqrt(E2 + 1e-10)
    k = R.filtfilt_kernel(n)
    K = len(k)
    Ef = np.convolve(np.pad(E, (K // 2, K // 2), mode="reflect"), k[::-1], mode="valid")[:n]
    return np.clip(Ef, 0, None)


def to_cls(rms_lin):
    return R.discretize(np.asarray(rms_lin, np.float32)).numpy().astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default=os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_novote_s0"))
    ap.add_argument("--vf", default=os.path.join(ROOT, "results/job2b/results_vf/runs/vf_released"))
    ap.add_argument("--times_dir", default=os.path.join(ROOT, "Dataset/dataset-20gb/vis-data-256"))
    ap.add_argument("--n_clips", type=int, default=240)
    ap.add_argument("--n_edit", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(ROOT, "kaggle/job5_items.npz"))
    a = ap.parse_args()

    ours, vf = A.load_preds(os.path.join(a.ours, "preds_test.npz")), A.load_preds(os.path.join(a.vf, "preds_test.npz"))
    th, bias = A.choose_events(A.load_preds(os.path.join(a.ours, "preds_val.npz")))
    vf_idx = {str(c): i for i, c in enumerate(vf["ids"])}
    common = [i for i, c in enumerate(ours["ids"]) if str(c) in vf_idx]
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(common, min(a.n_clips, len(common)), replace=False).tolist())
    assert all((ours["gt_cls"][i] == vf["gt_cls"][vf_idx[str(ours["ids"][i])]]).mean() > 0.99 for i in pick[:20]), \
        "ours and vf_released disagree on the ground truth: clip order or data differ"

    items = []   # (name, clip_id, cond, prompt, cls, seed)
    edit_meta = []
    for i in pick:
        cid = str(ours["ids"][i])
        seed = 1000 + int(i)
        prompt = text_prompt(a.times_dir, cid)
        items.append((f"gt/{cid}", cid, "gt", prompt, ours["gt_cls"][i].astype(np.int8), seed))
        items.append((f"ours/{cid}", cid, "ours", prompt, ours["pred_cls"][i].astype(np.int8), seed))
        items.append((f"vf/{cid}", cid, "vf", prompt, vf["pred_cls"][vf_idx[cid]].astype(np.int8), seed))

    # editing subset: one isolated, confident event per clip
    n_edit = 0
    for i in pick:
        if n_edit >= a.n_edit:
            break
        k = ours["ev_list"][i]
        k = k[ours["ev_p"][k] >= th]
        ev = [(float(ours["ev_t"][j]) - bias, float(ours["ev_amp"][j]), float(ours["ev_tau"][j]), float(ours["ev_p"][j]))
              for j in k]
        if len(ev) < 2:
            continue
        ts = np.array([e[0] for e in ev])
        ok = []
        for j, (t, amp, tau, p) in enumerate(ev):
            others = np.delete(ts, j)
            if 1.5 <= t <= 8.0 and np.all(np.abs(others - t) > 0.35) and np.all(np.abs(others - (t + SHIFT_S)) > 0.35):
                ok.append((p, j))
        if not ok:
            continue
        j = max(ok)[1]
        cid = str(ours["ids"][i])
        seed = 1000 + int(i)
        prompt = text_prompt(a.times_dir, cid)
        base = [(t, amp, tau) for t, amp, tau, _ in ev]
        t, amp, tau = base[j]
        variants = {
            "base": base,
            "remove": base[:j] + base[j + 1:],
            "shift": base[:j] + [(t + SHIFT_S, amp, tau)] + base[j + 1:],
            "decay": base[:j] + [(t, amp, tau * DECAY_X)] + base[j + 1:],
        }
        for v, evs in variants.items():
            items.append((f"edit_{v}/{cid}", cid, f"edit_{v}", prompt, to_cls(render_events(evs)), seed))
        edit_meta.append((cid, t, amp, tau))
        n_edit += 1

    np.savez_compressed(
        a.out,
        name=np.array([x[0] for x in items]), clip=np.array([x[1] for x in items]),
        cond=np.array([x[2] for x in items]), prompt=np.array([x[3] for x in items]),
        cls=np.stack([x[4] for x in items]), seed=np.array([x[5] for x in items], np.int64),
        edit_clip=np.array([m[0] for m in edit_meta]), edit_t=np.array([m[1] for m in edit_meta]),
        edit_amp=np.array([m[2] for m in edit_meta]), edit_tau=np.array([m[3] for m in edit_meta]),
        shift_s=SHIFT_S, decay_x=DECAY_X, event_threshold=th)
    conds = {}
    for x in items:
        conds[x[2]] = conds.get(x[2], 0) + 1
    print(f"{len(items)} items {conds}; {len({recording_of(x[1]) for x in items})} recordings -> {a.out}")
    print("example prompt:", items[0][3][:160])


if __name__ == "__main__":
    main()
