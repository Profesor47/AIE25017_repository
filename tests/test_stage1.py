import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from foleyscore import decode as D  # noqa: E402
from foleyscore import losses as L  # noqa: E402
from foleyscore import metrics as M  # noqa: E402
from foleyscore import rms as R  # noqa: E402
from foleyscore import targets as T  # noqa: E402
from foleyscore.models import ImpactFormer, EnvelopeRenderer, ReWaSLike, Video2RMS, Video2RMSStreams  # noqa: E402
from foleyscore import streams as S  # noqa: E402
import synth  # noqa: E402

CKPT = os.path.join(ROOT, "video-foley-assets", "cktp", "checkpoint_000500_Video2RMS.pt")


# ------------------------------------------------------------------ RMS / bins

def test_rms_frame_count_and_value():
    wav = np.random.default_rng(0).standard_normal(R.N_SAMPLES).astype(np.float32) * 0.1
    r = R.frame_rms(wav)
    assert r.shape == (R.N_RMS,)
    # direct check of frame 100: samples [128*100-192, +512) of the original
    s = 128 * 100 - 192
    np.testing.assert_allclose(r[100], np.sqrt(np.mean(wav[s:s + 512] ** 2)), rtol=1e-5)
    assert R.rms_target(wav).shape == (R.N_RMS,)


def test_bins_and_discretize():
    bins = R.get_mu_bins()
    assert bins.shape == (64,)
    assert abs(float(bins[0]) - 0.01) < 1e-6 and abs(float(bins[-1]) - 1.0) < 1e-6
    assert torch.all(bins[1:] > bins[:-1])
    cls = R.discretize(torch.tensor([0.0, 0.009, 0.01, 0.5, 1.0, 2.0]))
    assert cls.tolist()[:3] == [0, 0, 1] and cls[-1] == 63
    # undiscretize: class 0 -> 0.0, class c -> edge c
    u = R.undiscretize(torch.tensor([0, 1, 63]))
    assert float(u[0]) == 0.0 and abs(float(u[1]) - float(bins[1])) < 1e-7


def test_filtfilt_kernel_matches_filter_in_interior():
    x = np.abs(np.random.default_rng(1).standard_normal(R.N_RMS))
    k = R.filtfilt_kernel()
    y_ref = R.zero_phase_filter(x)
    y_conv = np.convolve(x, k, mode="same")
    m = len(k)
    np.testing.assert_allclose(y_conv[m:-m], y_ref[m:-m], atol=1e-5)


# ------------------------------------------------------------------ loss

def test_ce_gls_targets_match_video_foley():
    ce = L.CEGaussianSmoothed(64, 2)
    tg = ce.smoothed_targets(torch.tensor([[0, 5, 1]]))[0]
    d = [np.exp(-(2 ** k) / 4) for k in range(3)]
    assert tg[0].tolist() == [1.0] + [0.0] * 63                   # silence: no smoothing
    np.testing.assert_allclose(tg[1, 3:8].numpy(), [d[2], d[1], 1.0, d[1], d[2]], rtol=1e-6)
    assert tg[2, 0] == 0.0 and tg[2, 1] == 1.0                    # never spills into class 0
    logits = torch.randn(2, 64, 10, requires_grad=True)
    loss = ce(logits, torch.randint(0, 64, (2, 10)))
    loss.backward()
    assert torch.isfinite(loss)


# ------------------------------------------------------------------ metrics

def test_metrics_perfect_and_drop_rule():
    wav = synth.synth_audio([1.0, 4.0], [0.3, 0.2], [0.1, 0.05])
    cont = R.rms_target(wav)
    cls = R.discretize(cont)
    m = M.clip_rms_metrics(cls, cls, cont)
    assert m["acc_1db"] == 1.0 and m["e_l1"] < 0.02
    # all-silent prediction on all-silent target -> clip dropped
    assert M.clip_rms_metrics(torch.zeros(10), torch.zeros(10), torch.zeros(10)) is None


def test_onset_matching():
    meter = M.OnsetMeter()
    meter.add([1.00, 2.03, 5.0], [1.01, 2.0, 3.0])
    r = meter.result()
    assert abs(r["onset_r@25ms"] - 1 / 3) < 1e-6 and abs(r["onset_r@50ms"] - 2 / 3) < 1e-6


# ------------------------------------------------------------------ targets

def test_event_targets_recover_hits():
    onsets = np.array([0.73, 2.415, 5.002, 7.6])
    taus = np.array([0.03, 0.08, 0.2, 0.05])
    wav = synth.synth_audio(onsets, [0.3, 0.2, 0.4, 0.1], taus, seed=3)
    det = T.detect_onsets(wav)
    m = M.match_onsets(det, onsets, 0.02)
    assert len(m) == len(onsets), (det, onsets)
    err = np.abs(det[m[:, 0]] - onsets[m[:, 1]])
    assert err.max() < 0.012, err
    ev = T.event_targets(wav)
    assert ev.y.sum() == len(onsets)
    i = int(np.floor(2.415 * 30))
    assert ev.y[i] == 1 and abs(ev.offset[i] - (2.415 * 30 - i)) < 0.35
    # decay estimate in the right range (noise bursts, so loose)
    assert 0.04 < np.exp(ev.log_tau[i]) < 0.2


def test_renderer_reproduces_target_from_true_events():
    onsets = np.array([1.0, 3.3, 6.05])
    amps, taus = np.array([0.3, 0.15, 0.25]), np.array([0.05, 0.1, 0.2])
    wav = synth.synth_audio(onsets, amps, taus, seed=5)
    ev = T.event_targets(wav)
    rend = EnvelopeRenderer()
    f = lambda a: torch.tensor(a)[None]
    out = rend(f(ev.y), f(ev.offset), f(ev.amp_mu), f(ev.log_tau))[0]
    tgt = R.mu_law(torch.tensor(R.rms_target(wav)))
    err = torch.abs(out - tgt).mean().item()
    assert err < 0.08, err


# ------------------------------------------------------------------ models

def test_envformer_shapes_and_grad():
    model = ImpactFormer({"sync": 768, "dino": 400, "fdiff": 64}, d=64, n_layers=2, heads=4)
    rng = np.random.default_rng(0)
    feats = {k: torch.tensor(v[None].astype(np.float32)).repeat(2, 1, 1)
             for k, v in synth.synth_features([1.0, 2.0], rng).items()}
    out = model(feats)
    assert out["logits"].shape == (2, 64, 1250)
    assert out["ev_logit"].shape == (2, 300) and out["env_mu"].shape == (2, 1250)
    out["logits"].mean().backward()
    ev = model.events(out, thresh=0.0)
    assert len(ev) == 2


def test_vote_targets_and_merge():
    T_ = 30
    ev_y, ev_off = torch.zeros(1, T_), torch.zeros(1, T_)
    ev_y[0, 10], ev_off[0, 10] = 1, 0.3          # onset at 10.3 frames
    ev_y[0, 14], ev_off[0, 14] = 1, 0.8          # onset at 14.8 frames
    r, valid = L.vote_targets(ev_y, ev_off, K=3)
    assert valid[0, 5] == 0 and valid[0, 7] == 1 and valid[0, 18] == 0
    assert abs(r[0, 12] + 1.7) < 1e-5 and abs(r[0, 13] - 1.8) < 1e-5 and abs(r[0, 10] - 0.3) < 1e-5
    model = ImpactFormer({"fdiff": 64}, d=32, n_layers=1, heads=2, use_votes=True, vote_k=3)
    # perfect, confident votes -> merged position equals the true onset on its frame
    torch.manual_seed(0)
    noisy = r + 0.05 * torch.randn_like(r) * valid
    logit = torch.where(valid > 0, torch.tensor(6.0), torch.tensor(-6.0))
    noisy.requires_grad_(True)
    m = model.aggregate_votes(noisy, logit, torch.full_like(r, 0.1))
    assert abs(float(m[0, 10]) - 0.3) < 0.05 and abs(float(m[0, 14]) - 0.8) < 0.05
    m[0, 10].backward()
    assert noisy.grad[0, 8].abs() > 0               # neighbours' votes get gradient
    out = model({"fdiff": torch.randn(2, 300, 64)})
    assert {"vote_logit", "vote_b", "ev_t"} <= set(out) and out["ev_t"].shape == (2, 300)
    batch = {"ev_y": torch.zeros(2, 300), "ev_off": torch.zeros(2, 300)}
    batch["ev_y"][:, 50] = 1
    vl = L.vote_loss(out, batch, 3)
    assert all(torch.isfinite(v) for v in vl.values())


def test_video2rms_streams_and_released_ckpt():
    m = Video2RMSStreams({"fdiff": 64, "sync": 768})
    out = m({"fdiff": torch.randn(1, 300, 64), "sync": torch.randn(1, 124, 768)})
    assert out["logits"].shape == (1, 64, 1250)
    if not os.path.exists(CKPT):
        pytest.skip("released checkpoint not present")
    rel = Video2RMS.load_released(CKPT).eval()
    with torch.no_grad():
        o = rel(torch.randn(1, 300, 2048))["logits"]
    assert o.shape == (1, 64, 1250)


def test_viterbi_removes_jitter():
    logits = torch.full((1, 64, 50), -5.0)
    logits[0, 30, :] = 0.0
    logits[0, 10, 25] = 0.5          # one-frame spike
    assert D.argmax(logits)[0, 25] == 10
    assert D.viterbi(logits, jump_penalty=3.0)[0, 25] == 30


# ------------------------------------------------------------------ end-to-end

def test_training_smoke(tmp_path):
    from foleyscore import train_stage1
    data, lists, out = tmp_path / "clips", tmp_path / "lists", tmp_path / "run"
    data.mkdir(), lists.mkdir()
    ids = {"train": [f"rec{r:02d}_{k}" for r in range(10) for k in range(2)],
           "test": [f"tst{r:02d}_0" for r in range(4)]}
    seed = 0
    for split, cids in ids.items():
        (lists / f"synth_{split}.txt").write_text("\n".join(cids))
        for c in cids:
            synth.write_clip(str(data / f"{c}.npz"), seed)
            seed += 1
    cfg = os.path.join(ROOT, "configs", "stage1_envformer.yaml")
    sys.argv = ["train", "--config", cfg, "--data_root", str(data), "--out", str(out), "--list_dir", str(lists),
                "train.epochs=4", "train.eval_every=2", "train.batch_size=8", "train.workers=0",
                "model.args.d=64", "model.args.n_layers=2", "model.args.heads=4", "data.val_frac=0.2"]
    train_stage1.main()
    res = json.loads((out / "results.json").read_text())
    assert "test_argmax" in res and "test_onsets_event" in res
    log = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]
    assert log[-1]["train_total"] < log[0]["train_total"]


# ------------------------------------------------------------------ data v2: true frame times

def test_event_targets_on_native_frame_times():
    onsets = np.array([0.73, 2.415, 5.002])
    wav = synth.synth_audio(onsets, [0.3, 0.2, 0.4], [0.03, 0.08, 0.2], seed=3)
    period = 1001 / 30000
    vid_t = 0.021 + np.arange(300) * period                 # first frame 21 ms into the clip
    ev = T.event_targets(wav, frame_t=vid_t)
    for t in ev.onset_times:
        j = int(np.searchsorted(vid_t, t, side="right")) - 1
        assert ev.y[j] == 1
        assert abs(vid_t[j] + ev.offset[j] * period - t) < 1e-4      # exact reconstruction
    # an onset before the first frame is not assigned
    ev2 = T.event_targets(wav, onsets=np.array([0.01, 1.0], np.float32), frame_t=vid_t)
    assert ev2.y.sum() == 1


def test_native_times_match_fixed_when_grid_is_exact():
    """With vid_t = i/30 and the old sync times, the v2 path must equal the v1 path."""
    torch.manual_seed(0)
    model = ImpactFormer({"sync": 768, "dino": 400}, d=32, n_layers=1, heads=2, stream_dropout=0.0).eval()
    feats = {"sync": torch.randn(2, 124, 768), "dino": torch.randn(2, 300, 400)}
    import foleyscore.models.envformer as EF
    old = EF.NATIVE_PERIOD
    EF.NATIVE_PERIOD = 1 / 30                               # exact 30 fps grid for this check
    try:
        with torch.no_grad():
            a = model(feats)
            b = model({**feats, "vid_t": torch.tensor(S.frame_times()).float()[None].repeat(2, 1),
                       "sync_t": torch.tensor(S.sync_times()).float()[None].repeat(2, 1)})
    finally:
        EF.NATIVE_PERIOD = old
    for k in ("logits", "env_mu", "ev_logit"):
        assert torch.allclose(a[k], b[k], atol=1e-4), k


def test_renderer_uses_true_frame_times():
    rend = EnvelopeRenderer()
    p = torch.zeros(1, 300)
    p[0, 60] = 1.0
    off, amp, lt = torch.full((1, 300), 0.5), torch.full((1, 300), 0.6), torch.full((1, 300), -3.0)
    e0 = rend(p, off, amp, lt)[0]
    shift = 0.024                                           # frames really shown 24 ms later
    vid_t = torch.tensor(S.frame_times()).float()[None] + shift
    e1 = rend(p, off, amp, lt, vid_t, 1 / 30)[0]
    t = torch.tensor(R.rms_frame_times())
    rise = lambda e: float(t[int(torch.argmax(torch.diff(e)))])
    assert abs((rise(e1) - rise(e0)) - shift) < 0.009        # one RMS hop = 8 ms


def test_envformer_v2_and_frame_level_baseline():
    rng = np.random.default_rng(1)
    tm = synth.native_times(rng)
    f = {k: torch.tensor(v[None].astype(np.float32)).repeat(2, 1, 1)
         for k, v in synth.synth_features([1.0, 2.0], rng, times=tm).items()}
    f.update({k: torch.tensor(v[None]).float().repeat(2, 1) for k, v in tm.items()})
    for kw in ({}, {"use_votes": True}, {"use_offset": False}):
        model = ImpactFormer({"sync": 768, "dino": 400, "fdiff": 64}, d=32, n_layers=1, heads=2, **kw)
        out = model(f)
        assert out["logits"].shape == (2, 64, 1250) and "frame_t" in out
        out["logits"].mean().backward()
        ev = model.events(out, thresh=0.0)
        if kw.get("use_offset") is False:                  # events sit at frame centres
            fr = np.array([e[0] for e in ev[0]])
            ph = ((fr - tm["vid_t"][0]) * 30000 / 1001) % 1.0
            assert np.allclose(ph, 0.5, atol=1e-3)
            batch = {"ev_soft": torch.zeros(2, 300), "ev_y": torch.zeros(2, 300), "ev_off": torch.zeros(2, 300),
                     "ev_amp": torch.zeros(2, 300), "ev_logtau": torch.zeros(2, 300)}
            assert torch.isfinite(L.event_loss(out, batch)["ev_reg"])
    v = Video2RMSStreams({"fdiff": 64, "sync": 768})
    assert v({k: f[k] for k in ("fdiff", "sync", "vid_t", "sync_t")})["logits"].shape == (2, 64, 1250)


def test_rewas_baseline():
    m = ReWaSLike({"sync": 768}, d=32, n_layers=2, heads=2)
    out = m({"sync": torch.randn(2, 124, 768)})
    assert out["logits"].shape == (2, 64, 1250) and out["reg_mu"].shape == (2, 1250)
    # argmax of the peaked logits = bin nearest to the regressed value
    bins = R.bin_values_mu(64)
    near = torch.argmin((bins[None, :, None] - out["reg_mu"][:, None]).abs(), dim=1)
    assert torch.equal(out["logits"].argmax(1), near)
    tm = synth.native_times(np.random.default_rng(0))
    o2 = m({"sync": torch.randn(1, 124, 768), "vid_t": torch.tensor(tm["vid_t"]).float()[None],
            "sync_t": torch.tensor(tm["sync_t"]).float()[None]})
    assert o2["reg_mu"].shape == (1, 1250)


def test_active_step_metric_closes_loophole():
    gt = torch.zeros(1000, dtype=torch.long)
    gt[:250] = 30                                           # 75% silent
    cont = R.undiscretize(gt)
    always1 = torch.ones(1000, dtype=torch.long)
    both = M.clip_rms_metrics(always1, gt, cont, drop="both")["acc_1db"]
    act = M.clip_rms_metrics(always1, gt, cont, drop="target")["acc_1db"]
    assert both > 0.7 and act == 0.0


@pytest.mark.parametrize("cfg_name,resync", [("stage1_envformer.yaml", False), ("stage1_rewas.yaml", False),
                                            ("stage1_envformer.yaml", True)])
def test_training_smoke_v2(tmp_path, cfg_name, resync):
    from foleyscore import train_stage1
    data, lists, out = tmp_path / "clips", tmp_path / "lists", tmp_path / "run"
    data.mkdir(), lists.mkdir()
    ids = {"train": [f"rec{r:02d}_{k}" for r in range(8) for k in range(2)],
           "test": [f"tst{r:02d}_0" for r in range(3)]}
    seed = 100
    for split, cids in ids.items():
        (lists / f"synth_{split}.txt").write_text("\n".join(cids))
        for c in cids:
            synth.write_clip(str(data / f"{c}.npz"), seed, native=True)
            seed += 1
    cfg = os.path.join(ROOT, "configs", cfg_name)
    rs = []
    if resync:
        (tmp_path / "rs.json").write_text(json.dumps({"delta_ms": {f"rec{r:02d}": 15.0 - 4 * r for r in range(8)}}))
        rs = [f"data.resync={(tmp_path / 'rs.json').as_posix()}"]
    small = ["model.args.d=32", "model.args.heads=2"] + (["model.args.n_layers=1"] if "envformer" in cfg_name else [])
    sys.argv = ["train", "--config", cfg, "--data_root", str(data), "--out", str(out), "--list_dir", str(lists),
                "train.epochs=2", "train.eval_every=1", "train.batch_size=8", "train.workers=0",
                "data.val_frac=0.25", *small, *rs]
    train_stage1.main()
    res = json.loads((out / "results.json").read_text())
    assert "test_argmax_active" in res
    z = np.load(out / "preds_test.npz")
    assert z["pred_cls"].shape == (3, 1250) and "vid_t" in z.files and len(z["gt_onsets"]) > 0
    assert len(z["materials"]) == 3


# ------------------------------------------------------------------ re-synced training (timing audit)

def test_shift_targets_equals_delayed_audio():
    onsets = np.array([1.0123, 3.5071, 6.2222])
    wav = synth.synth_audio(onsets, [0.3, 0.2, 0.4], [0.03, 0.08, 0.2], seed=5)
    period = 1001 / 30000
    vid_t = 0.0137 + np.arange(300) * period
    delta = 0.017                                              # 272 samples at 16 kHz
    a = T.all_targets(wav, onsets=onsets, frame_t=vid_t)
    a["vid_t"] = vid_t.astype(np.float32)
    b = T.shift_targets(a, delta)
    late = np.concatenate([np.zeros(272, np.float32), wav[:-272]])
    ref = T.all_targets(late, onsets=onsets + delta, frame_t=vid_t)
    i = np.nonzero(b["ev_y"])[0]
    assert np.array_equal(i, np.nonzero(ref["ev_y"])[0])
    assert np.abs(vid_t[i] + b["ev_off"][i] * period - (onsets + delta)).max() < 1e-4
    assert np.abs(b["ev_logtau"][i] - a["ev_logtau"][np.nonzero(a["ev_y"])[0]]).max() == 0   # decay kept
    assert np.abs(b["rms_cont"] - ref["rms_cont"]).max() < 0.03
    assert (b["rms_cls"] != ref["rms_cls"]).mean() < 0.02
    assert np.abs(T.shift_targets(a, 0.0)["rms_cont"] - a["rms_cont"]).max() < 1e-6


def test_resync_only_shifts_listed_training_recordings(tmp_path):
    from foleyscore.data.dataset import ClipFeatureDataset, load_resync
    for c in ("recA_0", "recB_0"):
        synth.write_clip(str(tmp_path / f"{c}.npz"), 7, native=True)
    js = tmp_path / "rs.json"
    js.write_text(json.dumps({"delta_ms": {"recA": 20.0}}))
    rs = load_resync(str(js))
    assert rs == {"recA": 0.02}
    plain = ClipFeatureDataset(str(tmp_path), ["recA_0", "recB_0"], ["sync"])
    moved = ClipFeatureDataset(str(tmp_path), ["recA_0", "recB_0"], ["sync"], resync=rs)
    p, m = plain[0], moved[0]
    tp = p["vid_t"][p["ev_y"] > 0.5] + p["ev_off"][p["ev_y"] > 0.5] * (1001 / 30000)
    tm = m["vid_t"][m["ev_y"] > 0.5] + m["ev_off"][m["ev_y"] > 0.5] * (1001 / 30000)
    k = min(len(tp), len(tm))
    assert k > 0 and torch.allclose(tm[:k] - tp[:k], torch.full((k,), 0.02), atol=1e-4)
    assert torch.equal(plain[1]["ev_y"], moved[1]["ev_y"])                     # recB not listed
    assert torch.equal(p["sync"], m["sync"])                                    # features untouched
    shipped = load_resync(True)
    assert len(shipped) > 500 and max(abs(v) for v in shipped.values()) < 0.07
    from foleyscore.data import greatest_hits as GH
    test_recs = {GH.recording_of(c) for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, "test")}
    assert not (set(shipped) & test_recs)                                       # never a test recording


def test_kshot_calibration_uses_other_clips_only():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    A = pytest.importorskip("analyze_runs")   # local analysis tool, not in the Kaggle code zip
    rng = np.random.default_rng(0)
    gl, pl, recs = [], [], []
    for r in range(6):
        off = rng.normal(0, 0.02)
        for c in range(3):
            g = np.sort(rng.uniform(0.5, 9.5, 8))
            gl.append(g), pl.append(g + off + rng.normal(0, 0.002, 8)), recs.append(f"r{r}")
    recs = np.array(recs)
    st = A.clip_timing_stats(pl, gl)
    raw = A.corpus_f1(pl, gl, 0.01)
    cal, n = A.loco_lists(pl, st["errs"], recs)
    assert n == len(pl) and A.corpus_f1(cal, gl, 0.01) > max(raw + 0.2, 0.9)
    cal1, _ = A.loco_lists(pl, st["errs"], recs, k=1)
    assert A.corpus_f1(cal1, gl, 0.01) > raw
    # changing the scored clip's own labels does not change its calibration
    e2 = st["errs"].copy()
    e2[e2[:, 0] == 0, 1] += 0.5
    assert np.allclose(A.loco_lists(pl, e2, recs)[0][0], cal[0])
