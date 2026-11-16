"""Shared training / evaluation logic for Stage 1."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from . import decode as D
from . import rms as R
from . import losses as L
from . import metrics as M
from .models import ImpactFormer, ReWaSLike, Video2RMS, Video2RMSStreams

STREAM_DIMS = {"sync": 768, "dino": 400, "fdiff": 64, "clip": 1024, "tsn": 2048}


def build_model(cfg: dict) -> torch.nn.Module:
    m = cfg["model"]
    streams = {s: STREAM_DIMS[s] for s in cfg["data"]["streams"]}
    if m["type"] == "video2rms":
        return Video2RMSStreams(streams, relu_logits=m.get("relu_logits", True))
    if m["type"] in ("impactformer", "envformer"):  # "envformer": working name in older configs
        return ImpactFormer(streams, **m.get("args", {}))
    if m["type"] == "rewas":
        return ReWaSLike(streams, **m.get("args", {}))
    raise ValueError(m["type"])


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


TIME_KEYS = ("vid_t", "sync_t")        # data v2: true times of frames / Synchformer tokens


def feats_of(batch: dict, streams, use_times: bool = True) -> dict:
    f = {s: batch[s] for s in streams}
    if use_times:
        f.update({k: batch[k] for k in TIME_KEYS if k in batch})
    return f


def compute_loss(out: dict, batch: dict, cfg: dict, ce: L.CEGaussianSmoothed) -> tuple[torch.Tensor, dict]:
    w = cfg["loss"]
    logs = {}
    if w.get("ce", 1.0) > 0:
        total = w.get("ce", 1.0) * ce(out["logits"], batch["rms_cls"])
        logs["ce"] = float(total)
    else:
        total = out["logits"].sum() * 0.0
    if "reg_mu" in out and w.get("l2", 0) > 0:          # ReWaS-style regression
        tgt = R.mu_law(batch["rms_cont"].float().clamp_min(0.0))
        l2 = F.mse_loss(out["reg_mu"].float(), tgt)
        total = total + w["l2"] * l2
        logs["l2"] = float(l2)
    if "ev_logit" in out and w.get("event", 0) > 0:
        ev = L.event_loss(out, batch)
        total = total + w["event"] * (ev["ev_det"] + ev["ev_reg"])
        logs.update({k: float(v) for k, v in ev.items()})
    if "vote_logit" in out and w.get("vote", 0) > 0:
        K = cfg["model"].get("args", {}).get("vote_k", 3)
        vl = L.vote_loss(out, batch, K, beta=w.get("vote_beta", 1.0))
        total = total + w["vote"] * (vl["vote_cls"] + vl["vote_nll"] + vl["vote_agg"])
        logs.update({k: float(v) for k, v in vl.items()})
    if "env_mu" in out and w.get("render", 0) > 0:
        r = L.render_loss(out["env_mu"], batch["rms_cont"])
        total = total + w["render"] * r
        logs["render"] = float(r)
    if "bright_logits" in out and w.get("bright", 0) > 0 and "bright_cls" in batch:
        b = F.cross_entropy(out["bright_logits"].float(), batch["bright_cls"], ignore_index=-1)
        if torch.isfinite(b):
            total = total + w["bright"] * b
            logs["bright"] = float(b)
    logs["total"] = float(total)
    return total, logs


@torch.no_grad()
def predict(model, loader, device, streams, amp: bool = True, use_times: bool = True) -> list[dict]:
    """Run the model over a loader; keep logits + targets on CPU for flexible decoding."""
    model.eval()
    res = []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(feats_of(batch, streams, use_times))
        # keep low-confidence candidates; the threshold is chosen on validation in full_eval
        events = model.events(out, thresh=0.02) if isinstance(model, ImpactFormer) and "ev_logit" in out else None
        for b in range(len(batch["id"])):
            res.append({
                "id": batch["id"][b],
                "logits": out["logits"][b].float().cpu(),
                "rms_cls": batch["rms_cls"][b].cpu(),
                "rms_cont": batch["rms_cont"][b].cpu(),
                "gt_onsets": np.asarray(batch["gt_onsets"][b]),
                "events": events[b] if events is not None else None,
                **{k: batch[k][b] for k in ("auto_onsets", "materials", "actions") if k in batch},
                **{f"tg_{k}": batch[k][b].cpu().numpy() for k in ("ev_y", "ev_off", "ev_amp", "ev_logtau")
                   if k in batch},
                **({"vid_t": batch["vid_t"][b].cpu().numpy()} if "vid_t" in batch else {}),
            })
    return res


def save_predictions(preds: list[dict], path: str):
    """Compact per-clip predictions for offline analysis (seeds, significance, decay):
    argmax class + expected µ-law curve, targets, all event candidates, labels."""
    N = len(preds)
    d = {"ids": np.array([p["id"] for p in preds]),
         "pred_cls": np.stack([D.argmax(p["logits"][None])[0].numpy() for p in preds]).astype(np.uint8),
         "pred_mu": np.stack([D.expectation_mu(p["logits"][None])[0].numpy() for p in preds]).astype(np.float16),
         "gt_cls": np.stack([p["rms_cls"].numpy() for p in preds]).astype(np.uint8),
         "gt_cont": np.stack([p["rms_cont"].numpy() for p in preds]).astype(np.float32)}

    def flat(key):
        vals = [np.asarray(p.get(key, np.zeros(0)), np.float32).reshape(-1) for p in preds]
        return np.concatenate(vals) if N else np.zeros(0), np.repeat(np.arange(N), [len(v) for v in vals])
    d["gt_onsets"], d["gt_clip"] = flat("gt_onsets")
    d["auto_onsets"], d["auto_clip"] = flat("auto_onsets")
    if preds and preds[0].get("events") is not None:
        ev = [(i, *e) for i, p in enumerate(preds) for e in p["events"]]
        ev = np.array(ev, np.float32).reshape(-1, 5)
        d.update(ev_clip=ev[:, 0].astype(np.int32), ev_t=ev[:, 1], ev_p=ev[:, 2], ev_amp=ev[:, 3], ev_tau=ev[:, 4])
    for k in ("materials", "actions"):
        if preds and k in preds[0]:
            d[k] = np.array([str(p[k]) for p in preds])
    for k in ("ev_y", "ev_off", "ev_amp", "ev_logtau"):
        if preds and f"tg_{k}" in preds[0]:
            d[f"tg_{k}"] = np.stack([p[f"tg_{k}"] for p in preds]).astype(np.float16 if k != "ev_off" else np.float32)
    if preds and "vid_t" in preds[0]:
        d["vid_t"] = np.stack([p["vid_t"] for p in preds]).astype(np.float32)
    np.savez_compressed(path, **d)


def rms_scores(preds: list[dict], method: str = "argmax", drop: str = "both", **kw) -> dict:
    meter = M.RMSMeter(drop)
    for i in range(0, len(preds), 64):
        chunk = preds[i:i + 64]
        logits = torch.stack([p["logits"] for p in chunk])
        cls = D.decode(logits, method, **kw)
        for p, c in zip(chunk, cls):
            meter.add(c, p["rms_cls"], p["rms_cont"])
    return meter.result()


def curve_onsets(preds: list[dict]) -> list[np.ndarray]:
    out = []
    for p in preds:
        curve = D.expectation_mu(p["logits"][None])[0].numpy()
        out.append(M.onsets_from_curve(curve)[0])
    return out


def onset_scores(pred_lists, gt_lists, scores=None) -> dict:
    meter = M.OnsetMeter()
    for i, (p, g) in enumerate(zip(pred_lists, gt_lists)):
        meter.add(p, g, None if scores is None else scores[i])
    return meter.result()


def full_eval(val_preds: list[dict], test_preds: list[dict], viterbi_grid=(0.1, 0.3, 1.0, 3.0)) -> dict:
    """Test metrics with every choice (Viterbi penalty, onset bias) fitted on validation."""
    res = {"test_argmax": rms_scores(test_preds, "argmax"),
           "test_argmax_active": rms_scores(test_preds, "argmax", drop="target"),
           "test_expectation": rms_scores(test_preds, "expectation")}
    best = min(viterbi_grid, key=lambda j: rms_scores(val_preds, "viterbi", jump_penalty=j)["e_l1"])
    res["viterbi_penalty"] = best
    res["test_viterbi"] = rms_scores(test_preds, "viterbi", jump_penalty=best)

    # onsets from the dense curve (any model), bias calibrated on validation
    val_curve, test_curve = curve_onsets(val_preds), curve_onsets(test_preds)
    bias = M.calibrate_bias(val_curve, [p["gt_onsets"] for p in val_preds])
    res["curve_onset_bias_ms"] = bias * 1000
    res["test_onsets_curve"] = onset_scores([t - bias for t in test_curve], [p["gt_onsets"] for p in test_preds])

    # onsets from the event head (ImpactFormer): threshold and bias chosen on validation
    if test_preds and test_preds[0]["events"] is not None:
        def ev_times(preds, th):
            return [np.array([e[0] for e in p["events"] if e[1] >= th], np.float32) for p in preds]

        def ev_scores(preds, th):
            return [np.array([e[1] for e in p["events"] if e[1] >= th], np.float32) for p in preds]
        val_gt = [p["gt_onsets"] for p in val_preds]
        grid = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
        th = max(grid, key=lambda g: onset_scores(ev_times(val_preds, g), val_gt)["onset_f1@50ms"])
        b2 = M.calibrate_bias(ev_times(val_preds, th), val_gt)
        res["event_threshold"] = th
        res["event_onset_bias_ms"] = b2 * 1000
        res["test_onsets_event"] = onset_scores([t - b2 for t in ev_times(test_preds, th)],
                                                [p["gt_onsets"] for p in test_preds], ev_scores(test_preds, th))
        # threshold-free AP over all candidates
        res["test_onsets_event"]["onset_ap_all"] = onset_scores(
            [t - b2 for t in ev_times(test_preds, 0.0)], [p["gt_onsets"] for p in test_preds],
            ev_scores(test_preds, 0.0))["onset_ap"]
    return res


def make_optimizer(model, cfg: dict, steps_per_epoch: int):
    o = cfg["optim"]
    if o["type"] == "videofoley":            # Adam(lr 1e-3, beta1 0.5) + StepLR(100 epochs, x0.5)
        opt = torch.optim.Adam(model.parameters(), lr=o.get("lr", 1e-3), betas=(0.5, 0.999))
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=o.get("step_epochs", 100) * steps_per_epoch,
                                                gamma=o.get("gamma", 0.5))
        return opt, sched
    if o["type"] == "adamw_cosine":
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            (no_decay if p.ndim < 2 or "emb" in n or "norm" in n else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": o.get("wd", 0.05)},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=o.get("lr", 3e-4), betas=(0.9, 0.98))
        total = cfg["train"]["epochs"] * steps_per_epoch
        warm = int(o.get("warmup_frac", 0.05) * total)

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / max(warm, 1)
            prog = (step - warm) / max(total - warm, 1)
            return 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    raise ValueError(o["type"])


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if s.dtype.is_floating_point:
                s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            else:
                s.copy_(p)
